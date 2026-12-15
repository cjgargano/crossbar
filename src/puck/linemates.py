"""Linemates and power-play units, worked out from the NHL's public shift charts.

The NHL publishes every player's shifts for every game (who was on the ice, and
when), but not line combinations. This module rebuilds them:

1. For each second of a game, count each team's skaters and goalies on the ice to
   find the game state: **5-on-5** (both teams have 5 skaters and a goalie) or a
   **power play** (a team has more skaters than its opponent, both goalies in net).
2. Add up how many seconds every pair of teammates was on the ice together in each
   state, over each team's last few games.
3. A forward's linemates are the two forwards he shared the most 5-on-5 time with;
   a defenseman's partner is the defenseman he shared the most with. Power-play
   linemates are the four teammates he shared the most power-play time with.
4. Lines are numbered greedily: line 1 is the forward with the most 5-on-5 time plus
   his two most frequent linemates; line 2 repeats that with the forwards left, and
   so on. Defense pairs and power-play units are numbered the same way.

This shows lines as they have actually been used, not tonight's projected lines
(sites like Daily Faceoff report those from morning skates), so a line change shows
up here after a game or two.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.core.nhl_client import NHLClient
from src.puck.schedule import team_games

logger = logging.getLogger(__name__)

LINEMATE_GAMES = 5          # each team's most recent completed games to use
SCHEDULE_LOOKBACK_DAYS = 30  # how far back to look for those games
FORWARD_LINES = 4
DEFENSE_PAIRS = 3
PP_UNITS = 2
PP_UNIT_SIZE = 5
MIN_PP_SHARE = 0.10          # share of team power-play time needed to count as on a unit

POSITION_GROUP = {"forwards": "F", "defense": "D", "goalies": "G"}


# ---------------------------------------------------------------------- one game

@dataclass
class GameTogether:
    """Shared ice time between teammates in one game, in seconds."""

    game_id: int
    pairs: pd.DataFrame     # team, player_id, mate_id, es_s, pp_s (player_id == mate_id gives his own TOI)
    team_time: pd.DataFrame  # team, es_s, pp_s (seconds the team spent at 5-on-5 / on the power play)
    players: pd.DataFrame   # player_id, name, team, group (F/D/G)


def game_positions(box: dict) -> dict[int, tuple[str, str]]:
    """player_id -> (team, group) for one game, group being F, D or G."""
    out: dict[int, tuple[str, str]] = {}
    stats = box.get("playerByGameStats", {})
    for side in ("awayTeam", "homeTeam"):
        team = box.get(side, {}).get("abbrev")
        for key, group in POSITION_GROUP.items():
            for p in stats.get(side, {}).get(key, []):
                out[int(p["playerId"])] = (team, group)
    return out


def game_together(game_id: int, shifts: pd.DataFrame, positions: dict[int, tuple[str, str]]) -> GameTogether | None:
    """Seconds every pair of teammates spent on the ice together, at 5-on-5 and on the power play.

    Args:
        game_id: NHL game ID.
        shifts: Output of :meth:`NHLClient.shift_chart`.
        positions: Output of :func:`game_positions` for the same game.

    Returns:
        ``None`` if the game has no usable shift data (e.g. not published yet).
    """
    shifts = shifts[shifts["player_id"].isin(positions)]
    if shifts.empty:
        return None
    ids = sorted(shifts["player_id"].unique())
    row = {pid: i for i, pid in enumerate(ids)}
    length = int(shifts["end_s"].max())
    on_ice = np.zeros((len(ids), length), dtype=bool)
    for s in shifts.itertuples():
        on_ice[row[s.player_id], s.start_s:s.end_s] = True

    team_of = np.array([positions[p][0] for p in ids])
    group_of = np.array([positions[p][1] for p in ids])
    teams = list(dict.fromkeys(team_of))
    if len(teams) != 2:
        return None
    skaters = {t: on_ice[(team_of == t) & (group_of != "G")].sum(axis=0) for t in teams}
    goalie_in = {t: on_ice[(team_of == t) & (group_of == "G")].any(axis=0) for t in teams}
    both_goalies = goalie_in[teams[0]] & goalie_in[teams[1]]
    even = both_goalies & (skaters[teams[0]] == 5) & (skaters[teams[1]] == 5)

    pair_frames, time_rows = [], []
    for t in teams:
        opp = teams[1] if t == teams[0] else teams[0]
        power_play = both_goalies & (skaters[t] > skaters[opp]) & (skaters[opp] >= 3)
        idx = np.flatnonzero((team_of == t) & (group_of != "G"))
        x = on_ice[idx].astype(np.float32)
        es = x[:, even] @ x[:, even].T
        pp = x[:, power_play] @ x[:, power_play].T
        n = len(idx)
        pair_frames.append(pd.DataFrame({
            "team": t,
            "player_id": np.repeat([ids[i] for i in idx], n),
            "mate_id": np.tile([ids[i] for i in idx], n),
            "es_s": es.ravel(),
            "pp_s": pp.ravel(),
        }))
        time_rows.append({"team": t, "es_s": int(even.sum()), "pp_s": int(power_play.sum())})

    pairs = pd.concat(pair_frames, ignore_index=True)
    pairs = pairs[(pairs["es_s"] > 0) | (pairs["pp_s"] > 0)]
    names = shifts.drop_duplicates("player_id").set_index("player_id")["name"]
    players = pd.DataFrame({"player_id": ids, "name": [names.get(p, "") for p in ids],
                            "team": team_of, "group": group_of})
    return GameTogether(game_id, pairs, pd.DataFrame(time_rows), players)


# ---------------------------------------------------------------------- one team

@dataclass
class TeamLines:
    """One team's usage over its recent games."""

    team: str
    game_ids: list[int]
    pairs: pd.DataFrame       # player_id, mate_id, es_s, pp_s summed over the games
    toi: pd.DataFrame         # indexed by player_id: name, group, games, es_s, pp_s
    es_s: float               # team 5-on-5 seconds over the games
    pp_s: float               # team power-play seconds over the games
    line_of: dict[int, str] = field(default_factory=dict)  # player_id -> "L1".."L4" / "D1".."D3"
    unit_of: dict[int, str] = field(default_factory=dict)  # player_id -> "PP1" / "PP2"


def _shared(pairs: pd.DataFrame, col: str) -> pd.Series:
    """(player_id, mate_id) -> shared seconds, excluding each player with himself."""
    other = pairs[pairs["player_id"] != pairs["mate_id"]]
    return other.set_index(["player_id", "mate_id"])[col]


def _group_greedily(order: list[int], shared: pd.Series, size: int, count: int, label: str) -> dict[int, str]:
    """Number lines/units: the top remaining player plus his most frequent remaining partners."""
    out: dict[int, str] = {}
    remaining = list(order)
    for k in range(1, count + 1):
        if not remaining:
            break
        lead = remaining.pop(0)
        partners = shared.get(lead, pd.Series(dtype=float))
        partners = partners[partners.index.isin(remaining) & (partners > 0)].sort_values(ascending=False)
        unit = [lead, *partners.index[: size - 1]]
        for pid in unit:
            out[pid] = f"{label}{k}"
            if pid in remaining:
                remaining.remove(pid)
    return out


def team_lines(team: str, games: list[GameTogether]) -> TeamLines:
    """Combine one team's recent games and number its lines, pairs and power-play units."""
    pairs = pd.concat([g.pairs[g.pairs["team"] == team] for g in games], ignore_index=True)
    pairs = pairs.groupby(["player_id", "mate_id"], as_index=False)[["es_s", "pp_s"]].sum()
    players = pd.concat([g.players[g.players["team"] == team] for g in games], ignore_index=True)
    games_played = players.groupby("player_id").size()
    info = players.drop_duplicates("player_id", keep="last").set_index("player_id")[["name", "group"]]
    own = pairs[pairs["player_id"] == pairs["mate_id"]].set_index("player_id")[["es_s", "pp_s"]]
    toi = info.join(own, how="inner").assign(games=games_played)
    toi = toi[toi["group"] != "G"]
    times = pd.concat([g.team_time[g.team_time["team"] == team] for g in games])

    lines = TeamLines(team, [g.game_id for g in games], pairs, toi,
                      float(times["es_s"].sum()), float(times["pp_s"].sum()))
    es_shared, pp_shared = _shared(pairs, "es_s"), _shared(pairs, "pp_s")
    for group, size, count, label in (("F", 3, FORWARD_LINES, "L"), ("D", 2, DEFENSE_PAIRS, "D")):
        members = toi[toi["group"] == group].sort_values("es_s", ascending=False)
        in_group = es_shared[es_shared.index.get_level_values("mate_id").isin(members.index)]
        lines.line_of.update(_group_greedily(list(members.index), in_group, size, count, label))
    min_pp = MIN_PP_SHARE * lines.pp_s
    on_pp = toi[(toi["pp_s"] > 0) & (toi["pp_s"] >= min_pp)].sort_values("pp_s", ascending=False)
    lines.unit_of = _group_greedily(list(on_pp.index), pp_shared, PP_UNIT_SIZE, PP_UNITS, "PP")
    return lines


def recent_games(client: NHLClient, teams: set[str], as_of: date, n_games: int = LINEMATE_GAMES) -> pd.DataFrame:
    """Each team's last ``n_games`` completed regular-season games before ``as_of``."""
    sched = client.schedule(as_of - timedelta(days=SCHEDULE_LOOKBACK_DAYS), as_of - timedelta(days=1))
    done = team_games(sched[sched["state"].isin(["OFF", "FINAL"])])
    done = done[done["team"].isin(teams)].sort_values("date")
    return done.groupby("team").tail(n_games)


def build_team_lines(client: NHLClient, teams: set[str], as_of: date,
                     n_games: int = LINEMATE_GAMES) -> dict[str, TeamLines]:
    """Recent lines for each of ``teams``, from their last ``n_games`` completed games.

    Each game is downloaded once even when both teams are requested, and cached for
    good once it's final. The first run for a full roster takes about half a minute.
    """
    games = recent_games(client, teams, as_of, n_games)
    parsed: dict[int, GameTogether | None] = {}
    for g in games.drop_duplicates("game_id").itertuples():
        try:
            positions = game_positions(client.boxscore(g.game_id, g.date))
            parsed[g.game_id] = game_together(g.game_id, client.game_shifts(g.game_id, g.date), positions)
        except Exception:  # one bad game shouldn't hide every team's lines
            logger.warning("Skipping game %s: shift data unavailable", g.game_id, exc_info=True)
            parsed[g.game_id] = None
    out = {}
    for team, rows in games.groupby("team"):
        usable = [parsed[gid] for gid in rows["game_id"] if parsed.get(gid) is not None]
        if usable:
            out[team] = team_lines(team, usable)
    return out


# ---------------------------------------------------------------------- one player

@dataclass
class Linemate:
    player_id: int
    name: str
    share: float  # share of the player's own 5-on-5 (or PP) time spent with this linemate


@dataclass
class PlayerLines:
    """Where one player fits in his team's lineup recently."""

    player_id: int
    team: str
    games: int              # of the team's recent games, how many he played
    team_games: int
    line: str | None        # "L1".."L4" or "D1".."D3"
    es_toi_pg: float        # 5-on-5 minutes per game played
    linemates: list[Linemate]
    pp_unit: str | None     # "PP1" / "PP2"
    pp_share: float         # share of the team's power-play time he was on the ice for
    pp_linemates: list[Linemate]


def _top_mates(lines: TeamLines, player_id: int, col: str, n: int, group: str | None) -> list[Linemate]:
    own = lines.toi.at[player_id, col]
    if own <= 0:
        return []
    mates = lines.pairs[(lines.pairs["player_id"] == player_id) & (lines.pairs["mate_id"] != player_id)]
    mates = mates[mates["mate_id"].isin(lines.toi.index)]
    if group is not None:
        mates = mates[mates["mate_id"].map(lines.toi["group"]) == group]
    mates = mates[mates[col] > 0].nlargest(n, col)
    return [Linemate(int(m.mate_id), lines.toi.at[m.mate_id, "name"], float(getattr(m, col) / own))
            for m in mates.itertuples()]


def player_lines(lines: TeamLines, player_id: int) -> PlayerLines | None:
    """One player's line, linemates and power-play role; ``None`` if he hasn't played recently."""
    if player_id not in lines.toi.index:
        return None
    row = lines.toi.loc[player_id]
    is_forward = row["group"] == "F"
    games = int(row["games"])
    pp_unit = lines.unit_of.get(player_id)
    return PlayerLines(
        player_id=player_id,
        team=lines.team,
        games=games,
        team_games=len(lines.game_ids),
        line=lines.line_of.get(player_id),
        es_toi_pg=float(row["es_s"]) / 60 / max(games, 1),
        linemates=_top_mates(lines, player_id, "es_s", 2 if is_forward else 1, row["group"]),
        pp_unit=pp_unit,
        pp_share=float(row["pp_s"]) / lines.pp_s if lines.pp_s else 0.0,
        pp_linemates=_top_mates(lines, player_id, "pp_s", PP_UNIT_SIZE - 1, None) if pp_unit else [],
    )


def short_name(name: str) -> str:
    """'Nick Suzuki' -> 'N. Suzuki' (keeps teammates with the same surname apart)."""
    first, _, last = name.partition(" ")
    return f"{first[0]}. {last}" if first and last else name

"""Absence history for skaters, worked out from the local game store.

The public NHL feeds have no injury data, so this finds the games a player's team
played without him and groups them into **absences** (stretches of consecutive team
games he missed). Each absence is labelled with a best guess at why:

* ``injury`` - he was a regular before it (forwards 13+ min a game, defence 17+ over
  his previous 5 games; regulars are rarely scratched), or he left the game right
  before it early (under half his usual minutes). Suspensions, illness and personal
  leave look the same and are counted here too.
* ``scratch`` - he was playing depth minutes before it (forwards under 11, defence
  under 15) and didn't leave a game early.
* ``unclear`` - anything in between, and long or start/end-of-season absences of
  players who aren't established NHL regulars (never 41+ games in an earlier stored
  season, and under half his team's games this season): those are often stints in the
  minors or junior, which the NHL feeds don't show.

Absences are found within each stint with a team: between his first and last game
for that team in a season, plus the stretch after his last game if he didn't play for
anyone else afterwards that season (season-ending absence, or ``ongoing`` this season),
plus the stretch before his first game if he finished the previous stored season with
the same team (started the season hurt). A trade, waiver claim or trip to the minors
between teams isn't counted as an absence.

Goalies are left out: backups sit most nights, so a missing game says little.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.game_store import GameStore

FORM_GAMES = 5                    # games before an absence used for his usual minutes
REGULAR_MIN = {"F": 13.0, "D": 17.0}
DEPTH_MIN = {"F": 11.0, "D": 15.0}
LEFT_EARLY_SHARE = 0.5            # under this share of his usual minutes = left the game early
SHORT_ABSENCE_GAMES = 3           # injury absences this short count toward "nagging"
NAGGING_SHORT_ABSENCES = 3        # ... this many in a season flags nagging injuries
SIGNIFICANT_GAMES = 10            # an injury absence this long is significant
ESTABLISHED_GP = 41               # games in a season that make him an established NHL regular

ABSENCE_COLUMNS = ["player_id", "name", "pos", "season", "team", "first_missed", "last_missed", "games_missed",
                   "returned", "toi_before", "toi_last_game", "left_early", "established", "likely", "kind"]


def _group(pos: str | None) -> str:
    return "D" if pos == "D" else "F"


def _classify(group: str, toi_before: float, left_early: bool) -> str:
    if left_early or (not np.isnan(toi_before) and toi_before >= REGULAR_MIN[group]):
        return "injury"
    if not np.isnan(toi_before) and toi_before < DEPTH_MIN[group]:
        return "scratch"
    return "unclear"


@dataclass
class _Stint:
    games: pd.DataFrame        # his games for this team this season, by date
    team_games: pd.DataFrame   # the team's games this season, by date


def _runs(missed_idx: list[int]) -> list[list[int]]:
    """Consecutive team-game indexes grouped into runs."""
    runs: list[list[int]] = []
    for i in missed_idx:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def absences(store: GameStore | None = None, seasons: list[int] | None = None,
             current_season: int | None = None) -> pd.DataFrame:
    """Every skater absence in the stored seasons.

    Args:
        store: Game store (default: the local one).
        seasons: Seasons to scan (default: all stored).
        current_season: Season still being played; its trailing absences are marked
            ``ongoing`` rather than season-ending (default: the latest stored season).

    Returns:
        One row per absence, columns :data:`ABSENCE_COLUMNS`. ``kind`` is ``mid_season``,
        ``season_start``, ``season_end`` or ``ongoing``; ``toi_before`` is his average
        minutes over his previous games (up to 5) and ``toi_last_game`` the game right before.
    """
    store = store or GameStore()
    seasons = sorted(seasons or store.seasons())
    current_season = current_season or (seasons[-1] if seasons else None)
    rows: list[dict] = []
    last_team_prev: dict[int, str] = {}
    best_gp: dict[int, int] = {}            # most games played in any earlier stored season
    for season in seasons:
        sk = store.load("skaters", season)
        tm = store.load("teams", season)
        if sk.empty or tm.empty:
            continue
        sk = sk[sk["game_type"] == 2].sort_values(["date", "game_id"])
        tm = tm[tm["game_type"] == 2].sort_values(["date", "game_id"])
        team_games = {t: g.reset_index(drop=True) for t, g in tm.groupby("team")}
        gp_this = sk.groupby("player_id").size().to_dict()
        season_games = tm.groupby("team").size().max()
        for pid, games in sk.groupby("player_id"):
            name, pos = games["name"].iloc[-1], _group(games["pos"].iloc[-1])
            established = (best_gp.get(pid, 0) >= ESTABLISHED_GP
                           or gp_this.get(pid, 0) >= season_games / 2)
            last_date = games["date"].max()
            stints = list(games.groupby("team", sort=False))
            for n, (team, mine) in enumerate(sorted(stints, key=lambda s: s[1]["date"].min())):
                tg = team_games.get(team)
                if tg is None:
                    continue
                played = set(mine["game_id"])
                idx_played = tg.index[tg["game_id"].isin(played)].tolist()
                if not idx_played:
                    continue
                first, last = idx_played[0], idx_played[-1]
                missed = [i for i in range(first, last + 1) if tg.at[i, "game_id"] not in played]
                runs = [(r, "mid_season") for r in _runs(missed)]
                # After his last game for this team, if he didn't play for anyone else later.
                if mine["date"].max() == last_date and last < len(tg) - 1:
                    kind = "ongoing" if season == current_season else "season_end"
                    runs.append((list(range(last + 1, len(tg))), kind))
                # Before his first game, if he ended last season with this team.
                if n == 0 and first > 0 and last_team_prev.get(pid) == team:
                    runs.insert(0, (list(range(0, first)), "season_start"))

                toi = mine.set_index("game_id")["toi_sec"] / 60
                for run, kind in runs:
                    before = [tg.at[i, "game_id"] for i in range(run[0] - 1, -1, -1)
                              if tg.at[i, "game_id"] in played][:FORM_GAMES]
                    toi_last = float(toi[before[0]]) if before else np.nan
                    usual = float(toi[before[1:]].mean()) if len(before) > 1 else np.nan
                    toi_before = float(toi[before].mean()) if before else np.nan
                    left_early = bool(before and not np.isnan(usual) and toi_last < LEFT_EARLY_SHARE * usual)
                    if kind == "season_start" and np.isnan(toi_before):
                        likely = "injury"
                    else:
                        likely = _classify(pos, toi_before, left_early)
                    possibly_minors = len(run) >= SIGNIFICANT_GAMES or kind != "mid_season"
                    if likely == "injury" and possibly_minors and not established:
                        likely = "unclear"
                    rows.append({
                        "player_id": int(pid), "name": name, "pos": pos, "season": season, "team": team,
                        "first_missed": tg.at[run[0], "date"], "last_missed": tg.at[run[-1], "date"],
                        "games_missed": len(run), "returned": kind in ("mid_season", "season_start"),
                        "toi_before": toi_before, "toi_last_game": toi_last, "left_early": left_early,
                        "established": established, "likely": likely, "kind": kind,
                    })
            last_team_prev[int(pid)] = games.sort_values("date")["team"].iloc[-1]
        for pid, n in gp_this.items():
            best_gp[pid] = max(best_gp.get(pid, 0), n)
    return pd.DataFrame(rows, columns=ABSENCE_COLUMNS)


def absence_summary(absence_rows: pd.DataFrame, store: GameStore | None = None) -> pd.DataFrame:
    """Per player per season: games played, games missed, and injury flags.

    Columns: player_id, season, name, pos, GP, missed (all absences), injury_absences,
    injury_games, short_injuries (injury absences of 1-3 games), longest_injury,
    significant (an injury absence of 10+ games), nagging (3+ short injury absences).
    """
    store = store or GameStore()
    gp = []
    for season in sorted(absence_rows["season"].unique()) if not absence_rows.empty else []:
        sk = store.load("skaters", int(season))
        sk = sk[sk["game_type"] == 2]
        gp.append(sk.groupby("player_id").agg(name=("name", "last"), pos=("pos", "last"), GP=("game_id", "size"))
                  .assign(season=season).reset_index())
    if not gp:
        return pd.DataFrame()
    out = pd.concat(gp, ignore_index=True)
    a = absence_rows
    inj = a[a["likely"] == "injury"]
    agg = pd.DataFrame({
        "missed": a.groupby(["player_id", "season"])["games_missed"].sum(),
        "injury_absences": inj.groupby(["player_id", "season"]).size(),
        "injury_games": inj.groupby(["player_id", "season"])["games_missed"].sum(),
        "short_injuries": inj[inj["games_missed"] <= SHORT_ABSENCE_GAMES].groupby(["player_id", "season"]).size(),
        "longest_injury": inj.groupby(["player_id", "season"])["games_missed"].max(),
    }).reset_index()
    out = out.merge(agg, on=["player_id", "season"], how="left")
    count_cols = ["missed", "injury_absences", "injury_games", "short_injuries", "longest_injury"]
    out[count_cols] = out[count_cols].fillna(0).astype(int)
    out["significant"] = out["longest_injury"] >= SIGNIFICANT_GAMES
    out["nagging"] = out["short_injuries"] >= NAGGING_SHORT_ABSENCES
    return out.sort_values(["season", "injury_games"], ascending=[True, False]).reset_index(drop=True)

"""The Yahoo league as CROSSBAR sees it: rosters, daily lineups, this week's opponent.

Yahoo identifies players by its own IDs, while every stat in CROSSBAR is keyed by NHL
player ID, so each Yahoo player is matched to the NHL roster pool by name (accents and
punctuation ignored) and team. Players that can't be matched are reported, not guessed.

Typical use::

    client = YahooClient()
    league = fetch_league(client, week_offset=0)
    ids = match_players(league.all_players(), pool)
    my_roster = to_roster(league.rosters[league.my_team_id], ids)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from src.core.yahoo_client import YahooClient
from src.puck.roster import POSITIONS, RosterPlayer
from src.puck.scoring import LEAGUE_SCORING

# Yahoo team abbreviations that differ from the NHL's.
TEAM_ALIASES = {"NJ": "NJD", "LA": "LAK", "SJ": "SJS", "TB": "TBL", "MON": "MTL", "WAS": "WSH",
                "CLS": "CBJ", "UTAH": "UTA", "ARI": "UTA", "NAS": "NSH", "CAL": "CGY", "LV": "VGK"}

# Yahoo roster slots that aren't lineup positions.
IR_SLOTS = {"IR", "IR+"}
NA_SLOT = "NA"
BENCH_SLOT = "BN"

# Yahoo injury statuses that mean "won't play": the player keeps his bench spot but isn't started.
# Day-to-day (DTD) players usually do play, so they stay Active.
OUT_STATUSES = {"O", "IR", "IR-LT", "IR-NR", "SUSP", "NA", "COVID-19"}

# Yahoo stat names -> CROSSBAR scoring keys (see src/puck/scoring.py).
STAT_KEYS = {"G": ("skater", "G"), "A": ("skater", "A"), "+/-": ("skater", "PM"), "PPP": ("skater", "PPP"),
             "SHP": ("skater", "SHP"), "GWG": ("skater", "GWG"), "HIT": ("skater", "HIT"),
             "BLK": ("skater", "BLK"), "W": ("goalie", "W"), "GA": ("goalie", "GA"), "SV": ("goalie", "SV"),
             "SHO": ("goalie", "SO")}


def _text(value: Any) -> str:
    """yfpy returns some strings as bytes."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return "" if value is None else str(value)


def fold_name(name: str) -> str:
    """Lowercase, accents removed, punctuation dropped: 'Tim Stützle' -> 'tim stutzle'."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    plain = re.sub(r"[.'’]", "", plain.lower())
    return " ".join(re.sub(r"[^a-z ]", " ", plain).split())


def nhl_team(yahoo_abbr: str) -> str:
    abbr = yahoo_abbr.upper()
    return TEAM_ALIASES.get(abbr, abbr)


@dataclass(frozen=True)
class YahooPlayer:
    """One player on a Yahoo roster on a given date."""

    yahoo_id: int
    name: str
    team: str                # NHL abbreviation
    positions: tuple[str, ...]  # fantasy eligibility (C, LW, RW, D, G)
    slot: str                # where he sits that day: C, LW, ..., BN, IR+, NA
    injury: str = ""         # Yahoo status: "", DTD, O, IR, ...

    @property
    def roster_status(self) -> str:
        """CROSSBAR's roster status (see src/puck/roster.py)."""
        if self.slot in IR_SLOTS:
            return "IR"
        if self.slot == NA_SLOT:
            return "NA"
        if self.injury in OUT_STATUSES:
            return "DTD"
        return "Active"


def parse_player(p: Any) -> YahooPlayer:
    """A yfpy Player -> YahooPlayer.

    Eligibility comes from ``display_position`` ("C,LW,RW"): yfpy's ``eligible_positions``
    keeps only the first position for multi-position players.
    """
    shown = _text(getattr(p, "display_position", ""))
    positions = tuple(x for x in (s.strip() for s in shown.split(",")) if x in POSITIONS)
    sel = getattr(p, "selected_position", None)
    slot = _text(getattr(sel, "position", "")) or BENCH_SLOT
    return YahooPlayer(
        yahoo_id=int(p.player_id),
        name=_text(p.name.full),
        team=nhl_team(_text(getattr(p, "editorial_team_abbr", ""))),
        positions=positions,
        slot=slot,
        injury=_text(getattr(p, "status", "")),
    )


@dataclass
class LeagueWeek:
    """The league for one fantasy week: who you play, everyone's roster today, points so far."""

    league_name: str
    week: int
    week_start: date
    week_end: date
    my_team_id: int
    team_names: dict[int, str]
    opponent_id: int | None
    rosters: dict[int, list[YahooPlayer]]        # every team's roster today
    points: dict[int, float] = field(default_factory=dict)  # official week-to-date points, this week only

    @property
    def opponent_name(self) -> str | None:
        return self.team_names.get(self.opponent_id) if self.opponent_id is not None else None

    def all_players(self) -> list[YahooPlayer]:
        return [p for roster in self.rosters.values() for p in roster]


def _matchup_teams(matchup: Any) -> list[tuple[int, float | None]]:
    out = []
    for t in matchup.teams:
        pts = getattr(getattr(t, "team_points", None), "total", None)
        out.append((int(t.team_id), float(pts) if pts not in (None, "") else None))
    return out


def fetch_league(client: YahooClient, week_offset: int = 0, refresh: bool = False) -> LeagueWeek:
    """Rosters, opponent and points for the current fantasy week (or ``week_offset`` weeks ahead).

    About a dozen API calls on a cold cache (league info, the scoreboard, one roster per team);
    the client caches them, so repeat calls within 15 minutes are free.
    """
    meta = client.league_metadata(refresh=refresh)
    week = int(meta.current_week) + week_offset
    teams = client.league_teams(refresh=refresh)
    names = {int(t.team_id): _text(t.name) for t in teams}
    mine = next(int(t.team_id) for t in teams if getattr(t, "is_owned_by_current_login", 0))

    board = client.scoreboard(week, refresh=refresh)
    opponent, points, start, end = None, {}, None, None
    for m in board.matchups:
        pairs = _matchup_teams(m)
        start, end = date.fromisoformat(_text(m.week_start)), date.fromisoformat(_text(m.week_end))
        if week_offset == 0:
            points.update({tid: pts for tid, pts in pairs if pts is not None})
        ids = [tid for tid, _ in pairs]
        if mine in ids:
            opponent = next((tid for tid in ids if tid != mine), None)

    rosters = {tid: [parse_player(p) for p in client.team_roster(tid, refresh=refresh)] for tid in names}
    return LeagueWeek(_text(meta.name), week, start, end, mine, names, opponent, rosters, points)


@dataclass(frozen=True)
class Availability:
    """Yahoo's view of unowned players: eligibility, injury status and waivers."""

    free_agents: list[YahooPlayer]          # available players Yahoo ranks, all positions
    waivers: dict[int, str]                 # yahoo_id -> date he clears waivers (ISO, may be "")
    waiver_players: list[YahooPlayer]


AVAILABLE_PER_POSITION = 100   # Yahoo's top available players at each position
AVAILABILITY_TTL = 6 * 3600.0  # eligibility and injuries change slowly; waivers are re-read live


def fetch_availability(client: YahooClient, per_position: int = AVAILABLE_PER_POSITION,
                       refresh: bool = False) -> Availability:
    """Yahoo's top available players at each position (Yahoo positions, injury status) plus
    everyone on waivers. About 21 small API calls on a cold cache."""
    def pages(status: str, limit: int, position: str | None = None, ttl: float | None = None) -> list[Any]:
        out: list[Any] = []
        while len(out) < limit:
            page = client.league_players(status, start=len(out), count=25, position=position,
                                         ttl=ttl, refresh=refresh)
            out += page
            if len(page) < 25:
                break
        return out

    seen: dict[int, Any] = {}
    for pos in POSITIONS:
        for p in pages("A", per_position, pos, AVAILABILITY_TTL):
            seen.setdefault(int(p.player_id), p)
    raw_w = pages("W", 500, ttl=15 * 60.0)
    waivers = {int(p.player_id): _text(getattr(getattr(p, "ownership", None), "waiver_date", "")) for p in raw_w}
    for pid, p in seen.items():
        own = getattr(p, "ownership", None)
        if _text(getattr(own, "ownership_type", "")) == "waivers":
            waivers.setdefault(pid, _text(getattr(own, "waiver_date", "")))
    fas = [replace_slot(parse_player(p), "W" if pid in waivers else "FA") for pid, p in seen.items()]
    return Availability(fas, waivers, [replace_slot(parse_player(p), "W") for p in raw_w])


def search_player(client: YahooClient, name: str, team: str) -> YahooPlayer | None:
    """Look one player up by name on Yahoo (for someone outside the availability lists)."""
    want = fold_name(name)
    hits = [parse_player(p) for p in client.search_players(name.split()[-1])]
    exact = [h for h in hits if fold_name(h.name) == want]
    same_team = [h for h in exact if h.team == team]
    pick = same_team or exact
    return pick[0] if len(pick) == 1 else None


def replace_slot(p: YahooPlayer, slot: str) -> YahooPlayer:
    from dataclasses import replace
    return replace(p, slot=slot)


def daily_rosters(client: YahooClient, team_id: int, days: list[date]) -> dict[date, list[YahooPlayer]]:
    """A team's roster and lineup slots on each of ``days`` (past days are cached for good)."""
    return {d: [parse_player(p) for p in client.team_roster(team_id, d)] for d in days}


# Position groups used to tell apart players with the same name on the same team
# (e.g. Vancouver's two Elias Petterssons, a C and a D).
NHL_GROUP = {"C": "F", "L": "F", "R": "F", "D": "D", "G": "G"}
FANTASY_GROUP = {"C": "F", "LW": "F", "RW": "F", "D": "D", "G": "G"}


def position_group(positions: tuple[str, ...] | list[str]) -> str | None:
    """'F', 'D' or 'G' for a fantasy eligibility list (None if empty)."""
    groups = {FANTASY_GROUP[p] for p in positions if p in FANTASY_GROUP}
    return groups.pop() if len(groups) == 1 else None


def match_players(players: list[YahooPlayer], pool: pd.DataFrame) -> dict[int, int]:
    """Map Yahoo player IDs to NHL player IDs using the NHL roster pool.

    Tries, in order: name + team, name alone (covers recent trades), then last name + team.
    At each step, if several NHL players fit, the position group (forward / defense / goalie)
    decides; a player who still can't be told apart is left unmatched rather than guessed.

    Args:
        players: Yahoo players to match.
        pool: NHL players with columns player_id, name, team, position.

    Returns:
        yahoo_id -> NHL player_id for every player matched; unmatched players are left out.
    """
    nhl = pool.assign(key=pool["name"].map(fold_name),
                      group=pool["position"].map(NHL_GROUP) if "position" in pool else None)
    nhl["last"] = nhl["key"].str.split().str[-1]

    def pick(rows: pd.DataFrame, group: str | None) -> int | None:
        if len(rows) > 1 and group is not None:
            rows = rows[rows["group"] == group]
        return int(rows["player_id"].iloc[0]) if len(rows) == 1 else None

    ids: dict[int, int] = {}
    for p in players:
        key = fold_name(p.name)
        if not key:
            continue
        group = position_group(p.positions)
        for rows in (nhl[(nhl["key"] == key) & (nhl["team"] == p.team)],
                     nhl[nhl["key"] == key],
                     nhl[(nhl["last"] == key.split()[-1]) & (nhl["team"] == p.team)]):
            if rows.empty:
                continue
            pid = pick(rows, group)
            if pid is not None:
                ids[p.yahoo_id] = pid
            break  # the first step with any candidates decides
    return ids


def match_problems(players: list[YahooPlayer], ids: dict[int, int], pool: pd.DataFrame) -> list[str]:
    """Sanity checks on a matching: unmatched players, two Yahoo players on one NHL player,
    and team or position-group disagreements between Yahoo and the NHL."""
    by_id = pool.set_index("player_id")
    problems = [f"{p.name} ({p.team}) has no NHL match." for p in players if p.yahoo_id not in ids]
    seen: dict[int, YahooPlayer] = {}
    for p in players:
        pid = ids.get(p.yahoo_id)
        if pid is None:
            continue
        if pid in seen and seen[pid].yahoo_id != p.yahoo_id:
            problems.append(f"{p.name} and {seen[pid].name} both matched NHL player {pid}.")
        seen[pid] = p
        row = by_id.loc[pid]
        if row["team"] != p.team:
            problems.append(f"{p.name}: Yahoo team {p.team}, NHL team {row['team']}.")
        if position_group(p.positions) not in (None, NHL_GROUP.get(row["position"])):
            problems.append(f"{p.name}: Yahoo positions {'/'.join(p.positions)}, NHL position {row['position']}.")
    return problems


def to_roster(players: list[YahooPlayer], ids: dict[int, int]) -> list[RosterPlayer]:
    """Yahoo roster -> CROSSBAR roster (players without an NHL match are skipped)."""
    return [RosterPlayer(player_id=ids[p.yahoo_id], name=p.name, team=p.team, positions=list(p.positions),
                         status=p.roster_status)
            for p in players if p.yahoo_id in ids]


def ownership(league: LeagueWeek, ids: dict[int, int]) -> dict[int, str]:
    """NHL player ID -> 'mine' / 'opponent' / 'other' for every rostered player (others are free agents)."""
    owners: dict[int, str] = {}
    for tid, roster in league.rosters.items():
        who = "mine" if tid == league.my_team_id else "opponent" if tid == league.opponent_id else "other"
        for p in roster:
            if p.yahoo_id in ids:
                owners[ids[p.yahoo_id]] = who
    return owners


def settings_mismatches(client: YahooClient) -> list[str]:
    """Differences between Yahoo's scoring / lineup settings and the ones CROSSBAR uses."""
    from src.puck.roster import BENCH_SPOTS, IR_SPOTS, NA_SPOTS, STARTING_SLOTS

    st = client.league_settings()
    problems = []
    names = {sc.stat_id: _text(sc.display_name) for sc in st.stat_categories.stats}
    yahoo_pts = {names.get(m.stat_id, str(m.stat_id)): float(m.value) for m in st.stat_modifiers.stats}
    ours = {**{("skater", k): v for k, v in LEAGUE_SCORING.skater.items()},
            **{("goalie", k): v for k, v in LEAGUE_SCORING.goalie.items()}}
    for stat, value in yahoo_pts.items():
        key = STAT_KEYS.get(stat)
        if key is None:
            problems.append(f"Yahoo scores {stat} ({value:+g}), which CROSSBAR doesn't count.")
        elif abs(ours.get(key, 0.0) - value) > 1e-9:
            problems.append(f"{stat} is worth {value:g} on Yahoo but {ours.get(key, 0.0):g} in CROSSBAR.")
    for key, value in ours.items():
        if value and key not in {STAT_KEYS.get(s) for s in yahoo_pts}:
            problems.append(f"CROSSBAR counts {key[1]} ({value:+g}), which Yahoo doesn't score.")

    slots = {_text(p.position): int(p.count) for p in st.roster_positions}
    expected = {**STARTING_SLOTS, "BN": BENCH_SPOTS, "IR+": IR_SPOTS, "NA": NA_SPOTS}
    for pos, n in expected.items():
        if slots.get(pos, 0) != n:
            problems.append(f"Yahoo has {slots.get(pos, 0)} {pos} slot(s); CROSSBAR assumes {n}.")
    for pos, n in slots.items():
        if pos not in expected:
            problems.append(f"Yahoo has {n} {pos} slot(s), which CROSSBAR doesn't use.")
    return problems

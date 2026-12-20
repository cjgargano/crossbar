"""Start/sit engine: the best daily lineup and a lineup-aware weekly plan.

Each night, every available player whose NHL team plays gets an expected value:
projected fantasy points adjusted for that night's opponent (see
:mod:`src.puck.matchups`); for goalies, chance of starting x adjusted points. The
optimizer fills the starting slots to maximise the total, respecting multi-position
eligibility (e.g. a C/LW can fill either slot).

The method is exact: players are taken in descending value and each is added if an
augmenting path can fit them into the slots, reshuffling earlier picks if needed.
Because feasible sets of a bipartite matching form a matroid, this greedy order
yields the maximum-value lineup.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.puck.matchups import goalie_matchup_delta, matchup_rating, skater_matchup_factor
from src.puck.roster import STARTING_SLOTS, RosterPlayer
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring
from src.puck.schedule import opponents_on


@dataclass(frozen=True)
class Candidate:
    """A player available to start on a given night."""

    player_id: int
    positions: tuple[str, ...]
    value: float


def optimal_lineup(candidates: list[Candidate],
                   slots: dict[str, int] = STARTING_SLOTS) -> dict[int, str]:
    """Choose starters for one night.

    Args:
        candidates: Players with a game that night and their expected value.
        slots: Starting slots per position.

    Returns:
        ``{player_id: position}`` for every starter. Players with zero or negative
        value are never started (an empty slot scores nothing either way).
    """
    slot_ids = [f"{pos}{i}" for pos, n in slots.items() for i in range(n)]
    owner: dict[str, int] = {}  # slot -> player_id
    by_id = {c.player_id: c for c in candidates}

    def eligible_slots(pid: int) -> list[str]:
        return [s for s in slot_ids if s.rstrip("0123456789") in by_id[pid].positions]

    def try_place(pid: int, seen: set[str]) -> bool:
        for s in eligible_slots(pid):
            if s in seen:
                continue
            seen.add(s)
            if s not in owner or try_place(owner[s], seen):
                owner[s] = pid
                return True
        return False

    for c in sorted(candidates, key=lambda c: c.value, reverse=True):
        if c.value <= 0:
            break
        try_place(c.player_id, set())

    return {pid: s.rstrip("0123456789") for s, pid in owner.items()}


class GameValuer:
    """Expected fantasy points for a roster player in one game against a given opponent.

    Skaters: ``proj_fp_pg`` x the matchup factor (opponent goals-allowed index).
    Goalies: start share x (``proj_fp_pg`` + matchup delta from the opponent's
    goals-scored index), since a goalie in your lineup only scores if he starts.
    """

    def __init__(self, skaters: pd.DataFrame, goalies: pd.DataFrame,
                 teams: pd.DataFrame | None = None, scoring: LeagueScoring = LEAGUE_SCORING) -> None:
        self.skaters = skaters
        self.goalies = goalies
        self.teams = teams if teams is not None else pd.DataFrame()
        self.scoring = scoring

    def _team_index(self, team: str | None, col: str) -> float:
        if team is None or self.teams.empty or team not in self.teams.index or col not in self.teams:
            return float("nan")
        return float(self.teams.at[team, col])

    def base(self, p: RosterPlayer) -> float:
        """Expected points per game before any opponent adjustment."""
        return self.value(p, None)

    def opp_index(self, p: RosterPlayer, opp: str | None) -> float:
        """The opponent index that matters for this player (goals allowed or goals scored)."""
        return self._team_index(opp, "gf_index" if p.is_goalie else "ga_index")

    def opp_effect(self, p: RosterPlayer, opp: str | None) -> float:
        """The opponent's matchup effect for this player (see :mod:`src.puck.matchups`)."""
        return self._team_index(opp, "goalie_effect" if p.is_goalie else "skater_effect")

    def rating(self, p: RosterPlayer, opp: str | None) -> str:
        """'easy' / 'avg' / 'tough' matchup for this player against ``opp``."""
        return matchup_rating(self.opp_index(p, opp), goalie=p.is_goalie)

    def value(self, p: RosterPlayer, opp: str | None) -> float:
        """Expected points for ``p`` against ``opp`` (``None`` = average opponent)."""
        if p.is_goalie:
            if p.player_id not in self.goalies.index:
                return 0.0
            g = self.goalies.loc[p.player_id]
            share = g.get("start_share", g.get("season_start_share"))
            fp = g.get("proj_fp_pg")
            if pd.isna(share) or pd.isna(fp):
                return 0.0
            delta = goalie_matchup_delta(g.get("ga_pg"), self.opp_effect(p, opp), self.scoring) if opp else 0.0
            return float(share) * (float(fp) + delta)
        if p.player_id not in self.skaters.index:
            return 0.0
        s = self.skaters.loc[p.player_id]
        fp = s.get("proj_fp_pg")
        if pd.isna(fp):
            return 0.0
        factor = skater_matchup_factor(s.get("offense_share", 0.0), self.opp_effect(p, opp)) if opp else 1.0
        return float(fp) * factor


def weekly_plan(roster: list[RosterPlayer], valuer: GameValuer,
                sched: pd.DataFrame, days: list[date]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optimise the lineup for each night and summarise the week.

    Args:
        roster: My roster.
        valuer: Per-game expected points, including the opponent adjustment.
        sched: NHL schedule covering ``days``.
        days: Nights to plan.

    Returns:
        ``(nightly, summary)``. ``nightly`` has one row per player per night with
        columns player_id, date, opp, home, base (points vs. an average opponent),
        value (adjusted for this opponent), rating (easy/avg/tough) and slot (position
        started, ``"BN"`` if benched with a game, ``"OUT"`` if unavailable). ``summary`` has
        one row per player: games, starts, benched, proj_fp (points from started games
        only) and lost_fp (points left on the bench).
    """
    cols = ["player_id", "date", "opp", "home", "base", "value", "rating", "slot"]
    rows = []
    for d in days:
        opps = opponents_on(sched, d)
        playing = [p for p in roster if p.on_active_roster and p.team in opps]
        values = {p.player_id: valuer.value(p, opps[p.team][0]) for p in playing}
        candidates = [Candidate(p.player_id, tuple(p.positions), values[p.player_id])
                      for p in playing if p.can_start]
        lineup = optimal_lineup(candidates)
        for p in playing:
            opp, home = opps[p.team]
            slot = lineup.get(p.player_id, "BN") if p.can_start else "OUT"
            rows.append({"player_id": p.player_id, "date": d, "opp": opp, "home": home,
                         "base": valuer.base(p), "value": values[p.player_id],
                         "rating": valuer.rating(p, opp), "slot": slot})

    nightly = pd.DataFrame(rows, columns=cols)

    summary = pd.DataFrame(index=pd.Index([p.player_id for p in roster], name="player_id"))
    if nightly.empty:
        for col in ("games", "starts", "benched"):
            summary[col] = 0
        summary["proj_fp"] = 0.0
        summary["lost_fp"] = 0.0
        return nightly, summary

    started = nightly["slot"].isin(STARTING_SLOTS.keys())
    g = nightly.assign(started=started, benched=nightly["slot"] == "BN")
    agg = g.groupby("player_id").agg(
        games=("date", "size"),
        starts=("started", "sum"),
        benched=("benched", "sum"),
    )
    agg["proj_fp"] = g[g["started"]].groupby("player_id")["value"].sum()
    agg["lost_fp"] = g[g["benched"]].groupby("player_id")["value"].sum()
    summary = summary.join(agg).fillna({"games": 0, "starts": 0, "benched": 0, "proj_fp": 0.0, "lost_fp": 0.0})
    summary[["games", "starts", "benched"]] = summary[["games", "starts", "benched"]].astype(int)
    return nightly, summary

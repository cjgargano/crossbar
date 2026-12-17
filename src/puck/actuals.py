"""Actual fantasy points scored so far this week, and how they compare with the projection.

Until Yahoo is connected, CROSSBAR doesn't know the lineup you actually set, so it
assumes you followed its recommendation: for each night already played it re-runs the
start/sit optimizer and counts the points the recommended starters really scored.

Two simplifications follow from that: the re-run uses today's form and roster statuses
(not what was known that night), and a starter who didn't play scores 0. Once Yahoo
provides your real daily lineups, :func:`week_to_date` can count those instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from src.core.game_store import GameStore
from src.puck.lineup_optimizer import GameValuer, weekly_plan
from src.puck.roster import STARTING_SLOTS, RosterPlayer
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring

# The vs-projection indicator is "close" (yellow) within this margin: 5% of the points
# projected for the nights played, but never less than 2 points.
CLOSE_SHARE = 0.05
CLOSE_MIN_POINTS = 2.0


def game_points(store: GameStore, skater_ids: list[int], goalie_ids: list[int], start: date, end: date,
                scoring: LeagueScoring = LEAGUE_SCORING) -> pd.DataFrame:
    """Fantasy points the given players actually scored in each game between two dates.

    Returns:
        Columns player_id, date, fp: one row per game played (no row = didn't play).
    """
    cols = ["player_id", "date", "fp"]
    if end < start:
        return pd.DataFrame(columns=cols)
    frames = []
    sk = store.skaters(start, end)
    if not sk.empty:
        sk = sk[sk["player_id"].isin(skater_ids)]
        frames.append(sk[["player_id", "date"]].assign(fp=scoring.skater_fp(sk)))
    gk = store.goalies(start, end)
    if not gk.empty:
        gk = gk[gk["player_id"].isin(goalie_ids)]
        frames.append(gk[["player_id", "date"]].assign(fp=scoring.goalie_fp(gk)))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames).groupby(["player_id", "date"], as_index=False)["fp"].sum()


@dataclass
class WeekToDate:
    """Your fantasy week so far, assuming the recommended lineup was started each night."""

    played_days: list[date]   # nights of this fantasy week already played
    actual: float             # points the recommended starters scored on those nights
    projected_played: float   # what the plan projected for those same starts
    nightly: pd.DataFrame     # the re-run plan for the played nights, with an ``actual`` column

    @property
    def has_games(self) -> bool:
        return bool(self.played_days)

    @property
    def vs_projection(self) -> float:
        """Actual minus projected for the nights played (positive = ahead of projection)."""
        return self.actual - self.projected_played

    @property
    def close_margin(self) -> float:
        return max(CLOSE_MIN_POINTS, CLOSE_SHARE * abs(self.projected_played))

    @property
    def status(self) -> str:
        """'ahead', 'behind' or 'close' relative to the projection for the nights played."""
        if abs(self.vs_projection) <= self.close_margin:
            return "close"
        return "ahead" if self.vs_projection > 0 else "behind"


def played_nights(week_start: date, week_end: date, today: date) -> list[date]:
    """Nights of the fantasy week before today (today's games count as still to play)."""
    last = min(week_end, today - timedelta(days=1))
    return [week_start + timedelta(days=i) for i in range((last - week_start).days + 1)]


def week_to_date(roster: list[RosterPlayer], valuer: GameValuer, sched: pd.DataFrame,
                 played_days: list[date], points: pd.DataFrame) -> WeekToDate:
    """Compare what the recommended starters scored with what the plan projected.

    Args:
        roster: My roster.
        valuer: The same per-game valuer the weekly plan uses.
        sched: NHL schedule covering ``played_days``.
        played_days: Nights already played (see :func:`played_nights`).
        points: Output of :func:`game_points` for those nights.
    """
    if not played_days or not roster:
        return WeekToDate(played_days, 0.0, 0.0, pd.DataFrame())
    nightly, _ = weekly_plan(roster, valuer, sched, played_days)
    if nightly.empty:
        return WeekToDate(played_days, 0.0, 0.0, nightly)
    pts = points.set_index(["player_id", "date"])["fp"] if not points.empty else pd.Series(dtype=float)
    keys = list(zip(nightly["player_id"], nightly["date"]))
    nightly = nightly.assign(actual=[float(pts.get(k, 0.0)) for k in keys])
    started = nightly[nightly["slot"].isin(STARTING_SLOTS.keys())]
    return WeekToDate(played_days, float(started["actual"].sum()), float(started["value"].sum()), nightly)

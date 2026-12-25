"""Actual fantasy points scored so far this week, and how they compare with the projection.

With Yahoo connected, :func:`lineup_week_to_date` uses the lineup each team really set
on each night already played: the actual total is Yahoo's official score, and the
projection for those nights is what CROSSBAR expected from the players actually started.

Without Yahoo, :func:`week_to_date` assumes you followed CROSSBAR's recommendation: for
each night already played it re-runs the start/sit optimizer and counts the points the
recommended starters really scored. That re-run uses today's form and roster statuses
(not what was known that night), and a starter who didn't play scores 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from src.core.game_store import GameStore
from src.puck.lineup_optimizer import GameValuer, weekly_plan
from src.puck.roster import STARTING_SLOTS, RosterPlayer
from src.puck.schedule import opponents_on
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
    """Your fantasy week so far: points scored on the nights already played vs. the projection."""

    played_days: list[date]   # nights of this fantasy week already played
    actual: float             # points the starters scored on those nights
    projected_played: float   # what CROSSBAR projected for those same starts
    nightly: pd.DataFrame     # one row per player per played night, with ``slot`` and ``actual``
    real_lineups: bool = False  # True: Yahoo's real lineups and official score; False: assumed lineup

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


def lineup_week_to_date(day_rosters: dict[date, list[tuple[RosterPlayer, str]]], valuer: GameValuer,
                        sched: pd.DataFrame, played_days: list[date], points: pd.DataFrame,
                        official: float | None = None) -> WeekToDate:
    """Week so far from the lineups a team really set (from Yahoo).

    Args:
        day_rosters: For each played night, the team's players and the Yahoo slot each sat in
            that night (C, LW, RW, D, G = started; BN, IR+, NA = not).
        valuer: The same per-game valuer the weekly plan uses.
        sched: NHL schedule covering ``played_days``.
        played_days: Nights already played (see :func:`played_nights`).
        points: Output of :func:`game_points` for every player in ``day_rosters``.
        official: Yahoo's official week-to-date score; used as the actual total when given
            (it includes Yahoo's stat corrections). Otherwise the starters' points are summed.
    """
    cols = ["player_id", "date", "opp", "home", "base", "value", "rating", "slot", "actual"]
    pts = points.set_index(["player_id", "date"])["fp"] if not points.empty else pd.Series(dtype=float)
    rows = []
    for d in played_days:
        opps = opponents_on(sched, d)
        for p, slot in day_rosters.get(d, []):
            if p.team not in opps:
                continue
            opp, home = opps[p.team]
            rows.append({"player_id": p.player_id, "date": d, "opp": opp, "home": home,
                         "base": valuer.base(p), "value": valuer.value(p, opp), "rating": valuer.rating(p, opp),
                         "slot": slot if slot in STARTING_SLOTS or slot == "BN" else "OUT",
                         "actual": float(pts.get((p.player_id, d), 0.0))})
    nightly = pd.DataFrame(rows, columns=cols)
    started = nightly[nightly["slot"].isin(STARTING_SLOTS.keys())]
    actual = float(official) if official is not None else float(started["actual"].sum())
    return WeekToDate(played_days, actual, float(started["value"].sum()), nightly, real_lineups=True)

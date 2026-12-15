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

from src.core.nhl_client import NHLClient
from src.puck.lineup_optimizer import GameValuer, weekly_plan
from src.puck.player_form import SKATER_REPORTS
from src.puck.roster import STARTING_SLOTS, RosterPlayer
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring

GOALIE_SUMMARY = {"wins": "W", "goalsAgainst": "GA", "saves": "SV", "shutouts": "SO"}

# The vs-projection indicator is "close" (yellow) within this margin: 5% of the points
# projected for the nights played, but never less than 2 points.
CLOSE_SHARE = 0.05
CLOSE_MIN_POINTS = 2.0


def _per_game(client: NHLClient, entity: str, reports: dict[str, dict[str, str]],
              start: date, end: date, player_ids: list[int]) -> pd.DataFrame:
    """Merged per-game stat rows for the given reports, indexed by (player_id, date)."""
    merged: pd.DataFrame | None = None
    for report, mapping in reports.items():
        raw = client.player_game_stats(entity, report, start, end, player_ids)
        if raw.empty:
            continue
        keep = {k: v for k, v in mapping.items() if k in raw.columns}
        df = raw[["playerId", "gameDate", *keep]].rename(columns={"playerId": "player_id", **keep})
        df["date"] = pd.to_datetime(df.pop("gameDate")).dt.date
        df = df.set_index(["player_id", "date"])
        merged = df if merged is None else merged.join(df, how="outer")
    return merged if merged is not None else pd.DataFrame()


def game_points(client: NHLClient, skater_ids: list[int], goalie_ids: list[int], start: date, end: date,
                scoring: LeagueScoring = LEAGUE_SCORING) -> pd.DataFrame:
    """Fantasy points the given players actually scored in each game between two dates.

    Returns:
        Columns player_id, date, fp: one row per game played (no row = didn't play).
    """
    cols = ["player_id", "date", "fp"]
    if end < start:
        return pd.DataFrame(columns=cols)
    frames = []

    # Only the reports that hold a stat the league scores.
    needed = {r: {k: v for k, v in m.items() if v in scoring.skater} for r, m in SKATER_REPORTS.items()}
    needed = {r: m for r, m in needed.items() if m}
    sk = _per_game(client, "skater", needed, start, end, skater_ids)
    if not sk.empty:
        sk = sk.reindex(columns=list(scoring.skater)).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        frames.append(scoring.skater_fp(sk).rename("fp"))

    gk = _per_game(client, "goalie", {"summary": GOALIE_SUMMARY}, start, end, goalie_ids)
    if not gk.empty:
        gk = gk.reindex(columns=list(scoring.goalie)).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        frames.append(scoring.goalie_fp(gk).rename("fp"))

    if not frames:
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames).reset_index()
    return out.groupby(["player_id", "date"], as_index=False)["fp"].sum()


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

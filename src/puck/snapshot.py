"""One-call weekly snapshot used by both the CLI report and the Streamlit app."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient
from src.puck.matchups import team_context
from src.puck.player_form import build_goalie_form, build_skater_form
from src.puck.projections import goalie_week_projection, skater_week_projection
from src.puck.schedule import daily_slate, fantasy_week, team_week_outlook


@dataclass
class WeeklySnapshot:
    """Everything needed to plan one fantasy week.

    Attributes:
        week_start / week_end: Monday-Sunday bounds of the fantasy week.
        as_of: Date the form data runs up to (exclusive: completed games only).
        schedule: NHL games in the week.
        slate: Games per night with light/medium/heavy tier.
        outlook: Per-team games, off-night games, back-to-backs, opponent indexes.
        teams: Team strength (goals for/against indexes) used for matchup adjustments.
        skaters: Skater form plus weekly projection columns.
        goalies: Goalie form plus weekly projection columns.
    """

    week_start: date
    week_end: date
    as_of: date
    schedule: pd.DataFrame
    slate: pd.DataFrame
    outlook: pd.DataFrame
    teams: pd.DataFrame
    skaters: pd.DataFrame
    goalies: pd.DataFrame


def build_snapshot(client: NHLClient, target: date, as_of: date | None = None,
                   store: GameStore | None = None) -> WeeklySnapshot:
    """Build the snapshot for the fantasy week containing ``target``.

    Args:
        client: NHL API client.
        target: Any date inside the fantasy week to plan.
        as_of: Form cut-off (defaults to today, capped at ``target``'s week end).
        store: Local game store with the season's games (see :mod:`src.core.game_store`);
            bring it up to date first with :meth:`GameStore.update`.
    """
    store = store or GameStore()
    week_start, week_end = fantasy_week(target)
    as_of = min(as_of or date.today(), week_end + timedelta(days=1))

    sched = client.schedule(week_start, week_end)
    teams = team_context(client, as_of, store)
    outlook = team_week_outlook(sched, week_start, week_end, team_context=teams)
    skaters = skater_week_projection(build_skater_form(client, as_of, store=store), outlook)
    goalies = goalie_week_projection(build_goalie_form(client, as_of, store=store), outlook)

    return WeeklySnapshot(
        week_start=week_start,
        week_end=week_end,
        as_of=as_of,
        schedule=sched,
        slate=daily_slate(sched, week_start, week_end),
        outlook=outlook,
        teams=teams,
        skaters=skaters,
        goalies=goalies,
    )

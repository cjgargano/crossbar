"""Cached data loaders for the Streamlit app.

Streamlit reruns the script on every interaction, so expensive NHL fetches are wrapped
in ``st.cache_data`` (in memory, per server process) on top of the on-disk API cache.

Player and team stats come from the local game store (``data/games/``). Each page load
first downloads any newly completed games (and re-checks the last few days for stat
corrections, at most every few hours); loaders that read the store take its version
as an argument, so their cached results refresh whenever the store changes.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient
from src.puck.actuals import game_points
from src.puck.linemates import TeamLines, build_team_lines
from src.puck.snapshot import WeeklySnapshot, build_snapshot

WEEK_OPTIONS = {"This week": 0, "Next week": 1}

# Rolling windows the pages can compare against the season (label -> days).
COMPARE_WINDOWS = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30}
DEFAULT_WINDOW = "Last 14 days"

# Bump when WeeklySnapshot's contents change so a running app drops stale cached copies.
SNAPSHOT_VERSION = 9


@st.cache_resource
def nhl_client() -> NHLClient:
    return NHLClient()


@st.cache_resource
def game_store() -> GameStore:
    return GameStore()


def sync_games() -> float:
    """Download newly completed games (with a progress bar) and return the store's version.

    Cheap when nothing is new: it checks the cached schedule against the store's index.
    The sidebar's Refresh button sets ``force_sync`` to re-check the last few days now.
    """
    store, client = game_store(), nhl_client()
    force = st.session_state.pop("force_sync", False)
    today = date.today()
    season_start, _ = client.season_dates(today)
    end = today - timedelta(days=1)
    if end >= season_start and not store.pending(client, season_start, end, force=force).empty:
        bar = st.progress(0.0, text="Checking for new NHL games...")

        def progress(done: int, total: int, label: str) -> None:
            bar.progress(done / total, text=f"Downloading NHL games: {done} / {total} ({label})")

        store.update(client, season_start, end, force=force, progress=progress)
        bar.empty()
    return store.version()


@st.cache_data(ttl=3600, show_spinner=False)
def load_snapshot(target: date, as_of: date, version: int = SNAPSHOT_VERSION,
                  store_version: float = 0.0) -> WeeklySnapshot:
    return build_snapshot(nhl_client(), target, as_of=as_of, store=game_store())


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_schedule(start: date, end: date) -> pd.DataFrame:
    """NHL regular-season games between two dates (inclusive)."""
    return nhl_client().schedule(start, end)


@st.cache_data(ttl=3600, show_spinner=False)
def load_team_lines(teams: tuple[str, ...], as_of: date) -> dict[str, TeamLines]:
    """Recent lines and power-play units for the given teams (see src/puck/linemates.py)."""
    return build_team_lines(nhl_client(), set(teams), as_of)


@st.cache_data(ttl=3600, show_spinner=False)
def load_game_points(skater_ids: tuple[int, ...], goalie_ids: tuple[int, ...], start: date, end: date,
                     store_version: float = 0.0) -> pd.DataFrame:
    """Fantasy points my players actually scored in each game between two dates."""
    return game_points(game_store(), list(skater_ids), list(goalie_ids), start, end)


@st.cache_data(show_spinner=False)
def _snipe_forecast(mtime: float) -> pd.DataFrame | None:
    from src.snipe.forecast import load_forecast
    return load_forecast()


def snipe_forecast() -> pd.DataFrame | None:
    """The SNIPE per-game forecast, redone first if new games have arrived since it was made.

    Re-forecasting uses the saved model (about 10 seconds); fitting the model stays in
    ``scripts/update_snipe.py``. Returns None if that script has never been run. If the
    re-forecast fails, the previous forecast is shown.
    """
    from src.snipe import forecast as snipe
    path = snipe.FORECAST_PATH
    current = _snipe_forecast(path.stat().st_mtime) if path.exists() else None
    if snipe.MODEL_PATH.exists() and snipe.is_stale(current, game_store().version(), date.today()):
        try:
            with st.spinner("Updating SNIPE projections with the latest games..."):
                snipe.run(store=game_store(), client=nhl_client(), allow_refit=False, log=lambda _m: None)
        except Exception as exc:  # never break the page over the beta column
            st.toast(f"SNIPE forecast update failed: {exc}", icon=":material/warning:")
        if path.exists():
            current = _snipe_forecast(path.stat().st_mtime)
    return current


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_player_pool() -> pd.DataFrame:
    """Every player on a current NHL roster: player_id, name, team, position."""
    return nhl_client().rosters()


def selected_target() -> date:
    """Date inside the fantasy week chosen in the sidebar."""
    offset = WEEK_OPTIONS.get(st.session_state.get("week_choice", "This week"), 0)
    return date.today() + timedelta(days=7 * offset)


def current_snapshot() -> WeeklySnapshot:
    """Snapshot for the sidebar-selected week (after bringing the game store up to date)."""
    store_version = sync_games()
    with st.spinner("Loading NHL schedules and stats..."):
        return load_snapshot(selected_target(), date.today(), SNAPSHOT_VERSION, store_version)

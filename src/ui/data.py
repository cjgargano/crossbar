"""Cached data loaders for the Streamlit app.

Streamlit reruns the script on every interaction, so expensive NHL fetches are wrapped
in ``st.cache_data`` (in memory, per server process) on top of the on-disk API cache.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.core.nhl_client import NHLClient
from src.puck.snapshot import WeeklySnapshot, build_snapshot

WEEK_OPTIONS = {"This week": 0, "Next week": 1}

# Rolling windows the pages can compare against the season (label -> days).
COMPARE_WINDOWS = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30}
DEFAULT_WINDOW = "Last 14 days"

# Bump when WeeklySnapshot's contents change so a running app drops stale cached copies.
SNAPSHOT_VERSION = 6


@st.cache_resource
def nhl_client() -> NHLClient:
    return NHLClient()


@st.cache_data(ttl=3600, show_spinner=False)
def load_snapshot(target: date, as_of: date, version: int = SNAPSHOT_VERSION) -> WeeklySnapshot:
    return build_snapshot(nhl_client(), target, as_of=as_of)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_player_pool() -> pd.DataFrame:
    """Every player on a current NHL roster: player_id, name, team, position."""
    return nhl_client().rosters()


def selected_target() -> date:
    """Date inside the fantasy week chosen in the sidebar."""
    offset = WEEK_OPTIONS.get(st.session_state.get("week_choice", "This week"), 0)
    return date.today() + timedelta(days=7 * offset)


def current_snapshot() -> WeeklySnapshot:
    """Snapshot for the sidebar-selected week, with a spinner on first load."""
    with st.spinner("Fetching NHL schedules and stats (the first load takes about a minute)..."):
        return load_snapshot(selected_target(), date.today(), SNAPSHOT_VERSION)

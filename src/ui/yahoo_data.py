"""Cached Yahoo loaders for the Streamlit app.

Yahoo data is optional: if ``.env`` has no league ID or saved token, or Yahoo can't be
reached, these return ``None`` / empty results and the app falls back to the roster saved
in ``data/roster.json``. Results are cached for 15 minutes (the client's own disk cache
works the same way); the sidebar's refresh button fetches fresh data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd
import streamlit as st

from src.core.yahoo_client import YahooClient, YahooConfigError, YahooSettings, has_saved_token
from src.puck import yahoo_league as yl
from src.puck.roster import RosterPlayer
from src.ui.data import WEEK_OPTIONS, load_player_pool

LIVE_TTL = 15 * 60


@dataclass
class YahooView:
    """The league for the selected week, with Yahoo players matched to NHL IDs."""

    league: yl.LeagueWeek
    ids: dict[int, int]              # yahoo_id -> NHL player_id
    fetched_at: datetime

    @property
    def unmatched(self) -> list[yl.YahooPlayer]:
        return [p for p in self.league.all_players() if p.yahoo_id not in self.ids]

    def problems(self, pool: pd.DataFrame) -> list[str]:
        """Yahoo-to-NHL matching problems (see :func:`yahoo_league.match_problems`)."""
        return yl.match_problems(self.league.all_players(), self.ids, pool)

    def roster(self, team_id: int) -> list[RosterPlayer]:
        return yl.to_roster(self.league.rosters.get(team_id, []), self.ids)

    @property
    def my_roster(self) -> list[RosterPlayer]:
        return self.roster(self.league.my_team_id)

    @property
    def opponent_roster(self) -> list[RosterPlayer] | None:
        if self.league.opponent_id is None:
            return None
        return self.roster(self.league.opponent_id)

    @property
    def ownership(self) -> dict[int, str]:
        return yl.ownership(self.league, self.ids)


def yahoo_configured() -> bool:
    """True when .env has the app keys, a league ID and a saved sign-in."""
    try:
        YahooSettings.from_env(require_league=True)
    except YahooConfigError:
        return False
    return has_saved_token()


def _client_class() -> type[YahooClient]:
    import importlib
    return importlib.import_module("src.core.yahoo_client").YahooClient


@st.cache_resource
def _cached_client() -> YahooClient:
    return _client_class()()


def yahoo_client() -> YahooClient:
    """The app's shared Yahoo client, rebuilt if the client code changed since it was cached.

    Streamlit keeps the cached object across code reloads, so after an update it could
    still be an instance of the old class (missing newer methods).
    """
    current = _client_class()
    client = _cached_client()
    if type(client) is not current:
        _cached_client.clear()
        client = _cached_client()
    return client


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def _league(week_offset: int, refresh: bool) -> tuple[yl.LeagueWeek, datetime]:
    return yl.fetch_league(yahoo_client(), week_offset, refresh=refresh), datetime.now()


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def _daily(team_id: int, days: tuple[date, ...]) -> dict[date, list[yl.YahooPlayer]]:
    return yl.daily_rosters(yahoo_client(), team_id, list(days))


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def settings_mismatches() -> list[str]:
    """Differences between Yahoo's scoring / lineup settings and CROSSBAR's (empty = all match)."""
    return yl.settings_mismatches(yahoo_client())


def _week_offset() -> int:
    return WEEK_OPTIONS.get(st.session_state.get("week_choice", "This week"), 0)


def yahoo_view(week_offset: int | None = None) -> YahooView | None:
    """The Yahoo league for the selected week, or None if Yahoo isn't set up or can't be reached.

    A failure is shown once as a toast and recorded in ``st.session_state.yahoo_error``
    for the sidebar.
    """
    if not yahoo_configured():
        return None
    offset = _week_offset() if week_offset is None else week_offset
    refresh = bool(st.session_state.pop("yahoo_refresh", False))
    try:
        with st.spinner("Loading your Yahoo league..."):
            league, fetched = _league(offset, refresh)
    except Exception as exc:  # never break the app over Yahoo
        if st.session_state.get("yahoo_error") != str(exc):
            st.toast(f"Couldn't reach Yahoo, using the saved roster: {exc}", icon=":material/link_off:")
        st.session_state.yahoo_error = str(exc)
        return None
    st.session_state.pop("yahoo_error", None)
    ids = yl.match_players(league.all_players(), load_player_pool())
    return YahooView(league, ids, fetched)


def daily_rosters(view: YahooView, team_id: int, days: list[date]) -> dict[date, list[tuple[RosterPlayer, str]]]:
    """A team's real lineup on each of ``days``: (player, Yahoo slot) pairs, NHL-matched players only."""
    if not days:
        return {}
    try:
        raw = _daily(team_id, tuple(days))
    except Exception as exc:
        st.toast(f"Couldn't load Yahoo lineups: {exc}", icon=":material/link_off:")
        return {}
    out = {}
    for d, players in raw.items():
        out[d] = [(rp, p.slot) for p in players if p.yahoo_id in view.ids
                  for rp in yl.to_roster([p], view.ids)]
    return out


def ownership_map() -> tuple[dict[int, str] | None, list[str]]:
    """NHL player ID -> owner key for player tables (None when Yahoo isn't connected), plus any
    Yahoo-to-NHL matching problems that could make an owned player look like a free agent."""
    view = yahoo_view()
    if view is None:
        return None, []
    return view.ownership, view.problems(load_player_pool())


def roster_signature(players: list[RosterPlayer]) -> tuple:
    return tuple(sorted((p.player_id, tuple(p.positions), p.status) for p in players))


def game_point_ids(day_rosters: dict[date, list[tuple[RosterPlayer, str]]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(skater IDs, goalie IDs) of everyone in a set of daily rosters."""
    players = {p.player_id: p for roster in day_rosters.values() for p, _ in roster}
    skaters = tuple(sorted(i for i, p in players.items() if not p.is_goalie))
    goalies = tuple(sorted(i for i, p in players.items() if p.is_goalie))
    return skaters, goalies


def pool_teams(players: list[RosterPlayer], pool: pd.DataFrame) -> None:
    """Refresh NHL teams from the roster pool in place (trades, call-ups)."""
    team_now = dict(zip(pool["player_id"], pool["team"]))
    for p in players:
        p.team = team_now.get(p.player_id, p.team)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _season_end() -> date:
    end = getattr(yahoo_client().league_metadata(), "end_date", None)
    return date.fromisoformat(end.decode() if isinstance(end, bytes) else str(end))


def fantasy_season_end() -> date | None:
    """Last day of the Yahoo fantasy season, playoffs included (None if Yahoo can't be read)."""
    try:
        return _season_end()
    except Exception:
        return None


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def _availability(refresh: bool) -> yl.Availability:
    return yl.fetch_availability(yahoo_client(), refresh=refresh)


def availability() -> yl.Availability | None:
    """Top free agents and the waiver list from Yahoo (None if unavailable)."""
    try:
        return _availability(False)
    except Exception as exc:
        st.toast(f"Couldn't load Yahoo free agents: {exc}", icon=":material/link_off:")
        return None


@st.cache_data(ttl=LIVE_TTL, show_spinner=False)
def _adds_used(team_id: int, week_start: date, week_end: date) -> int:
    from src.puck.add_drop import adds_this_week
    client = yahoo_client()
    team_key = f"{client.query.get_league_key()}.t.{team_id}"
    return adds_this_week(client.transactions(), team_key, week_start, week_end)


def adds_used(view: YahooView) -> int | None:
    """Players you've added this fantasy week (None if Yahoo's transactions can't be read)."""
    try:
        return _adds_used(view.league.my_team_id, view.league.week_start, view.league.week_end)
    except Exception:
        return None


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def _search(name: str, team: str) -> yl.YahooPlayer | None:
    return yl.search_player(yahoo_client(), name, team)


def yahoo_record(name: str, team: str) -> yl.YahooPlayer | None:
    """Yahoo's record (positions, injury) for one player outside the availability lists."""
    try:
        return _search(name, team)
    except Exception:
        return None

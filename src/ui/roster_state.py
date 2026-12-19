"""Roster state and the week's lineup plan, shared by the Team Profile and Lineup pages.

Both pages work from the same roster (kept in ``st.session_state`` and saved to
``data/roster.json``) and the same optimised plan for the sidebar-selected week, so
numbers match wherever they appear. The Week at a glance section is shown on both.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

from src.puck.actuals import WeekToDate, played_nights, week_to_date
from src.puck.lineup_optimizer import GameValuer, weekly_plan
from src.puck.roster import MAX_HEALTHY_GOALIES, RosterPlayer, load_roster, save_roster, validate_roster
from src.puck.snapshot import WeeklySnapshot
from src.ui.data import current_snapshot, game_store, load_game_points, load_player_pool
from src.ui.theme import WEEK_TILES_KEY


def roster_players() -> list[RosterPlayer]:
    """The roster for this session, loaded from disk the first time."""
    if "roster" not in st.session_state:
        st.session_state.roster = load_roster()
    st.session_state.setdefault("editor_version", 0)
    return st.session_state.roster


def store_roster(players: list[RosterPlayer]) -> None:
    """Save the roster to disk and reset the editor so it shows the saved state."""
    save_roster(players)
    st.session_state.roster = players
    st.session_state.editor_version += 1


def show_issues(roster: list[RosterPlayer]) -> None:
    """Roster-rule errors and warnings (too many players, empty positions, ...)."""
    for issue in validate_roster(roster):
        if issue.level == "error":
            st.error(issue.message, icon=":material/block:")
        else:
            st.warning(issue.message, icon=":material/warning:")


def plan_days(snap: WeeklySnapshot) -> list[date]:
    """Nights left to plan: the whole week, or today onward if the week has started."""
    days = list(pd.date_range(snap.week_start, snap.week_end).date)
    today = date.today()
    return [d for d in days if d >= today] or days


@dataclass
class PageData:
    """Everything a PUCK page needs for the selected week."""

    snap: WeeklySnapshot
    pool: pd.DataFrame          # every player on a current NHL roster
    roster: list[RosterPlayer]
    days: list[date]            # nights being planned
    nightly: pd.DataFrame       # one row per player per game night, with the slot the plan gives him
    summary: pd.DataFrame       # per player: games, starts, proj_fp, lost_fp
    to_date: WeekToDate         # nights already played: actual vs. projected points


def page_data() -> PageData:
    """Load the week's data, refresh each player's NHL team, and run the lineup plan."""
    snap = current_snapshot()
    pool = load_player_pool()
    roster = roster_players()

    # Keep teams current (trades, call-ups) without the user re-entering players.
    team_now = dict(zip(pool["player_id"], pool["team"]))
    for p in roster:
        p.team = team_now.get(p.player_id)

    days = plan_days(snap)
    played = played_nights(snap.week_start, snap.week_end, date.today())
    if roster:
        valuer = GameValuer(snap.skaters, snap.goalies, snap.teams)
        nightly, summary = weekly_plan(roster, valuer, snap.schedule, days)
        points = pd.DataFrame()
        if played:
            points = load_game_points(tuple(p.player_id for p in roster if not p.is_goalie),
                                      tuple(p.player_id for p in roster if p.is_goalie), played[0], played[-1],
                                      game_store().version())
        to_date = week_to_date(roster, valuer, snap.schedule, played, points)
    else:
        nightly, summary = pd.DataFrame(), pd.DataFrame()
        to_date = WeekToDate(played, 0.0, 0.0, pd.DataFrame())
    return PageData(snap, pool, roster, days, nightly, summary, to_date)


def week_subtitle(snap: WeeklySnapshot) -> str:
    return (f"Fantasy week {snap.week_start:%a %b %d} – {snap.week_end:%a %b %d} · "
            f"stats through {snap.as_of:%b %d} (games already played)")


# ---------------------------------------------------------------------- week at a glance

def team_totals(summary: pd.DataFrame, to_date: WeekToDate) -> dict[str, float]:
    """Week-level totals used for the tiles (and, once Yahoo is connected, the opponent comparison).

    ``proj`` covers the nights still to play; ``total`` adds the points already scored.
    """
    proj = float(summary["proj_fp"].sum())
    return {
        "actual": to_date.actual,
        "proj": proj,
        "total": to_date.actual + proj,
        "starts": int(summary["starts"].sum()),
        "games": int(summary["games"].sum()),
        "lost": float(summary["lost_fp"].sum()),
    }


PROJECTION_COLOR = {"ahead": "green", "behind": "red", "close": "yellow"}


def _tile(col: "st.delta_generator.DeltaGenerator", label: str, value: str, **kwargs) -> None:
    """One Week at a glance box.

    Boxes stretch to their row's height, and theme.py gives them a shared minimum height
    (room for a delta line), so every box in both rows is the same size.
    """
    col.metric(label, value, height="stretch", **kwargs)


def matchup_tiles(roster: list[RosterPlayer], mine: dict[str, float], to_date: WeekToDate,
                  opponent: dict[str, float] | None) -> None:
    """Your week totals, with ▲/▼ vs. your opponent once Yahoo provides their roster.

    ``opponent`` is the same dict as ``team_totals`` for the opponent's optimised lineup;
    until Yahoo is connected it is ``None`` and the opponent row shows placeholders.
    """
    def vs(key: str, fmt: str) -> str | None:
        if opponent is None:
            return None
        diff = mine[key] - opponent[key]
        return f"{fmt.format(diff)} vs opponent"

    nights = len(to_date.played_days)
    nights_text = (f"{nights} night{'s' if nights != 1 else ''} played "
                   f"({to_date.played_days[0]:%a %d}{f' – {to_date.played_days[-1]:%a %d}' if nights > 1 else ''})"
                   if nights else "no nights played yet")

    healthy_g = sum(p.is_goalie and p.status == "Active" for p in roster)
    st.markdown("**You**")
    c1, c2, c3, c4, c5 = st.columns(5)
    _tile(c1, "Actual Points Scored", f"{mine['actual']:.1f}" if to_date.has_games else "—",
              delta=vs("actual", "{:+.1f}"),
              help=f"Fantasy points scored so far this week ({nights_text}), assuming you started CROSSBAR's "
                   "recommended lineup each night. Uses your real lineups once Yahoo is connected.")
    if to_date.has_games:
        diff = to_date.vs_projection
        _tile(c2, "Projected Total Points", f"{mine['total']:.1f}", delta=f"{diff:+.1f}",
                  delta_color=PROJECTION_COLOR[to_date.status], delta_description="vs. projection so far",
                  help=f"Actual points so far plus the projection for the nights left. The colored number is "
                       f"actual minus projected for the {nights_text.split(' (')[0]}: green = ahead of "
                       f"projection, red = behind, yellow = within {to_date.close_margin:.1f} pts.")
    else:
        _tile(c2, "Projected Total Points", f"{mine['total']:.1f}",
                  help="Projected fantasy points from the players the optimizer starts each night. Once games "
                       "are played, this adds the actual points scored and shows how you're tracking.")
    _tile(c3, "Starts / games", f"{mine['starts']} / {mine['games']}", delta=vs("starts", "{:+.0f} starts"),
              help="Lineup starts vs. total games your players have (Active and DTD), for the nights left.")
    # Fewer points wasted on the bench is better, so this tile's colors are inverted:
    # fewer than the opponent = green, more = red.
    _tile(c4, "Points left on bench", f"{mine['lost']:.1f}", delta=vs("lost", "{:+.1f}"), delta_color="inverse",
              help="Projected points from players who have a game but don't fit in the lineup, for the nights "
                   "left. Fewer than your opponent shows green; more shows red.")
    _tile(c5, "Healthy goalies", f"{healthy_g} / {MAX_HEALTHY_GOALIES}",
              delta="Over league limit" if healthy_g > MAX_HEALTHY_GOALIES else None,
              delta_color="inverse", delta_arrow="off")

    st.markdown("**Opponent**")
    # Same 5-column grid as your row, so each opponent box sits under the matching box of yours.
    o1, o2, o3, o4, _ = st.columns(5)
    labels = ("Actual Points Scored", "Projected Total Points", "Starts / games", "Points left on bench")
    if opponent is None:
        for col, label in zip((o1, o2, o3, o4), labels):
            _tile(col, label, "—")
        st.caption(":material/link_off: Opponent comparison arrives once Yahoo is connected. Green = better than "
                   "your opponent, red = worse (for bench points, fewer is better).")
    else:
        _tile(o1, labels[0], f"{opponent['actual']:.1f}")
        _tile(o2, labels[1], f"{opponent['total']:.1f}")
        _tile(o3, labels[2], f"{opponent['starts']} / {opponent['games']}")
        _tile(o4, labels[3], f"{opponent['lost']:.1f}")


def week_at_a_glance(data: PageData) -> None:
    """The Week at a glance section: points so far, projected total, and opponent placeholders until Yahoo."""
    st.subheader("Week at a glance")
    played = data.to_date.played_days
    if played:
        span = f"{played[0]:%a %d}" + (f" – {played[-1]:%a %d}" if len(played) > 1 else "")
        st.caption(f"Actual points: {span} (assuming the recommended lineup) · "
                   f"projected: the remaining nights ({data.days[0]:%a %d} onward).")
    elif data.days[0] > data.snap.week_start:
        st.caption(f"Planning the remaining nights ({data.days[0]:%a %d} onward).")
    # The key gives the boxes a CSS hook (see WEEK_TILES_KEY in theme.py) for a shared minimum height.
    with st.container(key=WEEK_TILES_KEY):
        matchup_tiles(data.roster, team_totals(data.summary, data.to_date), data.to_date, opponent=None)

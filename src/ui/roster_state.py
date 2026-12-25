"""Roster state and the week's lineup plan, shared by the Team Profile and Lineup pages.

Both pages work from the same roster (kept in ``st.session_state`` and saved to
``data/roster.json``) and the same optimised plan for the sidebar-selected week, so
numbers match wherever they appear. The Week at a glance section is shown on both.

With Yahoo connected, the roster is synced from Yahoo whenever Yahoo's copy changes
(edits made in the app last until then), actual points come from the lineups really set,
and the opponent row compares you with this week's opponent.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

from src.puck.actuals import WeekToDate, lineup_week_to_date, played_nights, week_to_date
from src.puck.lineup_optimizer import GameValuer, weekly_plan
from src.puck.roster import (MAX_HEALTHY_GOALIES, RosterPlayer, apply_overrides, load_overrides, load_roster,
                             prune_overrides, save_overrides, save_roster, validate_roster)
from src.puck.snapshot import WeeklySnapshot
from src.puck.schedule import opponents_on
from src.ui import yahoo_data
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
    yahoo: yahoo_data.YahooView | None = None   # the Yahoo league (None = not connected)
    opponent: dict[str, float] | None = None    # opponent's team_totals for the week
    opponent_to_date: WeekToDate | None = None

    @property
    def opponent_name(self) -> str | None:
        return self.yahoo.league.opponent_name if self.yahoo else None

    @property
    def ownership(self) -> dict[int, str] | None:
        return self.yahoo.ownership if self.yahoo else None


def sync_yahoo_roster(view: yahoo_data.YahooView) -> None:
    """Replace the saved roster with Yahoo's (plus your overrides) whenever Yahoo's copy has changed.

    Status / positions overrides (data/roster_overrides.json) are re-applied on every sync;
    other edits made in the app (added or removed players) last until Yahoo's roster changes
    or a new session starts. ``st.session_state.yahoo_baseline`` keeps Yahoo's own values so
    the roster editor can tell an override from Yahoo's data.
    """
    mine = view.my_roster
    if not mine:
        return
    st.session_state.yahoo_baseline = {p.player_id: p for p in mine}
    sig = yahoo_data.roster_signature(mine)
    if st.session_state.get("yahoo_roster_sig") == sig:
        return
    st.session_state.yahoo_roster_sig = sig
    overrides = load_overrides()
    pruned = prune_overrides(overrides, mine)
    if pruned != overrides:
        save_overrides(pruned)
    target = apply_overrides(mine, pruned)
    if yahoo_data.roster_signature(roster_players()) != yahoo_data.roster_signature(target):
        store_roster(target)  # roster_players() above also sets up the editor


def _real_to_date(view: yahoo_data.YahooView, team_id: int, valuer: GameValuer, sched: pd.DataFrame,
                  played: list[date], pool: pd.DataFrame) -> WeekToDate:
    """A team's week so far from the lineups it really set, scored with Yahoo's official total."""
    game_nights = [d for d in played if opponents_on(sched, d)]
    day_rosters = yahoo_data.daily_rosters(view, team_id, game_nights)
    for roster in day_rosters.values():
        yahoo_data.pool_teams([p for p, _ in roster], pool)
    points = pd.DataFrame()
    if game_nights:
        skaters, goalies = yahoo_data.game_point_ids(day_rosters)
        points = load_game_points(skaters, goalies, game_nights[0], game_nights[-1], game_store().version())
    return lineup_week_to_date(day_rosters, valuer, sched, played, points, view.league.points.get(team_id))


def page_data() -> PageData:
    """Load the week's data, sync the roster from Yahoo, and run the lineup plan."""
    snap = current_snapshot()
    pool = load_player_pool()
    view = yahoo_data.yahoo_view()
    if view is not None and view.league.week_start != snap.week_start:
        view = None  # Yahoo's week doesn't line up with the selected week; don't mix them
    if view is not None:
        sync_yahoo_roster(view)
    roster = roster_players()

    # Keep teams current (trades, call-ups) without the user re-entering players.
    team_now = dict(zip(pool["player_id"], pool["team"]))
    for p in roster:
        p.team = team_now.get(p.player_id)

    days = plan_days(snap)
    played = played_nights(snap.week_start, snap.week_end, date.today())
    valuer = GameValuer(snap.skaters, snap.goalies, snap.teams)
    real = view is not None and bool(played)
    if roster:
        nightly, summary = weekly_plan(roster, valuer, snap.schedule, days)
        if real:
            to_date = _real_to_date(view, view.league.my_team_id, valuer, snap.schedule, played, pool)
        else:
            points = pd.DataFrame()
            if played:
                points = load_game_points(tuple(p.player_id for p in roster if not p.is_goalie),
                                          tuple(p.player_id for p in roster if p.is_goalie), played[0],
                                          played[-1], game_store().version())
            to_date = week_to_date(roster, valuer, snap.schedule, played, points)
    else:
        nightly, summary = pd.DataFrame(), pd.DataFrame()
        to_date = WeekToDate(played, 0.0, 0.0, pd.DataFrame())

    opponent = opp_to_date = None
    opp_roster = view.opponent_roster if view is not None else None
    if opp_roster:
        yahoo_data.pool_teams(opp_roster, pool)
        _, opp_summary = weekly_plan(opp_roster, valuer, snap.schedule, days)
        opp_to_date = (_real_to_date(view, view.league.opponent_id, valuer, snap.schedule, played, pool)
                       if real else WeekToDate(played, 0.0, 0.0, pd.DataFrame()))
        opponent = team_totals(opp_summary, opp_to_date)
    return PageData(snap, pool, roster, days, nightly, summary, to_date, view, opponent, opp_to_date)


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
                  opponent: dict[str, float] | None, opponent_name: str | None = None) -> None:
    """Your week totals, with ▲/▼ vs. your opponent when Yahoo provides their roster.

    ``opponent`` is the same dict as ``team_totals`` for the opponent: their real points so
    far plus their optimised lineup for the nights left. Without Yahoo it is ``None`` and the
    opponent row shows placeholders.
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
              help=(f"Yahoo's official fantasy points so far this week ({nights_text}), from the lineups you "
                    "actually set." if to_date.real_lineups else
                    f"Fantasy points scored so far this week ({nights_text}), assuming you started CROSSBAR's "
                    "recommended lineup each night. Uses your real lineups when Yahoo is connected."))
    if to_date.has_games:
        diff = to_date.vs_projection
        _tile(c2, "Projected Total Points", f"{mine['total']:.1f}", delta=f"{diff:+.1f}",
                  delta_color=PROJECTION_COLOR[to_date.status], delta_description="vs. projection so far",
                  help=f"Actual points so far plus the projection for the nights left. The colored number is "
                       f"actual minus projected (for the players you started) for the "
                       f"{nights_text.split(' (')[0]}: green = ahead of "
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

    st.markdown(f"**Opponent** · {opponent_name}" if opponent_name else "**Opponent**")
    # Same 5-column grid as your row, so each opponent box sits under the matching box of yours.
    o1, o2, o3, o4, _ = st.columns(5)
    labels = ("Actual Points Scored", "Projected Total Points", "Starts / games", "Points left on bench")
    if opponent is None:
        for col, label in zip((o1, o2, o3, o4), labels):
            _tile(col, label, "—")
        st.caption(":material/link_off: Opponent comparison arrives once Yahoo is connected. Green = better than "
                   "your opponent, red = worse (for bench points, fewer is better).")
    else:
        _tile(o1, labels[0], f"{opponent['actual']:.1f}" if to_date.has_games else "—",
              help="Yahoo's official points for your opponent so far this week.")
        _tile(o2, labels[1], f"{opponent['total']:.1f}",
              help="Their points so far plus CROSSBAR's projection for the nights left, assuming they "
                   "start their best lineup each night.")
        _tile(o3, labels[2], f"{opponent['starts']} / {opponent['games']}")
        _tile(o4, labels[3], f"{opponent['lost']:.1f}")
        st.caption("Green = better than your opponent, red = worse (for bench points, fewer is better). "
                   "Their remaining nights assume they start their best lineup.")


def week_at_a_glance(data: PageData) -> None:
    """The Week at a glance section: points so far, projected total, and the opponent comparison."""
    st.subheader("Week at a glance")
    played = data.to_date.played_days
    if played:
        span = f"{played[0]:%a %d}" + (f" – {played[-1]:%a %d}" if len(played) > 1 else "")
        how = ("Yahoo's official score, from the lineups you set" if data.to_date.real_lineups
               else "assuming the recommended lineup")
        st.caption(f"Actual points: {span} ({how}) · "
                   f"projected: the remaining nights ({data.days[0]:%a %d} onward).")
    elif data.days[0] > data.snap.week_start:
        st.caption(f"Planning the remaining nights ({data.days[0]:%a %d} onward).")
    # The key gives the boxes a CSS hook (see WEEK_TILES_KEY in theme.py) for a shared minimum height.
    with st.container(key=WEEK_TILES_KEY):
        matchup_tiles(data.roster, team_totals(data.summary, data.to_date), data.to_date,
                      opponent=data.opponent, opponent_name=data.opponent_name)

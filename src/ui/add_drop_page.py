"""Add / Drop page: three ways to work the waiver wire.

* **By position**: the best free agents at a position (up to 20) and your top 3 drops to
  make room, with each free agent's gain against each of those drops.
* **Add a player**: you've spotted someone; your top 3 drops for him.
* **Make room**: someone's coming back from IR+ / NA (or you just need a spot); your top 3
  drops.

Every move is scored by re-running the start/sit plan with the swap made (see
src/puck/add_drop.py) and checked for roster balance. Line, linemates and power-play role
are shown for everyone involved, and hold flags from Team Profile are respected.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.puck import add_drop as ad
from src.puck.lineup_optimizer import GameValuer
from src.puck.linemates import TeamLines, player_lines, short_name
from src.puck.roster import (BENCH_SPOTS, MAX_HEALTHY_GOALIES, STARTING_SLOTS, RosterPlayer, apply_overrides,
                             default_positions, load_holds, load_overrides)
from src.puck.schedule import opponents_on
from src.puck.yahoo_league import OUT_STATUSES, YahooPlayer, match_players
from src.ui import yahoo_data
from src.ui.data import (SNAPSHOT_VERSION, load_player_pool, load_schedule, load_snapshot, load_team_lines,
                         sync_games)
from src.ui.theme import color_gain, fit_height, page_header, styled

MODES = ("By position", "Add a player", "Make room")
HORIZONS = ("Rest of this week", "Next week", "Both", "Rest of season")
DEFAULT_HORIZON = "Both"
POSITIONS = ("C", "LW", "RW", "D", "G")
NOBODY = "nobody"
KIND_LABEL = {"long-term": "⬆ Long-term", "stream": "↻ Stream", "": ""}
TYPE_FILTERS = {"all": "All", "long-term": "⬆ Long-term", "stream": "↻ Stream"}


def _type_filter(key: str) -> str:
    """Pick All / Long-term / Stream; returns 'all', 'long-term' or 'stream'."""
    return st.segmented_control(
        "Type", list(TYPE_FILTERS), default="all", format_func=TYPE_FILTERS.get, key=key,
        help="Long-term: the add is at least as good per game as the drop, a keeper for the rest of the season. "
             "Stream: he helps for the games in this horizon, but the drop is the better player per game.") or "all"
GAIN_HELP = "Change in your projected lineup points over the horizon for this swap. Red = you'd lose points."


# ---------------------------------------------------------------------- data

def _periods(horizon: str, store_version: float, today: date,
             season_end: date | None = None) -> tuple[list[ad.Period], pd.DataFrame, pd.DataFrame]:
    """Planning periods for the horizon, plus this week's skater and goalie tables.

    "Rest of season" is one period from today through the fantasy season's last day: every
    remaining night valued with today's projections and the real NHL schedule (opponents,
    back-to-backs and heavy nights included).
    """
    if horizon == "Rest of season":
        snap = load_snapshot(today, today, SNAPSHOT_VERSION, store_version)
        end = season_end or (today + timedelta(weeks=12))
        sched = load_schedule(today, end)
        days = tuple(d for d in pd.date_range(today, end).date if d in set(sched["date"]))
        valuer = GameValuer(snap.skaters, snap.goalies, snap.teams)
        return [ad.Period(valuer, sched, days)] if days else [], snap.skaters, snap.goalies
    periods, skaters, goalies = [], None, None
    for offset in {"Rest of this week": [0], "Next week": [1], "Both": [0, 1]}[horizon]:
        snap = load_snapshot(today + timedelta(days=7 * offset), today, SNAPSHOT_VERSION, store_version)
        days = tuple(d for d in pd.date_range(snap.week_start, snap.week_end).date if d >= today)
        if days:
            periods.append(ad.Period(GameValuer(snap.skaters, snap.goalies, snap.teams), snap.schedule, days))
        if skaters is None:
            skaters, goalies = snap.skaters, snap.goalies
    return periods, skaters, goalies


def _games_in(p: RosterPlayer, periods: list[ad.Period]) -> int:
    return sum(p.team in opponents_on(per.sched, d) for per in periods for d in per.days)


class Roles:
    """Line, linemates and power-play role for any skater, from recent NHL shift charts."""

    def __init__(self, lines: dict[str, TeamLines], names: dict[int, str], mine: set[int]) -> None:
        self.lines, self.names, self.mine = lines, names, mine

    def _mates(self, mates) -> str:
        return " · ".join(f"{'★ ' if m.player_id in self.mine else ''}"
                          f"{short_name(self.names.get(m.player_id, m.name))}" for m in mates)

    def row(self, p: RosterPlayer) -> dict:
        if p.is_goalie:
            return {"Line": "", "Linemates (5-on-5)": "", "5v5 min/G": None, "PP": ""}
        tl = self.lines.get(p.team or "")
        pl = player_lines(tl, p.player_id) if tl else None
        if pl is None:
            return {"Line": "—", "Linemates (5-on-5)": "Not in the team's recent games", "5v5 min/G": None,
                    "PP": "—"}
        pp = f"{pl.pp_unit} · {pl.pp_share:.0%}" if pl.pp_unit else "—"
        return {"Line": pl.line or "—", "Linemates (5-on-5)": self._mates(pl.linemates),
                "5v5 min/G": pl.es_toi_pg, "PP": pp}


ROLE_HELP = {
    "Line": "Recent even-strength line (L1-L4) or defense pair (D1-D3).",
    "Linemates (5-on-5)": "Most frequent 5-on-5 linemates recently. ★ = on your team.",
    "5v5 min/G": "5-on-5 minutes per game recently.",
    "PP": "Power-play unit and share of his team's power-play time recently.",
    "Long-term": "Expected points per team game against an average opponent (goalies: start share × projected "
                 "points).",
    "Roster after": "Healthy players eligible at each position after the move (a C/LW counts for both).",
    "Starts now": "Nights he starts in your best lineup now, out of his games in the horizon. Dropping someone "
                  "who rarely starts costs little.",
    "Add starts": "Nights the player you're adding would start after this swap, out of his games in the horizon.",
    "Starts": "Nights he'd start in your best lineup after the swap, out of his games in the horizon.",
}
ROLE_CONFIG = {
    "Line": st.column_config.TextColumn("Line", help=ROLE_HELP["Line"]),
    "Linemates (5-on-5)": st.column_config.TextColumn("Linemates (5-on-5)", width="medium",
                                                      help=ROLE_HELP["Linemates (5-on-5)"]),
    "5v5 min/G": st.column_config.NumberColumn("5v5 min/G", format="%.1f", help=ROLE_HELP["5v5 min/G"]),
    "PP": st.column_config.TextColumn("PP", help=ROLE_HELP["PP"]),
    "Long-term": st.column_config.NumberColumn("Long-term", format="%.2f", help=ROLE_HELP["Long-term"]),
    "Roster after": st.column_config.TextColumn("Roster after", help=ROLE_HELP["Roster after"]),
    "Starts now": st.column_config.TextColumn("Starts now", help=ROLE_HELP["Starts now"]),
    "Add starts": st.column_config.TextColumn("Add starts", help=ROLE_HELP["Add starts"]),
    "Starts": st.column_config.TextColumn("Starts", help=ROLE_HELP["Starts"]),
    "Type": st.column_config.TextColumn(
        "Type", help="Long-term: the add is at least as good per game as the drop, a keeper. Stream: he helps "
                     "for the games in this horizon, but the drop is better long-term; you'd likely want him back."),
    "Notes": st.column_config.TextColumn("Notes", width="medium"),
}


# ---------------------------------------------------------------------- tables

def _drop_notes(issues: list[str], held: bool, spread_change: int = 0) -> str:
    notes = []
    if issues:
        notes.append("Unbalanced: " + ", ".join(issues))
    if spread_change > 0:
        notes.append("Forwards less even")
    elif spread_change < 0:
        notes.append("Forwards more even")
    if held:
        notes.append("Prefer to hold")
    return " · ".join(notes)


def _drops_table(df: pd.DataFrame, by_id: dict[int, RosterPlayer], roles: Roles, gain_col: str,
                 gain_label: str, negate: bool = False, add_games: int | None = None) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(df.itertuples(), start=1):
        p = by_id[r.drop_id]
        gain = getattr(r, gain_col)
        row = {"#": i, "Drop": p.name, "Pos": "/".join(p.positions), "Team": p.team or "—",
               gain_label: -gain if negate else gain}
        if add_games is not None:
            row["Add starts"] = f"{r.add_starts}/{add_games}"
        row["Starts now"] = f"{r.drop_starts}/{r.drop_games}"
        if getattr(r, "kind", ""):
            row["Type"] = KIND_LABEL[r.kind]
        row.update({"Long-term": r.drop_lt, **roles.row(p), "Roster after": r.makeup,
                    "Notes": _drop_notes(r.issues, r.held, getattr(r, "spread_change", 0))})
        rows.append(row)
    return pd.DataFrame(rows)


def _show_drops(table: pd.DataFrame, gain_label: str, gain_help: str, inverse: bool = False) -> None:
    if table.empty:
        st.info("No legal drop: every candidate is flagged Never drop or would break the goalie limit.",
                icon=":material/info:")
        return
    if inverse:
        # Pts lost is a forced cost (someone has to go): the smallest loss gets the deepest green.
        losses = table[gain_label]
        worst, best = float(losses.max()), float(losses.min())
        css = [color_gain(worst - v, worst - best) for v in losses]
        sty = styled(table, pos_cols=["Pos"]).apply(lambda _col: css, subset=[gain_label]) \
            .format("{:.1f}", subset=[gain_label])
    else:
        sty = styled(table, pos_cols=["Pos"], gain_cols=[gain_label]).format({gain_label: "{:+.1f}"},
                                                                             subset=[gain_label])
    st.dataframe(sty,
                 hide_index=True, width="stretch", height=fit_height(len(table)),
                 column_config={**ROLE_CONFIG, gain_label: st.column_config.NumberColumn(gain_label, help=gain_help)})


def _fa_notes(pid: int, ctx: dict) -> str:
    notes = []
    yid = ctx["ids_rev"].get(pid)
    if yid is not None and yid in ctx["waivers"]:
        cleared = ctx["waivers"][yid]
        notes.append(f"On waivers until {pd.Timestamp(cleared):%a %b %d}" if cleared else "On waivers")
    y = ctx["yahoo_info"].get(pid)
    if y is not None and y[1]:
        notes.append(f"Yahoo: {y[1]}")
    if y is None and pid not in ctx["goalie_ids"]:
        notes.append("Not found on Yahoo: NHL position shown")
    return " · ".join(notes)


def _fill_yahoo(pids: list[int], ctx: dict, limit: int = 20) -> bool:
    """Look up Yahoo positions / injury for free agents outside Yahoo's lists (cached a day).
    Updates ``ctx`` in place; True if any player's positions or availability changed."""
    changed = False
    by_id = {p.player_id: p for p in ctx["fas"]}
    for pid in pids[:limit]:
        if pid in ctx["yahoo_info"] or pid in ctx["goalie_ids"] or pid not in ctx["all_free"]:
            continue
        p = ctx["all_free"][pid]
        y = yahoo_data.yahoo_record(p.name, p.team or "")
        if y is None:
            continue
        ctx["yahoo_info"][pid] = (y.positions, y.injury)
        if y.injury in OUT_STATUSES and pid in by_id:
            ctx["fas"] = [f for f in ctx["fas"] if f.player_id != pid]
            ctx["skipped"][pid] = f"Yahoo lists him as {y.injury}"
            changed = True
        elif y.positions and list(y.positions) != p.positions:
            p.positions = list(y.positions)
            changed = True
    return changed


# ---------------------------------------------------------------------- modes

def _by_position(ctx: dict) -> None:
    pos = st.segmented_control("Position to add", list(POSITIONS), default="C", key="ad_pos") or "C"
    adds, drops = ad.position_targets(ctx["roster"], ctx["fas"], pos, ctx["periods"], ctx["holds"], n_adds=None)
    if not adds.empty and _fill_yahoo(list(adds["add_id"]), ctx, limit=len(adds)):
        adds, drops = ad.position_targets(ctx["roster"], ctx["fas"], pos, ctx["periods"], ctx["holds"],
                                          n_adds=None)
    if adds.empty:
        st.info(f"No free agent at {pos} has a game in this horizon.", icon=":material/info:")
        return
    by_id = {p.player_id: p for p in ctx["roster"] + ctx["fas"]}

    st.markdown(f"**Your top {len(drops)} drops to make room for a {pos}**")
    _show_drops(_drops_table(drops, by_id, ctx["roles"], "avg_gain", "Avg gain"), "Avg gain",
                f"Average gain in projected lineup points over the horizon across the 10 best {pos} pickups, if "
                "you drop him for one of them.")

    drop_ids = list(drops["drop_id"])
    if not drop_ids:
        return
    drop_lt = dict(zip(drops["drop_id"], drops["drop_lt"]))
    chosen = st.segmented_control("Compare free agents against dropping", drop_ids, default=drop_ids[0],
                                  format_func=lambda d: by_id[d].name, key=f"ad_pos_drop_{pos}") or drop_ids[0]
    want = _type_filter(f"ad_pos_type_{pos}")
    st.markdown(f"**Best free agents at {pos} if you drop {by_id[chosen].name}** (up to {ad.MAX_ADDS_SHOWN})")
    rows = []
    for r in adds.sort_values(f"gain_{chosen}", ascending=False).itertuples():
        kind = ad.kind(r.add_lt, drop_lt[chosen])
        if want != "all" and kind != want:
            continue
        if len(rows) >= ad.MAX_ADDS_SHOWN:
            break
        p = by_id[r.add_id]
        row = {"Add": p.name, "Pos": "/".join(p.positions), "Team": p.team, "Games": r.games,
               "Starts": f"{getattr(r, f'starts_{chosen}')}/{r.games}", "Gain": getattr(r, f"gain_{chosen}"), "Type": KIND_LABEL[kind], "Long-term": r.add_lt}
        if p.is_goalie:
            row["Start share"] = ctx["goalies"]["start_share"].get(r.add_id)
        else:
            row.update(ctx["roles"].row(p))
        row["Notes"] = _fa_notes(r.add_id, ctx)
        rows.append(row)
    if not rows:
        st.info(f"No {TYPE_FILTERS[want].split()[-1].lower()} pickup at {pos} against dropping "
                f"{by_id[chosen].name}. Try All, or compare against another drop.", icon=":material/info:")
        return
    table = pd.DataFrame(rows)
    fmt = {"Gain": "{:+.1f}"} | ({"Start share": "{:.0%}"} if pos == "G" else {})
    st.dataframe(styled(table, pos_cols=["Pos"], gain_cols=["Gain"]).format(fmt, subset=list(fmt), na_rep="–"),
                 hide_index=True, width="stretch", height=fit_height(len(table)),
                 column_config={**ROLE_CONFIG,
                                "Games": st.column_config.NumberColumn("Games", help="His games in the horizon."),
                                "Gain": st.column_config.NumberColumn("Gain", help=GAIN_HELP),
                                "Long-term": st.column_config.NumberColumn(
                                    "Long-term", format="%.2f",
                                    help=f"{ROLE_HELP['Long-term']} {by_id[chosen].name}: {drop_lt[chosen]:.2f}.")})
    st.caption("Gain = change in your projected lineup points if you make the swap, counting only the starts he'd "
               "actually get. Positions are Yahoo's. Drops rank balanced-roster moves first; Never drop players "
               "are never listed.")


def _add_player(ctx: dict) -> None:
    candidates = ctx["all_free"]
    labels = {pid: f"{p.name} ({p.team}, {'/'.join(p.positions)})" for pid, p in candidates.items()}
    pick = st.selectbox("Player to add", sorted(labels, key=labels.get), index=None, format_func=labels.get,
                        placeholder="Type a free agent's name...", key="ad_add_pick",
                        help="Any player no team in your league owns, including players on waivers.")
    if pick is None:
        st.info("Pick a free agent to see whom you'd drop for him.", icon=":material/info:")
        return
    _fill_yahoo([pick], ctx)
    add = candidates[pick]
    periods = ctx["periods"]
    options = ad.drop_options(ctx["roster"], add, periods, ctx["holds"])

    role = ctx["roles"].row(add)
    st.markdown(f"**{add.name}** · {add.team} · {'/'.join(add.positions)}")
    if add.is_goalie:
        c1, c2, c3 = st.columns(3)
        share = ctx["goalies"]["start_share"].get(add.player_id)
        c3.metric("Start share", f"{share:.0%}" if share is not None and pd.notna(share) else "–",
                  help="Share of his team's recent starts.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c3.metric("Line", role["Line"], help=ROLE_HELP["Line"])
        c4.metric("5v5 min/G", f"{role['5v5 min/G']:.1f}" if role["5v5 min/G"] else "–", help=ROLE_HELP["5v5 min/G"])
        c5.metric("Power play", role["PP"], help=ROLE_HELP["PP"])
    c1.metric("Long-term", f"{ad.long_term_value(add, periods[0].valuer):.2f}", help=ROLE_HELP["Long-term"])
    c2.metric("Games in horizon", _games_in(add, periods))
    if not add.is_goalie and role["Linemates (5-on-5)"]:
        st.caption(f"5-on-5 linemates: {role['Linemates (5-on-5)']}")
    note = _fa_notes(add.player_id, ctx)
    if pick in ctx["skipped"]:
        note = " · ".join(x for x in (f"Left out of the By position lists: {ctx['skipped'][pick]}", note) if x)
    if note:
        st.caption(note)

    by_id = {p.player_id: p for p in ctx["roster"]}
    want = _type_filter("ad_add_type")
    if want != "all":
        options = options[options["kind"] == want]
        if options.empty:
            st.info(f"No drop makes {add.name} a {TYPE_FILTERS[want].split()[-1].lower()} add. Try All.",
                    icon=":material/info:")
            return
    st.markdown(f"**Your top {min(ad.TOP_DROPS, len(options))} drops for {add.name}**")
    gain_help = GAIN_HELP
    games = _games_in(add, periods)
    _show_drops(_drops_table(options.head(ad.TOP_DROPS), by_id, ctx["roles"], "gain", "Gain", add_games=games),
                "Gain", gain_help)
    if len(options) > ad.TOP_DROPS:
        with st.expander(f"All {len(options)} possible drops"):
            _show_drops(_drops_table(options, by_id, ctx["roles"], "gain", "Gain", add_games=games), "Gain",
                        gain_help)
    if ctx["horizon"] != "Rest of season":
        _nightly(ctx, add, list(options["drop_id"]), by_id)


def _start_cell(value: float, started: bool, opp: str) -> str:
    if not opp:
        return "No game"
    return f"{'Start' if started else 'Sit'} · {opp} · {value:.1f}"


def _nightly(ctx: dict, add: RosterPlayer, drop_ids: list[int], by_id: dict[int, RosterPlayer]) -> None:
    """Night by night for one swap: who starts and sits, and who else moves in or out of the lineup."""
    if not drop_ids:
        return
    st.markdown("**Night by night: start or sit**")
    drop = st.selectbox("Swap to break down", drop_ids,
                        format_func=lambda d: f"Add {add.name}, drop {by_id[d].name}", key=f"ad_nightly_{add.player_id}",
                        help="Your best lineup each night the swap touches, before and after.")
    nights = ad.night_by_night(ctx["roster"], add, drop, ctx["periods"])
    if nights.empty:
        st.info("Neither player has a game in this horizon.", icon=":material/info:")
        return
    names = {p.player_id: p.name for p in ctx["roster"]}

    def who(ids: list[int]) -> str:
        return ", ".join(names.get(i, str(i)) for i in ids) or "—"

    table = pd.DataFrame({
        "Night": [f"{d:%a %b %d}" for d in nights["date"]],
        f"{add.name} (after)": [_start_cell(v, s_, o) for v, s_, o in
                                zip(nights["add_value"], nights["add_start"], nights["add_opp"])],
        f"{by_id[drop].name} (now)": [_start_cell(v, s_, o) for v, s_, o in
                                      zip(nights["drop_value"], nights["drop_start"], nights["drop_opp"])],
        "Loses his start": [who(x) for x in nights["benched"]],
        "Gains a start": [who(x) if not e else ", ".join(filter(None, [who(x) if x else "",
                                                                      f"{e} slot{'s' if e > 1 else ''} left empty"]))
                          for x, e in zip(nights["promoted"], nights["empty_slots"])],
        "Change": nights["change"],
    })
    total = pd.DataFrame([{"Night": "Total", "Change": float(nights["change"].sum())}])
    table = pd.concat([table, total], ignore_index=True).fillna("")
    st.dataframe(styled(table, gain_cols=["Change"]).format({"Change": "{:+.2f}"}, subset=["Change"]),
                 hide_index=True, width="stretch", height=fit_height(len(table)),
                 column_config={"Change": st.column_config.NumberColumn(
                     "Change", help="Change in your best lineup's projected points that night.")})
    st.caption("Start = in your best lineup that night (most projected points, with Yahoo's position slots). "
               "Values are projected points for that game. For goalies, a start means a G slot; whether he "
               "starts the NHL game is already priced in through his start share.")


def _make_room(ctx: dict) -> None:
    returning = [p for p in ctx["roster"] if p.status in ("IR", "NA")]
    labels = {NOBODY: "Nobody: I just need a roster spot"} | {
        str(p.player_id): f"{p.name} (back from {p.status}, {'/'.join(p.positions)})" for p in returning}
    choice = st.selectbox("Making room for", list(labels), format_func=labels.get, key="ad_room_for",
                          help="Someone coming back from IR+ or NA joins your active roster, so someone has to go. "
                               "He's counted as Active in the lineup plan.")
    activate = None if choice == NOBODY else int(choice)
    options = ad.drop_options(ctx["roster"], None, ctx["periods"], ctx["holds"], activate_id=activate)
    by_id = {p.player_id: p for p in ctx["roster"]}
    who = by_id[activate].name if activate else "a roster spot"
    st.markdown(f"**Your top {ad.TOP_DROPS} drops to make room for {who}**")
    lost_help = ("Projected lineup points you'd lose over the horizon without him"
                 + (f", with {who} back in your lineup." if activate else "."))
    _show_drops(_drops_table(options.head(ad.TOP_DROPS), by_id, ctx["roles"], "gain", "Pts lost", negate=True),
                "Pts lost", lost_help, inverse=True)
    if len(options) > ad.TOP_DROPS:
        with st.expander(f"All {len(options)} possible drops"):
            _show_drops(_drops_table(options, by_id, ctx["roles"], "gain", "Pts lost", negate=True), "Pts lost",
                        lost_help, inverse=True)
    if ctx["horizon"] == "Rest of season":
        st.caption("Ranked by fewest lineup points lost, balanced-roster moves first, over the rest of the season "
                   "with today's projections.")
    else:
        st.caption("Ranked by fewest lineup points lost, balanced-roster moves first. The horizon only covers the "
                   "next week or two, so check Long-term and the line / power-play role before dropping someone "
                   "in a slump.")


# ---------------------------------------------------------------------- page

def _status_row(view: yahoo_data.YahooView, roster: list[RosterPlayer]) -> None:
    used = yahoo_data.adds_used(view)
    active = sum(p.on_active_roster for p in roster)
    limit = sum(STARTING_SLOTS.values()) + BENCH_SPOTS
    healthy_g = sum(p.is_goalie and p.can_start for p in roster)
    counts = ad.makeup(roster)
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2.2])
    if used is None:
        c1.metric("Adds left this week", "?", help="Couldn't read this week's transactions from Yahoo.")
    else:
        left = max(0, ad.MAX_WEEKLY_ADDS - used)
        c1.metric("Adds left this week", f"{left} / {ad.MAX_WEEKLY_ADDS}",
                  delta="No adds left" if left == 0 else None, delta_color="inverse", delta_arrow="off",
                  help=f"League limit: {ad.MAX_WEEKLY_ADDS} adds per fantasy week (Mon–Sun). You've made {used} "
                       f"this week ({view.league.week_start:%b %d} – {view.league.week_end:%b %d}).")
    c2.metric("Open roster spots", f"{max(0, limit - active)}",
              help=f"Starters + bench: {active} / {limit}. With no open spot, every add needs a drop.")
    c3.metric("Healthy goalies", f"{healthy_g} / {MAX_HEALTHY_GOALIES}",
              help="League rule. At the limit, adding a goalie means dropping a healthy goalie.")
    issues = ad.balance_issues(counts)
    c4.metric("Roster makeup (healthy)", "  ".join(f"{pos}{n}" for pos, n in counts.items()),
              delta=("Unbalanced: " + ", ".join(issues)) if issues else None, delta_color="inverse",
              delta_arrow="off",
              help=f"Healthy players eligible at each position. Balance targets: {ad.D_RANGE[0]}-{ad.D_RANGE[1]} D, "
                   f"at least {ad.MIN_PER_FORWARD_POS} at each of C / LW / RW, {ad.GOALIE_RANGE[0]}-"
                   f"{ad.GOALIE_RANGE[1]} healthy G.")


def _yahoo_records(yahoo_info: dict[int, tuple]) -> dict[int, YahooPlayer]:
    """NHL ID -> a minimal YahooPlayer (positions, injury) for :func:`add_drop.free_agent_pool`."""
    return {pid: YahooPlayer(0, "", "", tuple(pos), "FA", inj) for pid, (pos, inj) in yahoo_info.items()}


def render() -> None:
    page_header("PUCK · Waiver wire", "Add / Drop",
                "Find pickups by position, plan the drop for a player you want, or make room for someone returning")
    view = yahoo_data.yahoo_view(week_offset=0)
    if view is None:
        st.info("Add / Drop needs the Yahoo connection (free agents, ownership and your roster). "
                "See the sidebar for its status.", icon=":material/link_off:")
        return
    with st.spinner("Loading Yahoo free agents..."):
        avail = yahoo_data.availability()
    pool = load_player_pool()
    roster = apply_overrides(view.my_roster, load_overrides())  # your status / positions overrides
    yahoo_data.pool_teams(roster, pool)
    _status_row(view, roster)

    c1, c2, c3 = st.columns([3, 3, 2], vertical_alignment="bottom")
    mode = c1.segmented_control("Mode", list(MODES), default=MODES[0], key="ad_mode") or MODES[0]
    horizon = c2.segmented_control("Horizon", list(HORIZONS), default=DEFAULT_HORIZON, key="ad_horizon") \
        or DEFAULT_HORIZON
    min_gp = c3.slider("Min. season games (skaters)", 0, 30, ad.MIN_SEASON_GP, key="ad_min_gp",
                       disabled=mode != "By position",
                       help="For By position: skaters with fewer games are left out (a call-up's two hot games "
                            "aren't a trend).")

    store_version = sync_games()
    today = date.today()
    season_end = yahoo_data.fantasy_season_end() if horizon == "Rest of season" else None
    if season_end:
        season_end += timedelta(weeks=ad.OFFLINE_FINAL_WEEKS)  # the final's offline second week
    with st.spinner("Scoring the rest of the season...") if horizon == "Rest of season" else nullcontext():
        periods, skaters, goalies = _periods(horizon, store_version, today, season_end)
    if not periods:
        st.info("No nights left to plan in this horizon. Try Next week.", icon=":material/info:")
        return

    # Yahoo's records for unowned players it ranks (positions, injury), keyed by NHL ID.
    yahoo_players = (avail.free_agents + avail.waiver_players) if avail else []
    ids = dict(view.ids)
    ids.update(match_players(yahoo_players, pool))
    yahoo_info = {ids[p.yahoo_id]: (p.positions, p.injury) for p in yahoo_players if p.yahoo_id in ids}
    owned = set(view.ownership)
    fas, skipped = ad.free_agent_pool(skaters, goalies, owned, pool, _yahoo_records(yahoo_info), min_gp)

    # Every unowned player for "Add a player", including those the By position lists leave out.
    nhl_pos = dict(zip(pool["player_id"], pool["position"]))
    all_free = {p.player_id: p for p in fas}
    for df, is_g in ((skaters, False), (goalies, True)):
        for pid, row in df.iterrows():
            if pid in owned or pid in all_free or pid not in nhl_pos or pd.isna(row.get("team")):
                continue
            y = yahoo_info.get(pid)
            positions = ["G"] if is_g else (list(y[0]) if y and y[0] else default_positions(nhl_pos[pid]))
            if positions:
                all_free[int(pid)] = RosterPlayer(int(pid), str(row["name"]), str(row["team"]), positions)

    teams = tuple(sorted(pool["team"].dropna().unique()))
    with st.spinner("Loading lines and power-play units..."):
        lines = load_team_lines(teams, today)
    roles = Roles(lines, dict(zip(pool["player_id"], pool["name"])), {p.player_id for p in roster})
    ctx = {"roster": roster, "fas": fas, "all_free": all_free, "skipped": skipped, "periods": periods,
           "horizon": horizon,
           "holds": load_holds(), "roles": roles, "goalies": goalies, "yahoo_info": yahoo_info,
           "ids_rev": {nhl: y for y, nhl in ids.items()}, "waivers": avail.waivers if avail else {},
           "goalie_ids": set(goalies.index)}

    st.caption(f"Horizon: {horizon.lower()} (from tonight). Adds you make now count against this week's limit of "
               f"{ad.MAX_WEEKLY_ADDS}, even if the gain is next week. Hold flags: Team Profile → Roster & positions "
               "(Never drop is never suggested; Prefer to hold ranks after unflagged players who gain points).")
    with st.spinner("Scoring moves against your lineup..."):
        if mode == "By position":
            _by_position(ctx)
        elif mode == "Add a player":
            _add_player(ctx)
        else:
            _make_room(ctx)

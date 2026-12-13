"""My Roster page: enter my players, see their form and the week's start/sit plan."""

from __future__ import annotations

import unicodedata
from datetime import date

import pandas as pd
import streamlit as st

from src.puck.lineup_optimizer import GameValuer, weekly_plan
from src.puck.roster import (
    MAX_HEALTHY_GOALIES,
    POSITIONS,
    STARTING_SLOTS,
    STATUSES,
    RosterPlayer,
    default_positions,
    load_roster,
    save_roster,
    validate_roster,
)
from src.puck.schedule import slate_tier
from src.puck.snapshot import WeeklySnapshot
from src.ui.data import COMPARE_WINDOWS, DEFAULT_WINDOW, current_snapshot, load_player_pool
from src.ui.theme import (
    BLUE,
    TEXT_MUTED,
    TIER_DOT,
    WARNING,
    fit_height,
    format_positions,
    page_header,
    styled,
    with_position_sort,
)

SLOT_ORDER = {pos: i for i, pos in enumerate(STARTING_SLOTS)}
MATCHUP_LABEL = {"easy": "🟢 easy", "avg": "🟡 average", "tough": "🔴 tough"}

# Roster-outlook flag thresholds (documented on the Metric Definitions page).
MISSED_FLAG_MIN = 2       # games missed in the window before flagging
PP_FLAG_CHANGE = 0.15     # change in share of team PP time before flagging a role change
FORWARD_POS = {"C", "LW", "RW"}


# ---------------------------------------------------------------------- state

def _roster() -> list[RosterPlayer]:
    if "roster" not in st.session_state:
        st.session_state.roster = load_roster()
    st.session_state.setdefault("editor_version", 0)
    return st.session_state.roster


def _store(players: list[RosterPlayer]) -> None:
    """Save the roster to disk and reset the editor so it shows the saved state."""
    save_roster(players)
    st.session_state.roster = players
    st.session_state.editor_version += 1


# ---------------------------------------------------------------------- roster entry

def fold_accents(text: str) -> str:
    """'Tim Stützle' -> 'Tim Stutzle', so searches work without special characters."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def _player_label(name: str, team: str, position: str) -> str:
    label = f"{name} · {team} · {position}"
    plain = fold_accents(name)
    return f"{label}  ({plain})" if plain != name else label


def _add_players(roster: list[RosterPlayer], pool: pd.DataFrame) -> None:
    owned = {p.player_id for p in roster}
    options = pool[~pool["player_id"].isin(owned)].sort_values("name")
    labels = {int(r.player_id): _player_label(r.name, r.team, r.position) for r in options.itertuples()}

    col1, col2 = st.columns([5, 1], vertical_alignment="bottom")
    picks = col1.multiselect("Add players", list(labels), format_func=labels.get,
                             placeholder="Type a player's name (accents optional)...",
                             key=f"add_{st.session_state.editor_version}")
    if col2.button("Add", type="primary", disabled=not picks, width="stretch"):
        by_id = pool.set_index("player_id")
        new = [RosterPlayer(player_id=pid, name=by_id.at[pid, "name"], team=by_id.at[pid, "team"],
                            positions=default_positions(by_id.at[pid, "position"]))
               for pid in picks]
        _store(roster + new)
        st.rerun()


def _apply_editor_changes(key: str) -> None:
    """on_change callback: apply table edits to the roster and save immediately."""
    edited_rows = st.session_state[key].get("edited_rows", {})
    players = []
    for i, p in enumerate(st.session_state.roster):
        changes = edited_rows.get(i, edited_rows.get(str(i), {}))
        if changes.get("Remove"):
            continue
        if any(pos in changes for pos in POSITIONS):
            chosen = {pos for pos in p.positions}
            for pos in POSITIONS:
                if pos in changes:
                    (chosen.add if changes[pos] else chosen.discard)(pos)
            p.positions = [pos for pos in POSITIONS if pos in chosen]
        if "Status" in changes and changes["Status"] in STATUSES:
            p.status = changes["Status"]
        players.append(p)
    _store(players)


def _edit_roster(roster: list[RosterPlayer]) -> None:
    df = pd.DataFrame(
        [{"Player": p.name, "Team": p.team or "—", **{pos: pos in p.positions for pos in POSITIONS},
          "Status": p.status, "Remove": False} for p in roster]
    )
    pos_help = ("Tick every position Yahoo lists for him. Positions start from the NHL's listing, "
                "which often differs from Yahoo's (e.g. a winger who plays the other side).")
    key = f"roster_editor_{st.session_state.editor_version}"
    st.data_editor(
        df,
        key=key,
        on_change=_apply_editor_changes,
        args=(key,),
        hide_index=True,
        width="stretch",
        height=fit_height(len(df)),
        disabled=["Player", "Team"],
        column_config={
            **{pos: st.column_config.CheckboxColumn(pos, help=pos_help, width="small") for pos in POSITIONS},
            "Status": st.column_config.SelectboxColumn(
                "Status", options=list(STATUSES), required=True,
                help="Active: can start. Out: on your bench but not playing (day-to-day, scratched). "
                     "IR+ / NA: in those roster spots."),
            "Remove": st.column_config.CheckboxColumn("Remove", help="Tick to remove the player."),
        },
    )
    st.caption("Tick C / LW / RW / D / G to match each player's Yahoo eligibility; the start/sit plan uses "
               "every ticked position. Changes save automatically. Your roster is stored on this computer only "
               "(data/roster.json) and loads the next time you open the app.")


def _show_issues(roster: list[RosterPlayer]) -> None:
    for issue in validate_roster(roster):
        if issue.level == "error":
            st.error(issue.message, icon=":material/block:")
        else:
            st.warning(issue.message, icon=":material/warning:")


# ---------------------------------------------------------------------- analysis

def _plan_days(snap: WeeklySnapshot) -> list[date]:
    """Nights left to plan: the whole week, or today onward if the week has started."""
    days = list(pd.date_range(snap.week_start, snap.week_end).date)
    today = date.today()
    return [d for d in days if d >= today] or days


def _flags(p: RosterPlayer, row: pd.Series | None, n: int) -> str:
    """Attention flags for one player, based on the selected n-day window."""
    if p.team is None:
        return "⚠ Not on an NHL roster"
    if row is None:
        return "No NHL stats this season"
    flags = []
    missed = row.get(f"L{n}_missed")
    if pd.notna(missed) and missed >= MISSED_FLAG_MIN:
        flags.append(f"⚠ Missed {int(missed)} of team's last-{n}-day games")
    change = row.get(f"L{n}_pp_share_change")
    if pd.notna(change) and change >= PP_FLAG_CHANGE:
        flags.append("▲ Bigger PP role")
    elif pd.notna(change) and change <= -PP_FLAG_CHANGE:
        flags.append("▼ Smaller PP role")
    share = row.get(f"L{n}_start_share")
    if p.is_goalie and pd.notna(share):
        flags.append(f"Started {share:.0%} of team games (last {n} days)")
    return " · ".join(flags)


def _outlook_table(roster: list[RosterPlayer], snap: WeeklySnapshot, summary: pd.DataFrame,
                   n: int) -> pd.DataFrame:
    """One row per roster player; the recent-form columns use the selected n-day window."""
    rows = []
    for p in roster:
        src = snap.goalies if p.is_goalie else snap.skaters
        row = src.loc[p.player_id] if p.player_id in src.index else None
        get = (lambda c: row.get(c)) if row is not None else (lambda _c: None)
        season, recent = get("season_fp_pg"), get(f"L{n}_fp_pg")
        s = summary.loc[p.player_id] if p.player_id in summary.index else None
        rows.append({
            "player_id": p.player_id,
            "Player": p.name,
            "Pos": "/".join(p.positions),
            "Team": p.team or "—",
            "Status": p.status,
            "Games": int(s["games"]) if s is not None else 0,
            "Starts": int(s["starts"]) if s is not None else 0,
            "Season FP/G": season,
            f"Last {n}d FP/G": recent,
            "Trend": recent - season if pd.notna(recent) and pd.notna(season) else None,
            "Proj FP/G": get("proj_fp_pg"),
            "Proj pts (started)": float(s["proj_fp"]) if s is not None else 0.0,
            "Flags": _flags(p, row, n),
        })
    return pd.DataFrame(rows).sort_values("Proj pts (started)", ascending=False)


def _position_summary(roster: list[RosterPlayer], outlook: pd.DataFrame, nightly: pd.DataFrame,
                      days: list[date], n: int) -> pd.DataFrame:
    """Totals and averages per fantasy position, in Yahoo order (C, LW, RW, D, G).

    A player eligible at several positions counts toward each of them. Averages skip
    players without a value (e.g. too few games in the window).
    """
    by_id = outlook.set_index("player_id")
    recent_col = f"Last {n}d FP/G"
    rows = []
    for pos in POSITIONS:
        ids = [p.player_id for p in roster if pos in p.positions]
        active = sum(1 for p in roster if pos in p.positions and p.can_start)
        sub = by_id.reindex(ids)
        filled = int((nightly["slot"] == pos).sum()) if not nightly.empty else 0
        capacity = STARTING_SLOTS.get(pos, 0) * len(days)
        rows.append({
            "Position": pos,
            "Players": len(ids),
            "Active": active,
            "Slots": STARTING_SLOTS.get(pos, 0),
            "Slot-nights filled": f"{filled} / {capacity}",
            "Games": int(sub["Games"].sum()) if ids else 0,
            "Starts": int(sub["Starts"].sum()) if ids else 0,
            "Avg season FP/G": sub["Season FP/G"].astype(float).mean() if ids else None,
            f"Avg last {n}d FP/G": sub[recent_col].astype(float).mean() if ids else None,
            "Avg trend": sub["Trend"].astype(float).mean() if ids else None,
            "Avg proj FP/G": sub["Proj FP/G"].astype(float).mean() if ids else None,
            "Proj pts (started)": float(sub["Proj pts (started)"].sum()) if ids else 0.0,
        })
    return pd.DataFrame(rows)


def team_totals(summary: pd.DataFrame) -> dict[str, float]:
    """Week-level totals used for the you-vs-opponent comparison."""
    return {
        "proj": float(summary["proj_fp"].sum()),
        "starts": int(summary["starts"].sum()),
        "games": int(summary["games"].sum()),
        "lost": float(summary["lost_fp"].sum()),
    }


def _matchup_tiles(roster: list[RosterPlayer], mine: dict[str, float],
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

    healthy_g = sum(p.is_goalie and p.status == "Active" for p in roster)
    st.markdown("**You**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Projected points", f"{mine['proj']:.1f}", delta=vs("proj", "{:+.1f}"),
              help="Sum of projected fantasy points from the players the optimizer starts each night.")
    c2.metric("Starts / games", f"{mine['starts']} / {mine['games']}", delta=vs("starts", "{:+.0f} starts"),
              help="Lineup starts vs. total games your players have (active and Out).")
    # Fewer points wasted on the bench is better, so this tile's colors are inverted:
    # fewer than the opponent = green, more = red.
    c3.metric("Points left on bench", f"{mine['lost']:.1f}", delta=vs("lost", "{:+.1f}"), delta_color="inverse",
              help="Projected points from players who have a game but don't fit in the lineup. "
                   "Fewer than your opponent shows green; more shows red.")
    c4.metric("Healthy goalies", f"{healthy_g} / {MAX_HEALTHY_GOALIES}",
              delta="Over league limit" if healthy_g > MAX_HEALTHY_GOALIES else None,
              delta_color="inverse", delta_arrow="off")

    st.markdown("**Opponent**")
    o1, o2, o3, o4 = st.columns(4)
    if opponent is None:
        for col, label in ((o1, "Projected points"), (o2, "Starts / games"), (o3, "Points left on bench")):
            col.metric(label, "—")
        o4.info("Opponent comparison arrives once Yahoo is connected. Green = better than your opponent, "
                "red = worse (for bench points, fewer is better).", icon=":material/link_off:")
    else:
        o1.metric("Projected points", f"{opponent['proj']:.1f}")
        o2.metric("Starts / games", f"{opponent['starts']} / {opponent['games']}")
        o3.metric("Points left on bench", f"{opponent['lost']:.1f}")


def _night_label(d: date, snap: WeeklySnapshot) -> str:
    n = int((snap.schedule["date"] == d).sum())
    if not n:
        return f"{TIER_DOT['none']} {d:%a %d} · no games"
    tier = slate_tier(n)
    return f"{TIER_DOT[tier]} {d:%a %d} · {n} games ({tier})"


def _daily_start_sit(roster: list[RosterPlayer], nightly: pd.DataFrame, snap: WeeklySnapshot,
                     days: list[date]) -> None:
    by_id = {p.player_id: p for p in roster}
    day = st.segmented_control("Night", days, format_func=lambda d: _night_label(d, snap),
                               default=days[0], key="night", label_visibility="collapsed")
    st.caption("🟢 light night (1-5 games) · 🟡 medium (6-9) · 🔴 heavy (10+)")
    if day is None:
        return
    tonight = nightly[nightly["date"] == day].copy()
    tonight["Player"] = tonight["player_id"].map(lambda i: by_id[i].name)
    tonight["Pos"] = tonight["player_id"].map(lambda i: "/".join(by_id[i].positions))
    tonight["Opponent"] = [("vs " if h else "@ ") + o for o, h in zip(tonight["opp"], tonight["home"])]
    tonight["Matchup"] = tonight["rating"].map(MATCHUP_LABEL)
    tonight["Base pts"] = tonight["base"]
    tonight["Proj pts"] = tonight["value"]

    start = tonight[tonight["slot"].isin(STARTING_SLOTS.keys())].copy()
    start = start.assign(order=start["slot"].map(SLOT_ORDER)).sort_values(["order", "value"], ascending=[True, False])
    sit = tonight[tonight["slot"] == "BN"].sort_values("value", ascending=False)
    out = tonight[tonight["slot"] == "OUT"]
    no_game = [p.name for p in roster if p.on_active_roster and p.player_id not in set(tonight["player_id"])]

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**Start** · {len(start)} of {sum(STARTING_SLOTS.values())} slots filled · "
                    f"{start['value'].sum():.1f} projected pts")
        st.dataframe(styled(start.rename(columns={"slot": "Slot"})[["Slot", "Player", "Opponent", "Matchup", "Base pts",
                                                                    "Proj pts"]], pos_cols=["Slot"]),
                     hide_index=True, width="stretch", height=fit_height(len(start)))
    with right:
        st.markdown("**Sit** · has a game but outscored at his positions")
        if sit.empty:
            st.caption("Nobody with a game is left on the bench.")
        else:
            st.dataframe(styled(sit[["Player", "Pos", "Opponent", "Matchup", "Proj pts"]], pos_cols=["Pos"]),
                         hide_index=True,
                         width="stretch", height=fit_height(len(sit)))
        if not out.empty:
            st.markdown(f"**Out** · {', '.join(out['Player'])}")
        if no_game:
            st.caption("No game: " + ", ".join(no_game))
    st.caption("Base pts = expected points against an average opponent. Proj pts adjusts for tonight's opponent: "
               "skaters by how many goals the opponent allows, goalies by how many it scores (two-thirds season, "
               "one-third last 14 days). Matchup: 🟢 easy · 🟡 average · 🔴 tough.")


def _plan_group(title: str, players: list[RosterPlayer], nightly: pd.DataFrame,
                summary: pd.DataFrame, days: list[date]) -> None:
    """One weekly-plan table (forwards, defense or goalies) with weekly totals."""
    if not players:
        return
    day_cols = [f"{d:%a %d}" for d in days]
    rows = []
    for p in players:
        row = {"Player": p.name, "Pos": "/".join(p.positions), **{c: "" for c in day_cols}}
        for r in nightly[nightly["player_id"] == p.player_id].itertuples():
            row[f"{r.date:%a %d}"] = r.slot
        s = summary.loc[p.player_id]
        row.update({"Games": int(s["games"]), "Starts": int(s["starts"]), "Proj pts": float(s["proj_fp"])})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["Starts", "Proj pts"], ascending=False)

    def cell(v: str) -> str:
        if v in STARTING_SLOTS:
            return f"color: {BLUE}; font-weight: 600;"
        if v == "BN":
            return f"color: {TEXT_MUTED};"
        if v == "OUT":
            return f"color: {WARNING};"
        return ""

    total_starts, total_games = int(table["Starts"].sum()), int(table["Games"].sum())
    st.markdown(f"**{title}** · {total_starts} starts from {total_games} games · "
                f"{table['Proj pts'].sum():.1f} projected pts")
    table, pos_map = with_position_sort(table, ["Pos"])
    sty = format_positions(table.style.map(cell, subset=day_cols).format({"Proj pts": "{:.1f}"}), pos_map)
    st.dataframe(sty, hide_index=True, width="stretch", height=fit_height(len(table)),
                 column_config={"Starts": st.column_config.NumberColumn("Starts", help="Nights the plan starts him"),
                                "Games": st.column_config.NumberColumn("Games", help="Nights his team plays")})


def _week_plan(roster: list[RosterPlayer], nightly: pd.DataFrame, summary: pd.DataFrame,
               days: list[date]) -> None:
    active = [p for p in roster if p.on_active_roster]
    goalies = [p for p in active if p.is_goalie]
    defense = [p for p in active if not p.is_goalie and "D" in p.positions and not FORWARD_POS & set(p.positions)]
    forwards = [p for p in active if p not in goalies and p not in defense]
    _plan_group("Forwards", forwards, nightly, summary, days)
    _plan_group("Defense", defense, nightly, summary, days)
    _plan_group("Goalies", goalies, nightly, summary, days)
    st.caption("Position = start him in that slot · BN = has a game, sits on the bench · OUT = unavailable · "
               "blank = no game. Goalie projected points are weighted by how often he's been starting.")


# ---------------------------------------------------------------------- page

def render() -> None:
    snap = current_snapshot()
    pool = load_player_pool()
    roster = _roster()

    # Keep teams current (trades, call-ups) without the user re-entering players.
    team_now = dict(zip(pool["player_id"], pool["team"]))
    for p in roster:
        p.team = team_now.get(p.player_id)

    page_header("PUCK · Start/Sit", "My Roster",
                f"Fantasy week {snap.week_start:%a %b %d} – {snap.week_end:%a %b %d} · "
                f"stats through {snap.as_of:%b %d} (games already played)")

    with st.expander(f"Edit roster & positions ({len(roster)} players)", expanded=not roster,
                     icon=":material/edit:"):
        _add_players(roster, pool)
        if roster:
            _edit_roster(roster)
    _show_issues(roster)

    if not roster:
        st.info("Add your players above to see their projections and a start/sit plan. "
                "Your roster is saved on this computer only (data/roster.json).", icon=":material/info:")
        return

    days = _plan_days(snap)
    valuer = GameValuer(snap.skaters, snap.goalies, snap.teams)
    nightly, summary = weekly_plan(roster, valuer, snap.schedule, days)

    st.subheader("Week at a glance")
    if days[0] > snap.week_start:
        st.caption(f"Planning the remaining nights ({days[0]:%a %d} onward).")
    _matchup_tiles(roster, team_totals(summary), opponent=None)

    st.subheader("Roster outlook")
    choice = st.segmented_control("Compare season against", list(COMPARE_WINDOWS), default=DEFAULT_WINDOW,
                                  key="outlook_window") or DEFAULT_WINDOW
    n = COMPARE_WINDOWS[choice]
    outlook = _outlook_table(roster, snap, summary, n)
    st.dataframe(styled(outlook.drop(columns="player_id"), trend_cols=["Trend"], flag_cols=["Flags"],
                        pos_cols=["Pos"]),
                 hide_index=True, width="stretch", height=fit_height(len(outlook)),
                 column_config={"Flags": st.column_config.TextColumn("Flags", width="large")})
    st.caption(f"FP/G = fantasy points per game under your league scoring. Trend = last {n} days minus season "
               "(▲ hotter, ▼ colder; blank if he hasn't played enough games in the window). "
               "Proj FP/G and the start/sit plan always use the blend of season (50%), last 30 days (30%) and "
               "last 14 days (20%), whichever window is selected. Goalie points are weighted by how often "
               "they've been starting.")

    st.markdown("**Summary by position**")
    pos_summary = _position_summary(roster, outlook, nightly, days, n)
    st.dataframe(styled(pos_summary, trend_cols=["Avg trend"], pos_cols=["Position"]), hide_index=True,
                 width="stretch", height=fit_height(len(pos_summary)),
                 column_config={
                     "Players": st.column_config.NumberColumn(
                         "Players", help="Everyone eligible at this position, any status"),
                     "Active": st.column_config.NumberColumn("Active", help="Eligible players with status Active"),
                     "Slot-nights filled": st.column_config.TextColumn(
                         "Slot-nights filled", help="Starts the plan makes in this slot ÷ (slots × planned nights)"),
                 })
    st.caption("Players eligible at more than one position count toward every position they're eligible for, so "
               "player counts, games, starts and points add up to more than your roster total. Slot-nights filled "
               "is the exception: it counts only where the plan actually starts each player.")

    st.subheader("Start / sit by night")
    _daily_start_sit(roster, nightly, snap, days)

    st.subheader("Weekly lineup plan")
    _week_plan(roster, nightly, summary, days)

"""Team Profile page: enter my players and see how good they are.

Roster entry, recent form vs. season, linemates and strengths/weaknesses by position.
The week's start/sit decisions are on the Lineup page.
"""

from __future__ import annotations

import unicodedata
from datetime import date

import pandas as pd
import streamlit as st

from src.puck.linemates import LINEMATE_GAMES, MIN_PP_SHARE, Linemate, TeamLines, player_lines, short_name
from src.puck.player_form import BLEND_WEIGHTS
from src.puck.roster import (BENCH_SPOTS, HOLD_LABELS, IR_SPOTS, NA_SPOTS, POSITIONS, STARTING_SLOTS, STATUSES,
                             RosterPlayer, load_holds, load_overrides, save_holds, save_overrides,
                              default_positions)
from src.puck.snapshot import WeeklySnapshot
from src.ui.data import COMPARE_WINDOWS, DEFAULT_WINDOW, load_team_lines
from src.ui.roster_state import page_data, show_issues, store_roster, week_at_a_glance, week_subtitle
from src.ui.theme import fit_height, page_header, styled

# Roster-outlook flag thresholds (documented on the Metric Definitions page).
MISSED_FLAG_MIN = 2       # games missed in the window before flagging
PP_FLAG_CHANGE = 0.15     # change in share of team PP time before flagging a role change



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
        store_roster(roster + new)
        st.rerun()


def _override_note(p: RosterPlayer, base: RosterPlayer | None, overrides: dict[int, dict]) -> str:
    """What this player's override changes, vs. Yahoo ('' if none)."""
    o = overrides.get(p.player_id, {})
    if base is None or not o:
        return ""
    parts = []
    if "status" in o:
        parts.append(f"Status (Yahoo: {base.status})")
    if "positions" in o:
        parts.append(f"Positions (Yahoo: {'/'.join(base.positions) or '—'})")
    return " · ".join(parts)


def _apply_editor_changes(key: str, synced: bool) -> None:
    """on_change callback: apply table edits to the roster and save immediately.

    With Yahoo synced, status and positions changes are also saved as overrides (re-applied
    after every sync); ticking Use Yahoo clears a player's override.
    """
    edited_rows = st.session_state[key].get("edited_rows", {})
    holds = load_holds()
    overrides = load_overrides()
    baseline: dict[int, RosterPlayer] = st.session_state.get("yahoo_baseline", {}) if synced else {}
    by_label = {label: code for code, label in HOLD_LABELS.items()}
    players = []
    for i, p in enumerate(st.session_state.roster):
        changes = edited_rows.get(i, edited_rows.get(str(i), {}))
        if changes.get("Remove"):
            continue
        base = baseline.get(p.player_id)
        if changes.get("Use Yahoo") and base is not None:
            overrides.pop(p.player_id, None)
            p.positions, p.status = list(base.positions), base.status
            players.append(p)
            continue
        if any(pos in changes for pos in POSITIONS):
            chosen = {pos for pos in p.positions}
            for pos in POSITIONS:
                if pos in changes:
                    (chosen.add if changes[pos] else chosen.discard)(pos)
            p.positions = [pos for pos in POSITIONS if pos in chosen]
        if "Status" in changes and changes["Status"] in STATUSES:
            p.status = changes["Status"]
        if base is not None:
            o = {}
            if p.status != base.status:
                o["status"] = p.status
            if list(p.positions) != list(base.positions):
                o["positions"] = list(p.positions)
            if o:
                overrides[p.player_id] = o
            else:
                overrides.pop(p.player_id, None)
        if changes.get("Hold") in by_label:
            code = by_label[changes["Hold"]]
            if code:
                holds[p.player_id] = code
            else:
                holds.pop(p.player_id, None)
        players.append(p)
    save_holds(holds)
    if synced:
        save_overrides(overrides)
    store_roster(players)


def _edit_roster(roster: list[RosterPlayer], synced: bool = False) -> None:
    holds = load_holds()
    overrides = load_overrides() if synced else {}
    baseline: dict[int, RosterPlayer] = st.session_state.get("yahoo_baseline", {}) if synced else {}
    rows = []
    for p in roster:
        row = {"Player": p.name, "Team": p.team or "—", **{pos: pos in p.positions for pos in POSITIONS},
               "Status": p.status, "Hold": HOLD_LABELS[holds.get(p.player_id, "")]}
        if synced:
            row["Override"] = _override_note(p, baseline.get(p.player_id), overrides)
            row["Use Yahoo"] = False
        row["Remove"] = False
        rows.append(row)
    df = pd.DataFrame(rows)
    pos_help = ("Tick every position Yahoo lists for him. With Yahoo synced, a change here is kept as an "
                "override until you tick Use Yahoo." if synced else
                "Tick every position Yahoo lists for him. Positions start from the NHL's listing, "
                "which often differs from Yahoo's (e.g. a winger who plays the other side).")
    key = f"roster_editor_{st.session_state.editor_version}"
    st.data_editor(
        df,
        key=key,
        on_change=_apply_editor_changes,
        args=(key, synced),
        hide_index=True,
        width="stretch",
        height=fit_height(len(df)),
        disabled=["Player", "Team", "Override"],
        column_config={
            **{pos: st.column_config.CheckboxColumn(pos, help=pos_help, width="small") for pos in POSITIONS},
            "Status": st.column_config.SelectboxColumn(
                "Status", options=list(STATUSES), required=True,
                help="Only Active players are started or counted in projections. DTD: day-to-day, sits "
                     "and doesn't count toward the roster limit until you set him back to Active. IR: in an IR+ "
                     "slot. NA: in the NA slot." + (" With Yahoo synced, a change here is kept as an override."
                                                    if synced else "")),
            "Hold": st.column_config.SelectboxColumn(
                "Hold", options=list(HOLD_LABELS.values()), required=True,
                help="Drop protection on the Add / Drop page. Never drop: never suggested as a drop. Prefer to "
                     "hold: suggested only when no unflagged drop would gain anything. Kept across Yahoo syncs."),
            "Override": st.column_config.TextColumn(
                "Override", width="medium",
                help="What you've changed from Yahoo. Overrides are re-applied after every sync and removed "
                     "automatically once Yahoo agrees (or the player leaves your roster)."),
            "Use Yahoo": st.column_config.CheckboxColumn(
                "Use Yahoo", help="Tick to clear this player's override and go back to Yahoo's status and positions."),
            "Remove": st.column_config.CheckboxColumn(
                "Remove", help="Tick to remove the player." + (" With Yahoo synced this is a what-if: he comes back "
                                                                 "at the next sync." if synced else "")),
        },
    )
    _roster_slots(roster)
    if synced:
        st.caption("Synced from Yahoo. Status and position changes you make here are kept as **overrides** "
                   "(re-applied after every sync, listed in the Override column; tick Use Yahoo to clear one). "
                   "Added or removed players are what-ifs that last until your Yahoo roster changes or you "
                   "reopen the app. Hold flags are always kept.")
    else:
        st.caption("Tick C / LW / RW / D / G to match each player's Yahoo eligibility; the start/sit plan uses "
                   "every ticked position. Changes save automatically. Your roster is stored on this computer "
                   "only (data/roster.json) and loads the next time you open the app.")


def _roster_slots(roster: list[RosterPlayer]) -> None:
    """Spots used: active roster (starters + bench), the IR+ slots and the NA slot."""
    n_active = sum(p.status == "Active" for p in roster)
    max_active = sum(STARTING_SLOTS.values()) + BENCH_SPOTS
    dtd = [p.name for p in roster if p.status == "DTD"]
    ir = [p.name for p in roster if p.status == "IR"]
    na = [p.name for p in roster if p.status == "NA"]

    def fill(names: list[str], spots: int) -> str:
        return " · ".join(names + ["*empty*"] * max(spots - len(names), 0)) or "—"

    cols = st.columns(3)
    cols[0].markdown(f"**Active roster** {n_active} / {max_active}" + (f"  \nDTD (not counted): {', '.join(dtd)}" if dtd else ""))
    cols[1].markdown(f"**IR+ slots** {len(ir)} / {IR_SPOTS}  \n{fill(ir, IR_SPOTS)}")
    cols[2].markdown(f"**NA slot** {len(na)} / {NA_SPOTS}  \n{fill(na, NA_SPOTS)}")


def _flags(p: RosterPlayer, row: pd.Series | None, n: int) -> str:
    """Attention flags for one player, based on the selected n-day window."""
    if p.team is None:
        return "⚠ Not on an NHL roster"
    if p.status != "Active":
        status = {"DTD": "Day-to-day", "IR": "On IR+", "NA": "In NA slot"}.get(p.status, p.status)
        return f"⚠ {status}: not started or projected"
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


def _linemates_table(roster: list[RosterPlayer], team_lines: dict[str, TeamLines],
                     names: dict[int, str]) -> pd.DataFrame:
    """One row per skater: recent line, 5-on-5 linemates and power-play role.

    Linemates on my roster are starred. Names come from the current NHL rosters when
    available (``names``), since report names can be abbreviated or mis-cased.
    """
    mine = {p.player_id for p in roster}

    def label(mates: list[Linemate]) -> str:
        return " · ".join(f"{'★ ' if m.player_id in mine else ''}{short_name(names.get(m.player_id, m.name))} "
                          f"{m.share:.0%}" for m in mates)

    rows = []
    for p in roster:
        if p.is_goalie:
            continue
        lines = team_lines.get(p.team) if p.team else None
        pl = player_lines(lines, p.player_id) if lines else None
        base = {"Player": p.name, "Pos": "/".join(p.positions), "Team": p.team or "—"}
        if pl is None:
            n = len(lines.game_ids) if lines else LINEMATE_GAMES
            rows.append({**base, "Line": "—", "Linemates (5-on-5)": f"Hasn't played in the team's last {n} games",
                         "5v5 min/G": None, "PP unit": "—", "PP share": None, "PP linemates": "", "Games": "0"})
            continue
        rows.append({
            **base,
            "Line": pl.line or "—",
            "Linemates (5-on-5)": label(pl.linemates),
            "5v5 min/G": pl.es_toi_pg,
            "PP unit": pl.pp_unit or "—",
            "PP share": pl.pp_share,
            "PP linemates": label(pl.pp_linemates),
            "Games": f"{pl.games} / {pl.team_games}",
        })
    df = pd.DataFrame(rows)
    order = {f"L{i}": i for i in range(1, 5)} | {f"D{i}": 10 + i for i in range(1, 4)}
    return df.assign(_o=df["Line"].map(order).fillna(99)).sort_values(["_o", "Player"]).drop(columns="_o")


def _show_linemates(roster: list[RosterPlayer], pool: pd.DataFrame) -> None:
    teams = tuple(sorted({p.team for p in roster if p.team and not p.is_goalie}))
    if not teams:
        return
    with st.spinner("Reading recent shift charts (the first load takes about half a minute)..."):
        team_lines = load_team_lines(teams, date.today())
    names = dict(zip(pool["player_id"], pool["name"]))
    table = _linemates_table(roster, team_lines, names)
    st.dataframe(styled(table, pos_cols=["Pos"]).format({"PP share": "{:.0%}", "5v5 min/G": "{:.1f}"},
                                                                   subset=["PP share", "5v5 min/G"], na_rep="–"),
                 hide_index=True, width="stretch", height=fit_height(len(table)),
                 column_config={
                     "Line": st.column_config.TextColumn(
                         "Line", help="L1–L4 = forward line, D1–D3 = defense pair, numbered by 5-on-5 ice time"),
                     "Linemates (5-on-5)": st.column_config.TextColumn(
                         "Linemates (5-on-5)", width="large",
                         help="Forwards: the two forwards he's played with most. Defense: his most frequent "
                              "partner. % = share of his 5-on-5 time spent with that player. ★ = on your roster."),
                     "PP unit": st.column_config.TextColumn(
                         "PP unit", help=f"PP1 / PP2, from shared power-play time. — = under "
                                         f"{MIN_PP_SHARE:.0%} of his team's power-play time"),
                     "PP share": st.column_config.NumberColumn(
                         "PP share", help="Share of his team's power-play time he was on the ice for"),
                     "PP linemates": st.column_config.TextColumn(
                         "PP linemates", width="large",
                         help="The four teammates he's shared the most power-play time with. ★ = on your roster."),
                     "Games": st.column_config.TextColumn(
                         "Games", help="Games he played out of his team's games used"),
                 })
    st.caption(f"From the NHL's shift charts for each team's last {LINEMATE_GAMES} games: lines as they've actually "
               "been used, not tonight's projected lines. A line change shows up here after a game or two. "
               "★ = linemate on your roster (points for one can mean points for both).")


# ---------------------------------------------------------------------- page

def render() -> None:
    data = page_data()
    snap, pool, roster, days, nightly, summary = (data.snap, data.pool, data.roster, data.days,
                                                  data.nightly, data.summary)
    page_header("PUCK · Team profile", "Team Profile", week_subtitle(snap))
    # Same order as the Lineup page (warnings, then Week at a glance) so the shared
    # section sits in the same spot on both pages.
    show_issues(roster)
    if roster:
        week_at_a_glance(data)

    synced = data.yahoo is not None
    n_over = len(load_overrides()) if synced else 0
    title = "Roster & positions (synced from Yahoo" + (f", {n_over} override{'s' if n_over != 1 else ''})"
                                                         if n_over else ")") if synced else "Edit roster & positions"
    with st.expander(f"{title} ({len(roster)} players)", expanded=not roster, icon=":material/edit:"):
        _add_players(roster, pool)
        if roster:
            _edit_roster(roster, synced)

    if not roster:
        st.info("Add your players above to see their projections, linemates and a start/sit plan. "
                "Your roster is saved on this computer only (data/roster.json).", icon=":material/info:")
        return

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
               f"Proj FP/G and the start/sit plan always use the blend of season ({BLEND_WEIGHTS['season']:.0%}), "
               f"last 30 days ({BLEND_WEIGHTS['L30']:.0%}) and last 14 days ({BLEND_WEIGHTS['L14']:.0%}), "
               "whichever window is selected. Goalie points are weighted by how often "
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

    st.subheader("Linemates")
    _show_linemates(roster, pool)

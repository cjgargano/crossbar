"""Lineup page: what to do this week.

Your projected week against your opponent, tonight's start/sit and the full weekly
plan. Add/drop recommendations will join this page once Yahoo is connected (they need
the free-agent pool).
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src.puck.roster import STARTING_SLOTS, RosterPlayer
from src.puck.schedule import slate_tier
from src.puck.snapshot import WeeklySnapshot
from src.ui.roster_state import page_data, show_issues, week_at_a_glance, week_subtitle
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
FORWARD_POS = {"C", "LW", "RW"}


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
            st.markdown(f"**Out (DTD)** · {', '.join(out['Player'])}")
        if no_game:
            st.caption("No game: " + ", ".join(no_game))
    st.caption("Base pts = expected points against an average opponent. Proj pts adjusts for tonight's opponent: "
               "skaters by how many goals the opponent allows, goalies by how many it scores (70% season, "
               "20% last 30 days, 10% last 14 days). Matchup: 🟢 easy · 🟡 average · 🔴 tough.")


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
    data = page_data()
    snap, roster, days, nightly, summary = data.snap, data.roster, data.days, data.nightly, data.summary
    page_header("PUCK · Lineup recommendations", "Lineup", week_subtitle(snap))

    if not roster:
        st.info("Add your players on the Team Profile page to see your start/sit plan.", icon=":material/info:")
        return
    show_issues(roster)

    week_at_a_glance(data)

    st.subheader("Start / sit by night")
    _daily_start_sit(roster, nightly, snap, days)

    st.subheader("Weekly lineup plan")
    _week_plan(roster, nightly, summary, days)

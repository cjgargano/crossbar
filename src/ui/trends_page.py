"""NHL Trends Snapshot page: league-wide slate, team schedules, player form and goalies."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.puck.player_form import MIN_GP
from src.ui.data import COMPARE_WINDOWS as WINDOWS, DEFAULT_WINDOW, current_snapshot
from src.ui.theme import OWNER_LEGEND, owner_icon, page_header, styled, tier_label
from src.ui.yahoo_data import ownership_map


# view -> (sort column template, ascending, description). "{w}" is replaced by the window label.
SKATER_VIEWS = {
    "Top projected": ("proj_week_fp", False, "Ranked by projected points this week (blended FP/G × games)."),
    "Off-night value": ("proj_off_night_fp", False, "Ranked by points from games on light nights only, when "
                                                    "lineup slots are free."),
    "Hot": ("trend_{w}", False, "Ranked by fantasy points per game in the window minus season FP/G."),
    "Cold": ("trend_{w}", True, "Biggest drops vs. season among the top 150 skaters by season FP/G."),
    "Power-play role": ("pp_change_abs", False, "Biggest changes in share of team power-play time, window vs. season."),
}

POS_FILTER = {"C": "C", "LW": "L", "RW": "R", "D": "D"}


def _my_ids() -> set[int]:
    return {p.player_id for p in st.session_state.get("roster", [])}


def _free_agent_filter(ids: pd.Index, owners: dict[int, str] | None, free_only: bool) -> pd.Index:
    """Players to keep: everyone, or only those no team in the league owns."""
    if not free_only or owners is None:
        return ids
    return ids[~ids.isin(list(owners))]


def _own_caption(owners: dict[int, str] | None) -> str:
    if owners is None:
        return f"Own: {OWNER_LEGEND}. Only your team is known until Yahoo is connected."
    return f"Own: {OWNER_LEGEND}. Ownership from Yahoo, refreshed every 15 minutes."


def _controls(owners: dict[int, str] | None) -> tuple[str, int, int, bool]:
    """Page-wide controls: comparison window, row limit and the free-agent filter."""
    c1, c2, c3 = st.columns([5, 3, 2], vertical_alignment="bottom")
    choice = c1.segmented_control("Compare season against", list(WINDOWS), default=DEFAULT_WINDOW,
                                  key="trend_window") or DEFAULT_WINDOW
    limit = c2.slider("Players to show", 10, 200, 50, step=10, key="trend_limit")
    free_only = c3.toggle("Free agents only", key="trend_free_only", disabled=owners is None,
                          help="Hide players any team in your league owns (needs Yahoo).")
    n = WINDOWS[choice]
    return f"L{n}", n, limit, free_only


def _schedule_tab(snap) -> None:
    st.markdown("**Nightly slate** · 🔴 heavy nights (10+ games) crowd your lineup; 🟢 light nights "
                "(1-5 games) are when bench players and streamers actually get starts.")
    slate = snap.slate.assign(tier=snap.slate["tier"].map(tier_label)).rename(columns={
        "date": "Date", "weekday": "Day", "games": "Games", "teams_playing": "Teams playing", "tier": "Slate"})
    st.dataframe(slate, hide_index=True, width="stretch")

    st.markdown("**Team schedules** · opponent indexes compare this week's opponents with the league average "
                "(1.00). Goals allowed > 1 = soft defenses, good for skaters. Goals scored > 1 = dangerous "
                "offenses, bad for goalies. Goal indexes weight the season 70%, the last 30 days 20% and the last 14 days 10%.")
    names = {"team": "Team", "games": "Games", "off_night_games": "Off-night games", "back_to_backs": "Back-to-backs",
             "opponents": "Opponents", "opp_ga_index": "Opp goals-allowed index",
             "opp_gf_index": "Opp goals-scored index", "opp_sa_index": "Opp shots-allowed index"}
    outlook = snap.outlook[[c for c in names if c in snap.outlook]].rename(columns=names)
    st.dataframe(styled(outlook), hide_index=True, width="stretch", height=560)


def _skaters_tab(snap, w: str, n: int, limit: int, owners: dict[int, str] | None, free_only: bool) -> None:
    form = snap.skaters.copy()
    form = form.loc[_free_agent_filter(form.index, owners, free_only)]
    mine = _my_ids()

    c1, c2, c3 = st.columns([3, 2, 2])
    view = c1.segmented_control("View", list(SKATER_VIEWS), default="Top projected", key="skater_view") \
        or "Top projected"
    positions = c2.multiselect("Positions", list(POS_FILTER), default=list(POS_FILTER), key="skater_pos")
    min_gp = c3.slider("Min. season games", 0, 40, 10, key="skater_min_gp")
    sort_tmpl, ascending, note = SKATER_VIEWS[view]

    form = form[form["pos"].isin([POS_FILTER[p] for p in positions]) & (form["season_GP"] >= min_gp)]
    if view in ("Hot", "Cold", "Power-play role"):
        form = form[form[f"{w}_GP"] >= MIN_GP[w]]
    if view == "Cold":
        form = form.nlargest(150, "season_fp_pg")
    form = form.assign(pp_change_abs=form[f"{w}_pp_share_change"].abs())
    form = form.sort_values(sort_tmpl.format(w=w), ascending=ascending, na_position="last").head(limit)

    label = f"L{n}"
    table = pd.DataFrame({
        "Own": [owner_icon(i, mine, owners) for i in form.index],
        "#": range(1, len(form) + 1),
        "Player": form["name"],
        "Team": form["team"].fillna("—"),
        "Pos": form["pos"],
        "Games": form["games"],
        "Off-night": form["off_night_games"],
        f"Missed {label}": form[f"{w}_missed"],
        "Season FP/G": form["season_fp_pg"],
        f"{label} FP/G": form[f"{w}_fp_pg"],
        "Trend": form[f"trend_{w}"],
        "Proj FP/G": form["proj_fp_pg"],
        "Proj week pts": form["proj_week_fp"],
        "Off-night pts": form["proj_off_night_fp"],
        f"TOI (season → {label})": [f"{a:.1f} → {b:.1f}" if pd.notna(a) and pd.notna(b) else "–"
                                    for a, b in zip(form["season_toi"], form[f"{w}_toi"])],
        f"PP share (season → {label})": [f"{a:.0%} → {b:.0%}" if pd.notna(a) and pd.notna(b) else "–"
                                         for a, b in zip(form["season_pp_share"], form[f"{w}_pp_share"])],
    })
    st.caption(f"{note} Trend = {label} FP/G minus season FP/G (▲ hotter, ▼ colder). "
               f"Missed {label} = team games he sat out in the window (check injury news). "
               f"Projections always use the blended FP/G, whatever window is selected.")
    st.dataframe(styled(table, trend_cols=["Trend"]), hide_index=True, width="stretch", height=640)
    st.caption(_own_caption(owners))


def _goalies_tab(snap, w: str, n: int, limit: int, owners: dict[int, str] | None, free_only: bool) -> None:
    g = snap.goalies
    g = g.loc[_free_agent_filter(g.index, owners, free_only)]
    g = g[g["season_GS"] >= 3].sort_values("proj_week_fp", ascending=False).head(limit)
    mine = _my_ids()
    label = f"L{n}"
    table = pd.DataFrame({
        "Own": [owner_icon(i, mine, owners) for i in g.index],
        "#": range(1, len(g) + 1),
        "Goalie": g["name"],
        "Team": g["team"].fillna("—"),
        "Games": g["games"],
        f"Start share ({label})": g[f"{w}_start_share"],
        "Exp. starts": g["exp_starts"],
        "Season FP/G": g["season_fp_pg"],
        f"{label} FP/G": g[f"{w}_fp_pg"],
        "Trend": g[f"{w}_fp_pg"] - g["season_fp_pg"],
        "Proj week pts": g["proj_week_fp"],
        "SV% (season)": g["season_SV_pct"],
        f"SV% ({label})": g[f"{w}_SV_pct"],
        "GAA (season)": g["season_GAA"],
        f"GAA ({label})": g[f"{w}_GAA"],
    })
    st.caption("Ranked by projected points this week. Expected starts always use the last-14-day share of "
               "team starts × team games; the window toggle changes the comparison columns.")
    st.dataframe(
        styled(table, trend_cols=["Trend"]).format(
            {f"Start share ({label})": "{:.0%}", "SV% (season)": "{:.3f}", f"SV% ({label})": "{:.3f}"}, na_rep="–"),
        hide_index=True, width="stretch", height=640)
    st.caption(_own_caption(owners))


def render() -> None:
    snap = current_snapshot()
    page_header("SNIPE · Public NHL data", "NHL Trends Snapshot",
                f"Fantasy week {snap.week_start:%a %b %d} – {snap.week_end:%a %b %d} · "
                f"stats through {snap.as_of:%b %d}")
    owners, problems = ownership_map()
    if problems:
        st.warning("Some Yahoo players couldn't be matched cleanly, so their ownership may be wrong: "
                   + " · ".join(problems), icon=":material/warning:")
    w, n, limit, free_only = _controls(owners)
    tab1, tab2, tab3 = st.tabs(["Skaters", "Goalies", "Schedule"])
    with tab1:
        _skaters_tab(snap, w, n, limit, owners, free_only)
    with tab2:
        _goalies_tab(snap, w, n, limit, owners, free_only)
    with tab3:
        _schedule_tab(snap)

"""Metric Definitions page: how every calculated (not API-provided) number is derived.

All weights, thresholds and point values are read from the code that uses them, so
this page stays accurate when settings change.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.puck.matchups import (
    RATING_BAND,
    RECENT_DAYS,
    RECENT_WEIGHT,
    SKATER_MATCHUP_WEIGHT,
    WIN_PROB_PER_GOAL,
    goalie_points_per_extra_goal,
)
from src.puck.player_form import BLEND_WEIGHTS, MIN_GP, OFFENSE_STATS
from src.puck.roster import BENCH_SPOTS, IR_SPOTS, MAX_HEALTHY_GOALIES, NA_SPOTS, STARTING_SLOTS
from src.puck.schedule import HEAVY_MIN, LIGHT_MAX
from src.puck.scoring import LEAGUE_SCORING
from src.ui.roster_page import MISSED_FLAG_MIN, PP_FLAG_CHANGE
from src.ui.theme import TREND_THRESHOLD, page_header

STAT_NAMES = {
    "G": "Goals", "A": "Assists", "PM": "Plus/minus", "PPP": "Power-play points", "SHP": "Shorthanded points",
    "GWG": "Game-winning goals", "HIT": "Hits", "BLK": "Blocked shots", "SOG": "Shots on goal",
    "PIM": "Penalty minutes", "FW": "Faceoffs won", "P": "Points",
    "W": "Wins", "GA": "Goals against", "SV": "Saves", "SO": "Shutouts",
}


def _pct(x: float) -> str:
    return f"{x:.0%}"


def metric(name: str, where: str, body: str, formula: str | None = None, note: str | None = None) -> None:
    """One definition card: name, where it appears, explanation, optional formula and note."""
    with st.container(border=True):
        st.markdown(f"#### {name}")
        st.caption(f"Shown on: {where}")
        st.markdown(body)
        if formula:
            st.latex(formula)
        if note:
            st.caption(note)


# ---------------------------------------------------------------------- sections

def _fantasy_points() -> None:
    st.markdown("Every player's value starts from your league's **head-to-head points** scoring. "
                "Raw stats come from the NHL's public stats API; everything on this tab is calculated from them.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Skaters**")
        st.dataframe(pd.DataFrame([{"Stat": f"{STAT_NAMES.get(k, k)} ({k})", "Points": v}
                                   for k, v in LEAGUE_SCORING.skater.items()]), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Goalies**")
        st.dataframe(pd.DataFrame([{"Stat": f"{STAT_NAMES.get(k, k)} ({k})", "Points": v}
                                   for k, v in LEAGUE_SCORING.goalie.items()]), hide_index=True, width="stretch")

    metric("Fantasy points per game (FP/G)", "My Roster, NHL Trends Snapshot",
           "Each stat per game played, multiplied by its point value and added up. Calculated separately for the "
           "season and for each rolling window. Goalie FP/G is per game played, including relief appearances.",
           r"\text{FP/G} = \sum_{\text{stat}} \frac{\text{stat total}}{\text{games played}} \times \text{points per stat}")

    windows = pd.DataFrame([
        {"Window": "Season", "Covers": "Regular-season start through yesterday", "Min. games to show": MIN_GP["season"]},
        *[{"Window": f"Last {n} days", "Covers": f"The {n} days ending yesterday",
           "Min. games to show": MIN_GP[f"L{n}"]} for n in (7, 14, 30)],
    ])
    metric("Rolling windows (season, last 7 / 14 / 30 days)", "Both pages' window toggles",
           "All windows end **yesterday**, so only completed games count. A window's FP/G is left blank when the "
           "player has played fewer than the minimum games in it, because tiny samples swing wildly.")
    st.dataframe(windows, hide_index=True, width="stretch")

    metric("Trend", "My Roster (Roster outlook), NHL Trends Snapshot",
           f"How much better or worse a player has been in the selected window than over his season. "
           f"Shown green ▲ above +{TREND_THRESHOLD:.2f}, red ▼ below −{TREND_THRESHOLD:.2f}, and flat (–) in between. "
           "Blank if the window has too few games.",
           r"\text{Trend} = \text{FP/G}_{\text{window}} - \text{FP/G}_{\text{season}}")

    metric("Hot / Cold views", "NHL Trends Snapshot → Skaters",
           "**Hot** ranks skaters by Trend, highest first. **Cold** takes the 150 skaters with the best season "
           "FP/G and ranks them by Trend, lowest first, so it surfaces good players in slumps rather than fringe "
           "players. Both views require the window's minimum games and the season-games slider.")


def _projections() -> None:
    w = BLEND_WEIGHTS
    metric("Projected FP/G (Proj FP/G)", "My Roster, NHL Trends Snapshot",
           f"A steadier estimate of a player's points per game, blending the season "
           f"({_pct(w['season'])}), last 30 days ({_pct(w['L30'])}) and last 14 days ({_pct(w['L14'])}). "
           "If a window is blank (too few games), its weight is shared among the others. The season gets the "
           "most weight because short windows are noisy.",
           rf"\text{{Proj FP/G}} = {w['season']}\,\text{{FP/G}}_{{season}} + {w['L30']}\,\text{{FP/G}}_{{30d}}"
           rf" + {w['L14']}\,\text{{FP/G}}_{{14d}}",
           note="The 7-day window is shown for comparison but isn't part of the projection.")

    metric("Base pts", "My Roster → Start / sit by night",
           "Expected points for one game against an **average** opponent. For skaters this is Proj FP/G. For "
           "goalies it's Proj FP/G × start share, because a goalie in your lineup only scores if he starts.",
           r"\text{Base}_{\text{goalie}} = \text{start share} \times \text{Proj FP/G}")

    metric("Proj pts (single game)", "My Roster → Start / sit by night, weekly lineup plan",
           "Base pts adjusted for that night's opponent (see the **Matchups** tab). This is the number the "
           "start/sit optimizer uses.")

    metric("Proj week pts", "NHL Trends Snapshot",
           "A player's projected points for the whole fantasy week (Monday–Sunday): the sum of his "
           "opponent-adjusted Proj pts for every game his team plays that week. It ignores your lineup, so it "
           "shows a player's value if he started every game.",
           r"\text{Proj week pts} = \sum_{\text{games this week}} \text{Proj pts}_{\text{game}}")

    metric("Off-night pts", "NHL Trends Snapshot",
           f"The part of Proj week pts that comes from games on **light nights** ({LIGHT_MAX} or fewer NHL games). "
           "Those are the nights you're most likely to have open lineup slots, so this measures streaming value.",
           r"\text{Off-night pts} = \sum_{\text{games on light nights}} \text{Proj pts}_{\text{game}}")

    metric("Proj pts (started) and the Projected points tile", "My Roster",
           "Your points only count when a player is in your lineup. **Proj pts (started)** adds a player's Proj "
           "pts for just the nights the start/sit plan starts him. The **Projected points** tile adds that up "
           "across your roster for the nights left in the week.")

    metric("Goalie start share", "My Roster flags, NHL Trends Snapshot → Goalies",
           "Starts divided by his team's completed games in the window. Projections use the last-14-day share "
           "(falling back to the season share if he has none), capped at 100%.",
           r"\text{start share} = \frac{\text{goalie's starts}}{\text{team's completed games}}")

    metric("Exp. starts and goalie Proj week pts", "NHL Trends Snapshot → Goalies",
           "Expected starts this week, and expected points from them with each opponent's offense factored in.",
           r"\text{Exp. starts} = \text{start share}_{14d} \times \text{team games this week}")


def _matchups() -> None:
    rw = RECENT_WEIGHT
    metric("Team goals for / against per game", "Matchup adjustments, Team schedules",
           "Calculated from the final scores of every completed regular-season game this season, and separately "
           f"for the last {RECENT_DAYS} days.")

    metric("Goals-scored index and goals-allowed index", "NHL Trends Snapshot → Schedule, matchup ratings",
           f"Each team's goals per game divided by the league average, so 1.00 is average. The season counts "
           f"{_pct(1 - rw)} and the last {RECENT_DAYS} days {_pct(rw)}, so hot or cold streaks matter without a "
           "few games dominating. **Goals-allowed > 1** = leaky defense (good for skaters facing them). "
           "**Goals-scored > 1** = dangerous offense (bad for goalies facing them).",
           rf"\text{{index}} = {1 - rw:.2f}\,\frac{{\text{{goals/game}}_{{season}}}}{{\text{{league avg}}}}"
           rf" + {rw:.2f}\,\frac{{\text{{goals/game}}_{{{RECENT_DAYS}d}}}}{{\text{{league avg}}}}",
           note="Goals scored per game gives the goals-scored index; goals allowed per game gives the "
                "goals-allowed index.")

    metric("Shots-allowed index", "NHL Trends Snapshot → Schedule",
           "Season shots allowed per game divided by the league average (season only). Shown for context; it "
           "doesn't feed the projections.")

    metric("Opponent indexes in Team schedules", "NHL Trends Snapshot → Schedule",
           "The average index of a team's opponents across its games this week.")

    offense = ", ".join(s for s in OFFENSE_STATS if s in LEAGUE_SCORING.skater)
    metric("Skater matchup adjustment", "Proj pts, Proj week pts, Off-night pts",
           f"Only the **scoring** part of a skater's points ({offense}) moves with how many goals the opponent "
           f"allows; hits and blocks don't. The effect is damped to {_pct(SKATER_MATCHUP_WEIGHT)} because team "
           "defense only partly predicts one player's night. *Offense share* is the fraction of his season FP/G "
           "that comes from those scoring stats.",
           rf"\text{{Proj pts}} = \text{{Proj FP/G}} \times \left(1 + {SKATER_MATCHUP_WEIGHT}"
           r" \times \text{offense share} \times (\text{opp goals-allowed index} - 1)\right)")

    per_goal = goalie_points_per_extra_goal()
    ga, wpts = LEAGUE_SCORING.goalie.get("GA", 0), LEAGUE_SCORING.goalie.get("W", 0)
    metric("Goalie matchup adjustment", "Proj pts, goalie Proj week pts",
           f"A goalie's expected goals against scale with the opponent's goals-scored index. Each extra expected "
           f"goal costs {ga:+g} points directly and about {_pct(WIN_PROB_PER_GOAL)} of a win ({wpts:g} points), "
           f"so **{per_goal:+.2f} points per extra goal**. Expected goals against start from his season goals "
           "against per game played.",
           r"\text{Proj pts} = \text{start share} \times \left(\text{Proj FP/G} + "
           rf"\text{{GA/GP}} \times (\text{{opp goals-scored index}} - 1) \times ({per_goal:.2f})\right)")

    metric("Matchup rating (🟢 easy · 🟡 average · 🔴 tough)", "My Roster → Start / sit by night",
           f"A label for the index that matters: goals-allowed for skaters, goals-scored for goalies. An opponent "
           f"counts as easy or tough when its index is at least {_pct(RATING_BAND)} better or worse than average "
           f"(outside {1 - RATING_BAND:.2f}–{1 + RATING_BAND:.2f}).")


def _schedule_roles() -> None:
    metric("Slate tiers (🟢 light · 🟡 medium · 🔴 heavy)", "Both pages",
           f"Based on the number of NHL games that night: **light** = {LIGHT_MAX} or fewer, **medium** = "
           f"{LIGHT_MAX + 1}–{HEAVY_MIN - 1}, **heavy** = {HEAVY_MIN} or more ({HEAVY_MIN * 2}+ of 32 teams playing, "
           "so lineup slots run short).")

    metric("Off-night games", "NHL Trends Snapshot", "A team's games this week that fall on light nights.")

    metric("Back-to-backs", "NHL Trends Snapshot → Schedule",
           "Pairs of games on consecutive days for a team this week. Teams often rest their starting goalie in "
           "one of them.")

    metric("Missed games (Missed L7 / L14 / L30) and the ⚠ flag", "Both pages",
           f"Games his current team played in the window that he didn't appear in. The public NHL data has no "
           f"injury feed, so this is the best available sign of an injury, illness or healthy scratch. The roster "
           f"page flags it at {MISSED_FLAG_MIN}+ missed games. Projections still assume he plays: set an injured "
           "player's status to **Out** so the plan sits him.",
           r"\text{Missed} = \text{team games in window} - \text{his games played in window}")

    metric("TOI and PP TOI per game", "NHL Trends Snapshot",
           "Average total ice time and power-play ice time per game, in minutes, for the season and the window.")

    metric("PP share and PP role flags (▲ Bigger PP role / ▼ Smaller PP role)", "Both pages",
           f"Share of his team's power-play time he's on the ice for, which shows whether he's on the top unit. "
           f"The roster page flags a change of {_pct(PP_FLAG_CHANGE)} of team PP time or more between the season "
           "and the window. The Power-play role view ranks the biggest changes.",
           r"\text{PP share change} = \text{PP share}_{\text{window}} - \text{PP share}_{\text{season}}")

    metric("SV% and GAA", "NHL Trends Snapshot → Goalies",
           "Recalculated from totals for each window.",
           r"\text{SV\%} = \frac{\text{saves}}{\text{shots against}} \qquad "
           r"\text{GAA} = \frac{\text{goals against} \times 60}{\text{minutes played}}")


def _start_sit() -> None:
    slots = ", ".join(f"{n} {pos}" for pos, n in STARTING_SLOTS.items())
    metric("Start / sit optimizer", "My Roster",
           f"For each night, every **Active** player whose team plays gets his Proj pts for that opponent. The "
           f"optimizer then fills your starting slots ({slots}) to get the **highest possible total**, using every "
           "position you've ticked for each player, so a C/LW/RW can move to whichever slot helps most. Players "
           "with zero or negative expected points are never started, since an empty slot scores 0 either way. "
           "It's an exact method, not a rule of thumb: it was checked against trying every possible lineup.")

    metric("Slot labels in the plan (C/LW/RW/D/G · BN · OUT)", "My Roster → Start / sit, Weekly lineup plan",
           "**Position** = start him in that slot. **BN** = he has a game but the slots are better used by others. "
           "**OUT** = his status is Out, IR+ or NA, so he's never started. Blank = his team doesn't play.")

    metric("Starts / games", "My Roster",
           "Games = nights his team plays (planned nights only). Starts = nights the plan puts him in a slot. The "
           "tile adds these up across your roster: a big gap means players are stuck on the bench on busy nights.")

    metric("Points left on bench", "My Roster",
           "Projected points from players who have a game but sit (BN) because better options fill their slots. "
           "High values point to a crowded position. Against your opponent, fewer is better (green).",
           r"\text{Points left on bench} = \sum_{\text{BN games}} \text{Proj pts}_{\text{game}}")

    metric("Healthy goalies and roster checks", "My Roster",
           f"Healthy goalies = goalies with status Active (league limit {MAX_HEALTHY_GOALIES}). The roster checks "
           f"also enforce {sum(STARTING_SLOTS.values())} starters + {BENCH_SPOTS} bench, {IR_SPOTS} IR+ and "
           f"{NA_SPOTS} NA spots, and warn when a position has fewer eligible Active players than slots.")

    metric("Planned nights", "My Roster",
           "For the current week, only tonight and later nights are planned (earlier lineups are locked). For "
           "next week, all seven nights.")


def render() -> None:
    page_header("Reference", "Metric Definitions",
                "How every number CROSSBAR calculates is derived. Raw stats, schedules and scores come from the "
                "NHL's public APIs; everything below is calculated from them.")
    tabs = st.tabs(["Fantasy points", "Projections", "Matchups", "Schedule & roles", "Start / sit"])
    for tab, section in zip(tabs, (_fantasy_points, _projections, _matchups, _schedule_roles, _start_sit)):
        with tab:
            section()

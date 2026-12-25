"""Metric Definitions page: how every calculated (not API-provided) number is derived.

All weights, thresholds and point values are read from the code that uses them, so
this page stays accurate when settings change.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.puck.actuals import CLOSE_MIN_POINTS, CLOSE_SHARE
from src.puck.linemates import DEFENSE_PAIRS, FORWARD_LINES, LINEMATE_GAMES, MIN_PP_SHARE, PP_UNIT_SIZE
from src.puck.matchups import (
    GOALIE_EFFECT_WEIGHT,
    GOALIE_INDEX_CAP,
    INDEX_WEIGHTS,
    RATING_BAND,
    SKATER_EFFECT_GP,
    SKATER_EFFECT_MAX,
    WIN_PROB_PER_GOAL,
    goalie_points_per_extra_goal,
)
from src.puck.player_form import BLEND_WEIGHTS, MIN_GP, OFFENSE_STATS
from src.puck.roster import BENCH_SPOTS, IR_SPOTS, MAX_HEALTHY_GOALIES, NA_SPOTS, STARTING_SLOTS
from src.puck.schedule import HEAVY_MIN, LIGHT_MAX
from src.puck.scoring import LEAGUE_SCORING
from src.ui.profile_page import MISSED_FLAG_MIN, PP_FLAG_CHANGE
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
                "Raw stats come from each completed game's NHL boxscore, play-by-play and shift chart, stored on this "
                "computer (data/games/); everything on this tab is calculated from them.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Skaters**")
        st.dataframe(pd.DataFrame([{"Stat": f"{STAT_NAMES.get(k, k)} ({k})", "Points": v}
                                   for k, v in LEAGUE_SCORING.skater.items()]), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Goalies**")
        st.dataframe(pd.DataFrame([{"Stat": f"{STAT_NAMES.get(k, k)} ({k})", "Points": v}
                                   for k, v in LEAGUE_SCORING.goalie.items()]), hide_index=True, width="stretch")

    metric("Fantasy points per game (FP/G)", "Team Profile, NHL Trends Snapshot",
           "Each stat per game played, multiplied by its point value and added up. Calculated separately for the "
           "season and for each rolling window. Goalie FP/G is per game played, including relief appearances.",
           r"\text{FP/G} = \sum_{\text{stat}} \frac{\text{stat total}}{\text{games played}} \times \text{points per stat}")

    windows = pd.DataFrame([
        {"Window": "Season", "Covers": "Regular-season start through yesterday", "Min. games to show": MIN_GP["season"]},
        *[{"Window": f"Last {n} days", "Covers": f"The {n} days ending yesterday",
           "Min. games to show": MIN_GP[f"L{n}"]} for n in (7, 14, 30)],
    ])
    metric("Rolling windows (season, last 7 / 14 / 30 days)", "Window toggles on Team Profile and NHL Trends Snapshot",
           "All windows end **yesterday**, so only completed games count. A window's FP/G is left blank when the "
           "player has played fewer than the minimum games in it, because tiny samples swing wildly.")
    st.dataframe(windows, hide_index=True, width="stretch")

    metric("Trend", "Team Profile (Roster outlook), NHL Trends Snapshot",
           f"How much better or worse a player has been in the selected window than over his season. "
           f"Shown green ▲ above +{TREND_THRESHOLD:.2f}, red ▼ below −{TREND_THRESHOLD:.2f}, and flat (–) in between. "
           "Blank if the window has too few games.",
           r"\text{Trend} = \text{FP/G}_{\text{window}} - \text{FP/G}_{\text{season}}")

    metric("Hot / Cold views", "NHL Trends Snapshot → Skaters",
           "**Hot** ranks skaters by Trend, highest first. **Cold** takes the 150 skaters with the best season "
           "FP/G and ranks them by Trend, lowest first, so it surfaces good players in slumps rather than fringe "
           "players. Both views require the window's minimum games and the season-games slider.")

    metric("How each game's stats are counted", "Every page (the stored game data)",
           "Most stats are read straight from the NHL's boxscore: goals, assists, +/-, hits, blocked shots, shots, "
           "PIM, ice time, goalie saves, shots against and goals against. A few are worked out from the play-by-play "
           "and shift chart, following the NHL's rules:\n\n"
           "- **Power-play / shorthanded points:** each goal lists its scorer, assists and how many skaters each team "
           "had on the ice. A point counts as PP when the scoring team had more skaters, and SH when it had fewer, "
           "not counting an extra attacker for a pulled goalie. Shootout goals don't count.\n"
           "- **Game-winning goal:** the winner's goal that put them one ahead of the loser's final total. None in "
           "a shootout.\n"
           "- **Goalie win:** the winning team's goalie who was in net for the game-winning goal (in a shootout, the "
           "one who finished the game). **Shutout:** a goalie who played the whole game alone and allowed no goals.\n"
           "- **Faceoff wins:** counted from each faceoff's winner.\n"
           "- **PP share and PP opportunities:** from the shift chart, the seconds his team had more skaters with "
           "both goalies in net; separate stretches of power play count as opportunities.",
           note="Games are downloaded again for 3 days after they're played to pick up the NHL's stat corrections. "
                "`python -m scripts.update_games --check` compares the stored season totals with the NHL's.")


def _projections() -> None:
    w = BLEND_WEIGHTS
    metric("Projected FP/G (Proj FP/G)", "Team Profile, NHL Trends Snapshot",
           f"A steadier estimate of a player's points per game, blending the season "
           f"({_pct(w['season'])}), last 30 days ({_pct(w['L30'])}) and last 14 days ({_pct(w['L14'])}). "
           "If a window is blank (too few games), its weight is shared among the others. The season gets the "
           "most weight because short windows are noisy.",
           rf"\text{{Proj FP/G}} = {w['season']}\,\text{{FP/G}}_{{season}} + {w['L30']}\,\text{{FP/G}}_{{30d}}"
           rf" + {w['L14']}\,\text{{FP/G}}_{{14d}}",
           note="These weights were chosen by replaying this season: projecting every player from the games "
                "before each day (Nov 1 – Dec 11) and comparing with what he scored the next week. More season "
                "weight predicted better than more recent weight, for skaters and goalies. The 7-day window is "
                "shown for comparison but isn't part of the projection; adding it made predictions worse.")

    metric("Base pts", "Lineup → Start / sit by night",
           "Expected points for one game against an **average** opponent. For skaters this is Proj FP/G. For "
           "goalies it's Proj FP/G × start share, because a goalie in your lineup only scores if he starts.",
           r"\text{Base}_{\text{goalie}} = \text{start share} \times \text{Proj FP/G}")

    metric("Proj pts (single game)", "Lineup → Start / sit by night, Weekly lineup plan",
           "Base pts adjusted for that night's opponent (see the **Matchups** tab). This is the number the "
           "start/sit optimizer uses.")

    metric("SNIPE pts (beta)", "Lineup → Start / sit by night",
           "A second opinion on one game from the **SNIPE** per-game model (Research → SNIPE notebook), shown "
           "next to Proj pts for comparison. The lineup plan still uses Proj pts. One gradient-boosting model per "
           "scoring stat (goals, assists, PPP, SHP, GWG, +/-, hits, blocks) predicts the expected count for the "
           "game from the player's season, last-14-day, last-season and career rates, the opponent, home/away, "
           "back-to-backs and Proj pts itself. The counts are added up with league scoring and then calibrated on "
           "over a year of games the model hadn't seen. The model trains on every skater-game since 2022-23. In "
           "walk-forward tests on fantasy-relevant players it ranked a night's skaters better than Proj pts "
           "(rank correlation 0.20 vs 0.15) and won about 54% of close start/sit calls. Skaters only.",
           r"\text{SNIPE pts} = a + b\sum_{\text{stats}} \text{points per stat} \times \widehat{\text{count}}"
           r" + c\,\text{rating}",
           note="The app redoes the forecast whenever new games come in, so like Proj pts it always uses form "
                "through the latest completed games, and later nights use today's form. The model itself is refit "
                "weekly by `python -m scripts.update_snipe`. Skaters who haven't played in their team's last 5 games get no "
                "SNIPE number.")

    metric("Proj week pts", "NHL Trends Snapshot",
           "A player's projected points for the whole fantasy week (Monday–Sunday): the sum of his "
           "opponent-adjusted Proj pts for every game his team plays that week. It ignores your lineup, so it "
           "shows a player's value if he started every game.",
           r"\text{Proj week pts} = \sum_{\text{games this week}} \text{Proj pts}_{\text{game}}")

    metric("Off-night pts", "NHL Trends Snapshot",
           f"The part of Proj week pts that comes from games on **light nights** ({LIGHT_MAX} or fewer NHL games). "
           "Those are the nights you're most likely to have open lineup slots, so this measures streaming value.",
           r"\text{Off-night pts} = \sum_{\text{games on light nights}} \text{Proj pts}_{\text{game}}")

    metric("Proj pts (started)", "Team Profile (Roster outlook)",
           "Your points only count when a player is in your lineup. **Proj pts (started)** adds a player's Proj "
           "pts for just the nights the start/sit plan starts him, for the nights left in the week.")

    metric("Actual Points Scored", "Week at a glance (Team Profile, Lineup)",
           "Fantasy points your team has scored on the nights of this fantasy week already played (today's games "
           "count as still to play). With Yahoo connected this is **Yahoo's official score**, from the lineups you "
           "actually set (the same for your opponent). Without Yahoo, CROSSBAR doesn't know the lineup you set, so "
           "it assumes you followed its recommendation: it re-runs the start/sit optimizer for each played night "
           "and adds up what those starters actually scored, from the NHL's per-game stats under your league "
           "scoring. A recommended starter who didn't play (e.g. a goalie who wasn't in net) scores 0.",
           note="Without Yahoo, the re-run uses today's form and roster statuses, not what was known on the night, "
                "so it can differ slightly from the lineup shown that day.")

    metric("Projected Total Points and the vs-projection indicator", "Week at a glance (Team Profile, Lineup)",
           "Actual points already scored plus the projected points (Proj pts (started), summed across your "
           "roster) for the nights left. Once games have been played, the small colored number shows actual "
           "minus projected for the nights played (with Yahoo: the Proj pts of the players you actually started "
           "those nights): **green ▲** = ahead of projection, **red ▼** = behind, "
           f"**yellow** = close (within {_pct(CLOSE_SHARE)} of the points projected for those nights, and never "
           f"less than {CLOSE_MIN_POINTS:g} points).",
           r"\text{Projected Total} = \text{Actual so far} + \sum_{\text{nights left}} \text{Proj pts (started)}"
           r"\qquad \text{vs. projection} = \text{Actual so far} - \text{Projected for nights played}")

    metric("Goalie start share", "Team Profile flags, NHL Trends Snapshot → Goalies",
           "Starts divided by his team's completed games in the window. Projections use the last-14-day share "
           "(falling back to the season share if he has none), capped at 100%.",
           r"\text{start share} = \frac{\text{goalie's starts}}{\text{team's completed games}}")

    metric("Exp. starts and goalie Proj week pts", "NHL Trends Snapshot → Goalies",
           "Expected starts this week, and expected points from them with each opponent's offense factored in.",
           r"\text{Exp. starts} = \text{start share}_{14d} \times \text{team games this week}")


def _sk(gp: int) -> float:
    """Skater-effect strength after ``gp`` opponent games."""
    return SKATER_EFFECT_MAX * gp / (gp + SKATER_EFFECT_GP)


def _matchups() -> None:
    w = INDEX_WEIGHTS
    metric("Team goals for / against per game", "Matchup adjustments, Team schedules",
           "Calculated from the final scores of every completed regular-season game this season, and separately "
           "for the last 30 and last 14 days.")

    metric("Goals-scored index and goals-allowed index", "NHL Trends Snapshot → Schedule, matchup ratings",
           f"Each team's goals per game divided by the league average, so 1.00 is average. The season counts "
           f"{_pct(w['season'])}, the last 30 days {_pct(w['L30'])} and the last 14 days {_pct(w['L14'])}, the same "
           "blend as the player projections. **Goals-allowed > 1** = leaky defense (good for skaters facing them). "
           "**Goals-scored > 1** = dangerous offense (bad for goalies facing them).",
           rf"\text{{index}} = {w['season']:.1f}\,\frac{{\text{{goals/game}}_{{season}}}}{{\text{{league avg}}}}"
           rf" + {w['L30']:.1f}\,\frac{{\text{{goals/game}}_{{30d}}}}{{\text{{league avg}}}}"
           rf" + {w['L14']:.1f}\,\frac{{\text{{goals/game}}_{{14d}}}}{{\text{{league avg}}}}",
           note="Backtested over five seasons (10,320 team-games), predicting each game's goals from indexes "
                "built only on earlier games: this blend beat the previous two-thirds season / one-third last "
                "14 days in every season. Leaning on the season alone did about as well; the recent windows "
                "keep some response to trades and injuries.")

    metric("Shots-allowed index", "NHL Trends Snapshot → Schedule",
           "Season shots allowed per game divided by the league average (season only). Shown for context; it "
           "doesn't feed the projections.")

    metric("Opponent indexes in Team schedules", "NHL Trends Snapshot → Schedule",
           "The average index of a team's opponents across its games this week.")

    offense = ", ".join(s for s in OFFENSE_STATS if s in LEAGUE_SCORING.skater)
    metric("Skater matchup adjustment", "Proj pts, Proj week pts, Off-night pts",
           f"Only the **scoring** part of a skater's points ({offense}) moves with how many goals the opponent "
           "allows; hits and blocks don't. The opponent's **skater effect** is the expected change in goals scored "
           "against them. It grows with the games the opponent has played, because a team's goals allowed only "
           f"becomes a reliable guide as its season fills in: about {_pct(_sk(10))} of the index gap after 10 games, "
           f"{_pct(_sk(35))} after 35 and {_pct(_sk(82))} by season's end. *Offense share* is the fraction of his "
           "season FP/G that comes from those scoring stats.",
           rf"\text{{skater effect}} = {SKATER_EFFECT_MAX}\,\frac{{\text{{opp GP}}}}{{\text{{opp GP}} + "
           rf"{SKATER_EFFECT_GP}}}\,(\text{{opp goals-allowed index}} - 1)"
           r"\qquad \text{Proj pts} = \text{Proj FP/G} \times (1 + \text{offense share} \times "
           r"\text{skater effect})",
           note="Fit on five seasons of games (fit on four, tested on the fifth). Scaling by games played beat a "
                "fixed strength in four of five seasons; capping extreme indexes didn't help skaters.")

    per_goal = goalie_points_per_extra_goal()
    ga, wpts = LEAGUE_SCORING.goalie.get("GA", 0), LEAGUE_SCORING.goalie.get("W", 0)
    metric("Goalie matchup adjustment", "Proj pts, goalie Proj week pts",
           f"A goalie's expected goals against scale with the opponent's goals-scored index. Each extra expected "
           f"goal costs {ga:+g} points directly and about {_pct(WIN_PROB_PER_GOAL)} of a win ({wpts:g} points), "
           f"so **{per_goal:+.2f} points per extra goal**. Expected goals against start from his season goals "
           f"against per game played. Only {_pct(GOALIE_EFFECT_WEIGHT)} of the opponent's index gap carries into "
           f"a game, and the gap is capped at ±{GOALIE_INDEX_CAP:.2f}: offense matters, up to a point. Against "
           f"an offense with a {1 + GOALIE_INDEX_CAP + 0.02:.2f} index, a goalie allowing 3 a game is expected to "
           f"allow {3 * GOALIE_EFFECT_WEIGHT * GOALIE_INDEX_CAP:.2f} more, costing about "
           f"{abs(3 * GOALIE_EFFECT_WEIGHT * GOALIE_INDEX_CAP * per_goal):.1f} points.",
           rf"\text{{goalie effect}} = {GOALIE_EFFECT_WEIGHT}\times\text{{clip}}(\text{{opp goals-scored index}} "
           rf"- 1,\ \pm{GOALIE_INDEX_CAP})"
           r"\qquad \text{Proj pts} = \text{start share} \times \left(\text{Proj FP/G} + "
           rf"\text{{GA/GP}} \times \text{{goalie effect}} \times ({per_goal:.2f})\right)",
           note="Fit on five seasons of games (fit on four, tested on the fifth). Applying the full index "
                "predicted goals against worse than no adjustment: across every range of opponent strength, "
                "actual extra goals ran at a third to a half of the raw index. Smooth curves didn't beat this "
                "capped line.")

    metric("Matchup rating (🟢 easy · 🟡 average · 🔴 tough)", "Lineup → Start / sit by night",
           f"A label for the index that matters: goals-allowed for skaters, goals-scored for goalies. An opponent "
           f"counts as easy or tough when its index is at least {_pct(RATING_BAND)} better or worse than average "
           f"(outside {1 - RATING_BAND:.2f}–{1 + RATING_BAND:.2f}).")


def _schedule_roles() -> None:
    metric("Slate tiers (🟢 light · 🟡 medium · 🔴 heavy)", "Lineup, NHL Trends Snapshot",
           f"Based on the number of NHL games that night: **light** = {LIGHT_MAX} or fewer, **medium** = "
           f"{LIGHT_MAX + 1}–{HEAVY_MIN - 1}, **heavy** = {HEAVY_MIN} or more ({HEAVY_MIN * 2}+ of 32 teams playing, "
           "so lineup slots run short).")

    metric("Off-night games", "NHL Trends Snapshot", "A team's games this week that fall on light nights.")

    metric("Back-to-backs", "NHL Trends Snapshot → Schedule",
           "Pairs of games on consecutive days for a team this week. Teams often rest their starting goalie in "
           "one of them.")

    metric("Missed games (Missed L7 / L14 / L30) and the ⚠ flag", "Team Profile, NHL Trends Snapshot",
           f"Games his current team played in the window that he didn't appear in. The public NHL data has no "
           f"injury feed, so this is the best available sign of an injury, illness or healthy scratch. The Team Profile "
           f"page flags it at {MISSED_FLAG_MIN}+ missed games. Projections still assume he plays: set an injured "
           "player's status to **DTD** or **IR** so the plan sits him.",
           r"\text{Missed} = \text{team games in window} - \text{his games played in window}")

    metric("TOI and PP TOI per game", "NHL Trends Snapshot",
           "Average total ice time and power-play ice time per game, in minutes, for the season and the window.")

    metric("PP share and PP role flags (▲ Bigger PP role / ▼ Smaller PP role)", "Team Profile, NHL Trends Snapshot",
           f"Share of his team's power-play time he's on the ice for, which shows whether he's on the top unit. "
           f"The Team Profile page flags a change of {_pct(PP_FLAG_CHANGE)} of team PP time or more between the season "
           "and the window. The Power-play role view ranks the biggest changes.",
           r"\text{PP share change} = \text{PP share}_{\text{window}} - \text{PP share}_{\text{season}}")

    metric("Line (L1–L4, D1–D3) and 5-on-5 linemates", "Team Profile → Linemates",
           f"Rebuilt from the NHL's shift charts for each team's last {LINEMATE_GAMES} games. For every second of a "
           "game, CROSSBAR checks who was on the ice; **5-on-5** means both teams had five skaters and a goalie. "
           "A forward's linemates are the two forwards he shared the most 5-on-5 time with; a defenseman's partner "
           "is the defenseman he shared the most with. Lines are numbered greedily: L1 is the forward with the "
           "most 5-on-5 time plus his two most frequent linemates, L2 repeats that with the forwards left, and so "
           f"on ({FORWARD_LINES} lines, {DEFENSE_PAIRS} pairs). ★ marks a linemate on your roster.",
           r"\text{Linemate \%} = \frac{\text{5-on-5 seconds together}}{\text{his 5-on-5 seconds}}",
           note="This shows lines as they've been used, not tonight's projected lines from morning skates, so a "
                "promotion shows up after a game or two. When the shift-chart API is missing a game, the NHL's "
                "printable time-on-ice reports are used instead.")

    metric("PP unit (PP1 / PP2) and PP linemates", "Team Profile → Linemates",
           f"The same method using power-play seconds (his team had more skaters than the opponent, both goalies "
           f"in net). PP1 is the player with the most power-play time plus the {PP_UNIT_SIZE - 1} teammates he "
           f"shared the most power-play time with; PP2 repeats that with the rest. Players on the ice for less than "
           f"{_pct(MIN_PP_SHARE)} of their team's power-play time aren't placed on a unit. PP share here is over "
           f"the same {LINEMATE_GAMES} games.",
           r"\text{PP share} = \frac{\text{his power-play seconds}}{\text{team power-play seconds}}")

    metric("SV% and GAA", "NHL Trends Snapshot → Goalies",
           "Recalculated from totals for each window.",
           r"\text{SV\%} = \frac{\text{saves}}{\text{shots against}} \qquad "
           r"\text{GAA} = \frac{\text{goals against} \times 60}{\text{minutes played}}")


def _start_sit() -> None:
    slots = ", ".join(f"{n} {pos}" for pos, n in STARTING_SLOTS.items())
    metric("Start / sit optimizer", "Lineup",
           f"For each night, every **Active** player whose team plays gets his Proj pts for that opponent. The "
           f"optimizer then fills your starting slots ({slots}) to get the **highest possible total**, using every "
           "position you've ticked for each player, so a C/LW/RW can move to whichever slot helps most. Players "
           "with zero or negative expected points are never started, since an empty slot scores 0 either way. "
           "It's an exact method, not a rule of thumb: it was checked against trying every possible lineup.")

    metric("Slot labels in the plan (C/LW/RW/D/G · BN · OUT)", "Lineup → Start / sit, Weekly lineup plan",
           "**Position** = start him in that slot. **BN** = he has a game but the slots are better used by others. "
           "**OUT** = his status is DTD (IR and NA players aren't in the plan at all), so he's never started. Blank = his team doesn't play.")

    metric("Starts / games", "Team Profile, Lineup",
           "Games = nights his team plays (planned nights only). Starts = nights the plan puts him in a slot. The "
           "tile adds these up across your roster: a big gap means players are stuck on the bench on busy nights.")

    metric("Opponent row", "Week at a glance (Team Profile, Lineup)",
           "Needs Yahoo. Your opponent's official points so far, plus CROSSBAR's projection for their roster on "
           "the nights left, assuming they start their best lineup each night (the same plan CROSSBAR makes for "
           "you). The small numbers under your boxes compare you with them: green = better, red = worse (for "
           "bench points, fewer is better).")

    metric("Points left on bench", "Team Profile, Lineup (Week at a glance)",
           "Projected points from players who have a game but sit (BN) because better options fill their slots. "
           "High values point to a crowded position. Against your opponent, fewer is better (green).",
           r"\text{Points left on bench} = \sum_{\text{BN games}} \text{Proj pts}_{\text{game}}")

    metric("Healthy goalies and roster checks", "Team Profile, Lineup",
           f"Healthy goalies = goalies with status Active (league limit {MAX_HEALTHY_GOALIES}). The roster checks "
           f"also enforce {sum(STARTING_SLOTS.values())} starters + {BENCH_SPOTS} bench, {IR_SPOTS} IR+ and "
           f"{NA_SPOTS} NA spots, and warn when a position has fewer eligible Active players than slots.")

    metric("Roster status (Active · DTD · IR · NA)", "Team Profile → Edit roster",
           "Synced from Yahoo: a player in an IR+ slot is **IR**, in the NA slot **NA**, and one Yahoo lists as "
           "out (O, IR, suspended) while on your bench is **DTD**; Yahoo's day-to-day players stay Active, since "
           "they usually play. To overrule Yahoo (e.g. a goalie you know is out), change his Status or positions in "
           "Team Profile → Roster & positions: the change is kept as an **override**, re-applied after every sync, "
           "until you tick Use Yahoo or Yahoo agrees. Without Yahoo, set it by hand in the Status column. **Only Active players are started or counted "
           "in projections, and only they count toward the roster limit.** **DTD** (day-to-day) sits and isn't "
           f"counted until you set him back to Active. **IR** puts him in one of the {IR_SPOTS} IR+ slots and **NA** in the {NA_SPOTS} NA slot; none of "
           f"these count toward the {sum(STARTING_SLOTS.values()) + BENCH_SPOTS}-player active roster or the lineup plan.")

    metric("Planned nights", "Team Profile, Lineup",
           "For the current week, only tonight and later nights are planned (earlier lineups are locked). For "
           "next week, all seven nights.")


def _add_drop() -> None:
    from src.puck.add_drop import (D_RANGE, GOALIE_RANGE, INJURED_MISSED_GAMES, MAX_ADDS_SHOWN, MAX_WEEKLY_ADDS,
                                   MIN_PER_FORWARD_POS, MIN_SEASON_GP, SPREAD_WEIGHT, TOP_DROPS)

    metric("The three modes", "Add / Drop",
           f"**By position**: pick C, LW, RW, D or G to see your top {TOP_DROPS} drops to make room, then pick one "
           f"of them to see up to {MAX_ADDS_SHOWN} free agents there with the gain if you swap him for that drop. **Add a "
           f"player**: pick any free agent (or a player on waivers) to see your top {TOP_DROPS} drops for him. "
           f"**Make room**: pick a player coming back from IR+ / NA (or nobody) to see your top {TOP_DROPS} drops; "
           "the returning player counts as Active in the lineup plan.")

    metric("Gain (pts) and Pts lost", "Add / Drop",
           "How many projected lineup points a move adds over the chosen horizon. CROSSBAR re-runs the start/sit "
           "optimizer for every night either player has a game, with the free agent in and the drop out, and "
           "compares the totals with your current roster. So a pickup only counts for the **starts he'd actually "
           "get**. Gains are **red** when negative (the move costs points) and shaded **green**, deeper for bigger "
           "gains. In Make room, Pts lost is what your lineup loses without the player; the smallest loss is the "
           "deepest green. Horizons: the rest of this fantasy week, next week, both, or **rest of season** (tonight "
           "through the end of the fantasy season, playoffs included, plus the championship final's second week that "
           "the commissioner scores offline; every remaining NHL game valued with "
           "today's projections and the real opponents). Rest-of-season gains are naturally much bigger: compare "
           "moves within one horizon, not across horizons.",
           "\\text{Gain} = \\sum_{\\text{nights}} \\text{best lineup}_{\\text{after move}} - "
           "\\sum_{\\text{nights}} \\text{best lineup}_{\\text{now}}")

    metric("Top drops for a position (Avg gain)", "Add / Drop → By position",
           "For each player you could drop, the average gain across the 10 best free agents at the chosen "
           "position. The players whose departure costs least across those pickups are your top drops.")

    metric("Roster balance and ranking", "Add / Drop",
           f"After each move CROSSBAR counts healthy players eligible at each position (a C/LW counts for both) "
           f"and checks the targets: at least {D_RANGE[0]} D (at most {D_RANGE[1]}), at least {MIN_PER_FORWARD_POS} "
           f"at each of C, LW and RW, and {GOALIE_RANGE[0]} healthy goalies. A move is **unbalanced** only if it "
           f"makes a target worse: with 6 D, dropping a defenseman is unbalanced; with 7 it isn't. Forward "
           f"**evenness** (most-covered minus least-covered of C / LW / RW) also counts: each step more uneven costs "
           f"{SPREAD_WEIGHT:g} point in the ranking and each step more even earns {SPREAD_WEIGHT:g} (the gains shown "
           "aren't changed). Drops are ranked: balanced moves first; then unflagged players whose drop gains "
           "points, Prefer to hold players whose drop gains points, and the rest (unflagged first). Never drop "
           "players aren't listed.")

    metric("Line, linemates, 5v5 min/G, PP", "Add / Drop, Team Profile → Linemates",
           "From the NHL's shift charts for each team's recent games: the even-strength line or defense pair he's "
           "played on most, his most frequent 5-on-5 linemates, 5-on-5 minutes per game, and his power-play unit "
           "with his share of the team's power-play time. Projections are based on points, so a player who just "
           "moved up the lineup can look worse on paper than his role suggests.")

    metric("Starts and Night by night", "Add / Drop",
           "**Starts** = nights a player is in your best lineup (most projected points, using Yahoo's position "
           "slots), out of his games in the horizon. *Starts now* is the drop's count with your current roster; "
           "*Add starts* / *Starts* is the pickup's count after the swap. In Add a player, **Night by night** "
           "breaks one swap down for this week or next: each player's start or sit with the opponent and "
           "projected points, who else loses or gains a start, slots left empty, and the change in lineup points. "
           "It's hidden for Rest of season (too many nights to list).")
    metric("Long-term and Type (long-term vs. stream)", "Add / Drop",
           "Long-term = expected points per team game against an average opponent: Proj FP/G for skaters, start "
           "share × Proj FP/G for goalies. **⬆ Long-term** move: the add is at least as good per game as the drop, "
           "a keeper. **↻ Stream**: he helps for the games in this horizon (more games, lighter nights), but the "
           "drop is better per game, so you'd likely want him back later.")

    metric("Who's considered", "Add / Drop",
           f"Free agents on a current NHL roster that no team in your league owns, with their **Yahoo positions** "
           f"(Yahoo's top 100 available players at each position, refreshed every few hours; anyone else is "
           f"looked up by name). The By position lists leave out "
           f"anyone Yahoo lists as out or on IR, skaters who sat out every team game in the last 7 days (at least "
           f"{INJURED_MISSED_GAMES}), and skaters with fewer than {MIN_SEASON_GP} games (adjustable); Add a player "
           f"lets you pick anyone. Drops come only from your active roster (dropping an IR+ or NA player frees no "
           f"spot), and moves that would leave more than {MAX_HEALTHY_GOALIES} healthy goalies aren't allowed. "
           f"Players on waivers are flagged with the date they clear. The league allows **{MAX_WEEKLY_ADDS} adds "
           "per fantasy week**; adds left are counted from this week's Yahoo transactions.")


def render() -> None:
    page_header("Reference", "Metric Definitions",
                "How every number CROSSBAR calculates is derived. Raw stats, schedules and scores come from the "
                "NHL's public APIs; everything below is calculated from them.")
    tabs = st.tabs(["Fantasy points", "Projections", "Matchups", "Schedule & roles", "Start / sit", "Add / drop"])
    for tab, section in zip(tabs, (_fantasy_points, _projections, _matchups, _schedule_roles, _start_sit,
                                   _add_drop)):
        with tab:
            section()

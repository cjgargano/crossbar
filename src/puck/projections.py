"""Weekly fantasy-point projections: FP per game x games, adjusted for opponents.

In a head-to-head points league the weekly total is what wins, so a slightly weaker
player with four games often beats a stronger one with two. When the outlook carries
opponent-strength sums (see :func:`src.puck.schedule.team_week_outlook`), each game is
adjusted for the opponent (see :mod:`src.puck.matchups`); otherwise every game counts
the same. These are meant for ranking options, not as point-exact forecasts.
"""

from __future__ import annotations

import pandas as pd

from src.puck.matchups import SKATER_MATCHUP_WEIGHT, goalie_points_per_extra_goal
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring


def skater_week_projection(form: pd.DataFrame, outlook: pd.DataFrame) -> pd.DataFrame:
    """Project each skater's fantasy points for the week covered by ``outlook``.

    Args:
        form: Output of :func:`src.puck.player_form.build_skater_form`.
        outlook: Output of :func:`src.puck.schedule.team_week_outlook`.

    Returns:
        ``form`` plus games, off_night_games, proj_week_fp (all games) and
        proj_off_night_fp (only games on light nights, when lineup slots are free).
    """
    sched = outlook.set_index("team")
    out = form.copy()
    out["games"] = out["team"].map(sched["games"]).fillna(0).astype(int)
    out["off_night_games"] = out["team"].map(sched["off_night_games"]).fillna(0).astype(int)

    # Matchup-adjusted game counts: each game counts 1 + weight * offense_share * (ga_index - 1).
    games = out["games"].astype(float)
    off_games = out["off_night_games"].astype(float)
    if "opp_ga_sum" in sched and "offense_share" in out:
        k = SKATER_MATCHUP_WEIGHT * out["offense_share"]
        games = games + k * out["team"].map(sched["opp_ga_sum"]).fillna(0.0)
        off_games = off_games + k * out["team"].map(sched["opp_ga_sum_off"]).fillna(0.0)

    out["proj_week_fp"] = out["proj_fp_pg"] * games
    out["proj_off_night_fp"] = out["proj_fp_pg"] * off_games
    return out


def goalie_week_projection(goalies: pd.DataFrame, outlook: pd.DataFrame,
                           share_window: str = "L14",
                           scoring: LeagueScoring = LEAGUE_SCORING) -> pd.DataFrame:
    """Project each goalie's fantasy points for the week.

    Expected starts = recent share of team starts (``share_window``, falling back to
    the season share) x team games. Projected points = expected starts x FP per game,
    adjusted for how dangerous each opponent's offense is.

    Returns:
        ``goalies`` plus games, start_share, exp_starts and proj_week_fp.
    """
    sched = outlook.set_index("team")
    out = goalies.copy()
    out["games"] = out["team"].map(sched["games"]).fillna(0).astype(int)
    share = out[f"{share_window}_start_share"].fillna(out["season_start_share"])
    out["start_share"] = share.clip(upper=1.0)
    out["exp_starts"] = out["start_share"] * out["games"]

    points = out["games"] * out["proj_fp_pg"]
    if "opp_gf_sum" in sched and "ga_pg" in out:
        extra_goals = out["ga_pg"].fillna(0.0) * out["team"].map(sched["opp_gf_sum"]).fillna(0.0)
        points = points + extra_goals * goalie_points_per_extra_goal(scoring)
    out["proj_week_fp"] = out["start_share"] * points
    return out

"""Weekly fantasy-point projections: FP per game x games this week.

In a head-to-head points league the weekly total is what wins, so a slightly weaker
player with four games often beats a stronger one with two. These projections are
deliberately simple (no matchup adjustment yet) and are meant for ranking options,
not as point-exact forecasts.
"""

from __future__ import annotations

import pandas as pd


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
    out["proj_week_fp"] = out["proj_fp_pg"] * out["games"]
    out["proj_off_night_fp"] = out["proj_fp_pg"] * out["off_night_games"]
    return out


def goalie_week_projection(goalies: pd.DataFrame, outlook: pd.DataFrame,
                           share_window: str = "L14") -> pd.DataFrame:
    """Project each goalie's fantasy points for the week.

    Expected starts = recent share of team starts (``share_window``, falling back to
    the season share) x team games. Projected points = expected starts x FP per game.

    Returns:
        ``goalies`` plus games, start_share, exp_starts and proj_week_fp.
    """
    sched = outlook.set_index("team")
    out = goalies.copy()
    out["games"] = out["team"].map(sched["games"]).fillna(0).astype(int)
    share = out[f"{share_window}_start_share"].fillna(out["season_start_share"])
    out["start_share"] = share.clip(upper=1.0)
    out["exp_starts"] = out["start_share"] * out["games"]
    out["proj_week_fp"] = out["exp_starts"] * out["proj_fp_pg"]
    return out

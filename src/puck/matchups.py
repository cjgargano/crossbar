"""Opponent strength and per-game matchup adjustments.

Team strength comes from final scores: goals for and against per game, blending the
season (70%), the last 30 days (20%) and the last 14 days (10%), the same weights as the
player projections. Indexes are relative to the league average:

* ``ga_index`` (goals allowed) > 1 = leaky defense: a good matchup for skaters.
* ``gf_index`` (goals scored)  > 1 = dangerous offense: a bad matchup for goalies.

Adjustments (applied per game in projections and the start/sit plan):

* Skaters: only the scoring part of a skater's fantasy points (G, A, +/-, PPP, SHP,
  GWG) moves with the opponent's ``skater_effect``: the expected change in goals scored
  against them, ``SKATER_EFFECT_MAX * gp / (gp + SKATER_EFFECT_GP) * (ga_index - 1)``.
  An opponent's goals allowed only becomes a reliable guide as its season fills in, so
  the effect grows with the games it has played. Hits and blocks don't move.
* Goalies: expected goals against change by the opponent's ``goalie_effect``,
  ``GOALIE_EFFECT_WEIGHT * clip(gf_index - 1, +/-GOALIE_INDEX_CAP)``: offense matters,
  up to a point. Each extra goal costs the league's GA points directly plus
  ``WIN_PROB_PER_GOAL`` of a win.

The weights and shapes come from a backtest over five seasons (2022-23 to Dec 2026,
10,320 team-games), fit on four seasons and scored on the fifth: predicting goals in
each game from indexes built only on earlier games. 70/20/10 beat the old 2/3 season +
1/3 last-14-days index; the goalie adjustment applied at full strength predicted worse
than no adjustment, and actual extra goals ran at about 0.4-0.5 of the raw index.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring

# Index blend: share of each window (days back; None = season). Matches player_form.BLEND_WEIGHTS.
INDEX_WEIGHTS = {"season": 0.7, "L30": 0.2, "L14": 0.1}
INDEX_WINDOWS = {"L30": 30, "L14": 14}

# Skater effect = SKATER_EFFECT_MAX * gp / (gp + SKATER_EFFECT_GP) * (ga_index - 1)
SKATER_EFFECT_MAX = 1.26
SKATER_EFFECT_GP = 50
# Goalie effect = GOALIE_EFFECT_WEIGHT * clip(gf_index - 1, -cap, +cap)
GOALIE_EFFECT_WEIGHT = 0.48
GOALIE_INDEX_CAP = 0.20
WIN_PROB_PER_GOAL = 0.15     # approx. drop in win probability per extra goal allowed

# Rating bands for display: an index this far from 1.00 counts as easy/tough.
RATING_BAND = 0.08


# ---------------------------------------------------------------------- team strength

def _goal_rates(sched: pd.DataFrame) -> pd.DataFrame:
    """Goals for/against per game by team from completed games."""
    done = sched[sched["state"].isin(["OFF", "FINAL"])].dropna(subset=["away_score", "home_score"])
    rows = pd.concat([
        pd.DataFrame({"team": done["away"], "gf": done["away_score"], "ga": done["home_score"]}),
        pd.DataFrame({"team": done["home"], "gf": done["home_score"], "ga": done["away_score"]}),
    ])
    g = rows.astype({"gf": float, "ga": float}).groupby("team")
    return pd.DataFrame({"gp": g.size(), "gf_pg": g["gf"].mean(), "ga_pg": g["ga"].mean()})


def team_context(client: NHLClient, as_of: date, store: GameStore | None = None) -> pd.DataFrame:
    """Per-team scoring rates and league-relative indexes (season blended with recent form).

    Returns:
        Indexed by team abbreviation, with gp, gf_pg, ga_pg (season), gf_pg_L30,
        ga_pg_L30, gf_pg_L14, ga_pg_L14, sf_pg, sa_pg, pp_pct, pk_pct (season), the
        blended indexes gf_index, ga_index, the season shots-allowed sa_index, and the
        matchup effects skater_effect and goalie_effect (see the module docstring).
    """
    season_start, _ = client.season_dates(as_of)
    end = as_of - timedelta(days=1)
    sched = client.schedule(season_start, end)
    season = _goal_rates(sched)
    if season.empty:
        return pd.DataFrame()
    df = season
    for label, days in INDEX_WINDOWS.items():
        recent = _goal_rates(sched[sched["date"] >= end - timedelta(days=days - 1)])
        df = df.join(recent[["gf_pg", "ga_pg"]].add_suffix(f"_{label}"), how="left")
    for col in ("gf_pg", "ga_pg"):
        index = INDEX_WEIGHTS["season"] * df[col] / df[col].mean()
        for label in INDEX_WINDOWS:
            rate = df[f"{col}_{label}"].fillna(df[col])
            index = index + INDEX_WEIGHTS[label] * rate / rate.mean()
        df[col.replace("_pg", "_index")] = index
    df["skater_effect"] = skater_effect(df["ga_index"], df["gp"])
    df["goalie_effect"] = goalie_effect(df["gf_index"])

    # Shots and special teams for the season, from the local game store.
    tg = (store or GameStore()).teams(season_start, end)
    if not tg.empty:
        opp = tg[["game_id", "team", "PPG", "pp_opps"]].rename(
            columns={"team": "opp", "PPG": "PPGA", "pp_opps": "pk_opps"})
        tg = tg.merge(opp, on=["game_id", "opp"], how="left")
        g = tg.groupby("team")
        extra = pd.DataFrame({
            "sf_pg": g["SF"].mean(),
            "sa_pg": g["SA"].mean(),
            "pp_pct": g["PPG"].sum() / g["pp_opps"].sum().where(lambda x: x > 0),
            "pk_pct": 1 - g["PPGA"].sum() / g["pk_opps"].sum().where(lambda x: x > 0),
        })
        df = df.join(extra, how="left")
        df["sa_index"] = df["sa_pg"] / df["sa_pg"].mean()
    return df.round(3)


# ---------------------------------------------------------------------- adjustments

def skater_effect(ga_index, gp):
    """Expected relative change in goals scored against an opponent (0 = average).

    Works on numbers or pandas Series. Grows with the opponent's games played ``gp``.
    """
    return SKATER_EFFECT_MAX * gp / (gp + SKATER_EFFECT_GP) * (ga_index - 1.0)


def goalie_effect(gf_index):
    """Expected relative change in goals allowed against an opponent's offense (0 = average)."""
    excess = gf_index - 1.0
    if isinstance(excess, pd.Series):
        excess = excess.clip(-GOALIE_INDEX_CAP, GOALIE_INDEX_CAP)
    else:
        excess = max(-GOALIE_INDEX_CAP, min(GOALIE_INDEX_CAP, excess))
    return GOALIE_EFFECT_WEIGHT * excess


def skater_matchup_factor(offense_share: float, opp_skater_effect: float) -> float:
    """Multiplier on a skater's projected points for one game against this opponent."""
    if pd.isna(offense_share) or pd.isna(opp_skater_effect):
        return 1.0
    return 1.0 + offense_share * opp_skater_effect


def goalie_points_per_extra_goal(scoring: LeagueScoring = LEAGUE_SCORING) -> float:
    """Fantasy points a goalie loses per extra goal the opponent scores (negative number)."""
    return scoring.goalie.get("GA", 0.0) - scoring.goalie.get("W", 0.0) * WIN_PROB_PER_GOAL


def goalie_matchup_delta(ga_pg: float, opp_goalie_effect: float,
                         scoring: LeagueScoring = LEAGUE_SCORING) -> float:
    """Change in a goalie's expected points (if he starts) against this opponent."""
    if pd.isna(ga_pg) or pd.isna(opp_goalie_effect):
        return 0.0
    extra_goals = ga_pg * opp_goalie_effect
    return extra_goals * goalie_points_per_extra_goal(scoring)


def matchup_rating(index: float, *, goalie: bool) -> str:
    """'easy' / 'avg' / 'tough' for display. Skaters read ga_index; goalies read gf_index."""
    if pd.isna(index):
        return "avg"
    good = index >= 1 + RATING_BAND if not goalie else index <= 1 - RATING_BAND
    bad = index <= 1 - RATING_BAND if not goalie else index >= 1 + RATING_BAND
    return "easy" if good else "tough" if bad else "avg"

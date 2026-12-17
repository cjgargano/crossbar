"""Opponent strength and per-game matchup adjustments.

Team strength comes from final scores: goals for and against per game, blending the
season (two-thirds) with the last 14 days (one-third) so hot and cold streaks count
without short runs dominating. Indexes are relative to the league average:

* ``ga_index`` (goals allowed) > 1 = leaky defense: a good matchup for skaters.
* ``gf_index`` (goals scored)  > 1 = dangerous offense: a bad matchup for goalies.

Adjustments (applied per game in projections and the start/sit plan):

* Skaters: only the scoring part of a skater's fantasy points (G, A, +/-, PPP, SHP,
  GWG) moves with the opponent's ``ga_index``; hits and blocks don't. The effect is
  damped by ``SKATER_MATCHUP_WEIGHT`` because team defense only partly predicts one
  player's night.
* Goalies: expected goals against scale with the opponent's ``gf_index``. Each extra
  goal costs the league's GA points directly plus ``WIN_PROB_PER_GOAL`` of a win.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring

RECENT_DAYS = 14
RECENT_WEIGHT = 1 / 3        # share of the index that comes from the last RECENT_DAYS
SKATER_MATCHUP_WEIGHT = 0.5  # damping on the skater adjustment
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
        Indexed by team abbreviation, with gp, gf_pg, ga_pg (season), gf_pg_recent,
        ga_pg_recent (last 14 days), sf_pg, sa_pg, pp_pct, pk_pct (season), and the
        blended indexes gf_index, ga_index plus the season shots-allowed sa_index.
    """
    season_start, _ = client.season_dates(as_of)
    end = as_of - timedelta(days=1)
    sched = client.schedule(season_start, end)
    season = _goal_rates(sched)
    if season.empty:
        return pd.DataFrame()
    recent = _goal_rates(sched[sched["date"] >= end - timedelta(days=RECENT_DAYS - 1)])

    df = season.join(recent[["gf_pg", "ga_pg"]].add_suffix("_recent"), how="left")
    for col in ("gf_pg", "ga_pg"):
        rec = df[f"{col}_recent"].fillna(df[col])
        season_idx = df[col] / df[col].mean()
        recent_idx = rec / rec.mean()
        df[col.replace("_pg", "_index")] = (1 - RECENT_WEIGHT) * season_idx + RECENT_WEIGHT * recent_idx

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

def skater_matchup_factor(offense_share: float, opp_ga_index: float) -> float:
    """Multiplier on a skater's projected points for one game against this opponent."""
    if pd.isna(offense_share) or pd.isna(opp_ga_index):
        return 1.0
    return 1.0 + SKATER_MATCHUP_WEIGHT * offense_share * (opp_ga_index - 1.0)


def goalie_points_per_extra_goal(scoring: LeagueScoring = LEAGUE_SCORING) -> float:
    """Fantasy points a goalie loses per extra goal the opponent scores (negative number)."""
    return scoring.goalie.get("GA", 0.0) - scoring.goalie.get("W", 0.0) * WIN_PROB_PER_GOAL


def goalie_matchup_delta(ga_pg: float, opp_gf_index: float,
                         scoring: LeagueScoring = LEAGUE_SCORING) -> float:
    """Change in a goalie's expected points (if he starts) against this opponent."""
    if pd.isna(ga_pg) or pd.isna(opp_gf_index):
        return 0.0
    extra_goals = ga_pg * (opp_gf_index - 1.0)
    return extra_goals * goalie_points_per_extra_goal(scoring)


def matchup_rating(index: float, *, goalie: bool) -> str:
    """'easy' / 'avg' / 'tough' for display. Skaters read ga_index; goalies read gf_index."""
    if pd.isna(index):
        return "avg"
    good = index >= 1 + RATING_BAND if not goalie else index <= 1 - RATING_BAND
    bad = index <= 1 - RATING_BAND if not goalie else index >= 1 + RATING_BAND
    return "easy" if good else "tough" if bad else "avg"

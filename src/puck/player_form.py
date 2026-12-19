"""Rolling player form: last 7/14/30 days vs. season, for skaters and goalies.

For every player this builds per-game stats and fantasy points per game (FP/G)
under the league's scoring in several windows, plus ice time and power-play share
(a proxy for PP1 deployment) for skaters and share of team starts for goalies.

``trend_L14 = L14_fp_pg - season_fp_pg`` reads as "how many more (or fewer) fantasy
points per game than his season norm he has scored lately". ``proj_fp_pg`` blends
the windows into one number for projections, leaning on the season average because
short windows are noisy.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient
from src.puck.schedule import team_games
from src.puck.scoring import LEAGUE_SCORING, LeagueScoring

SKATER_STATS = ("G", "A", "P", "PM", "PIM", "PPP", "SHP", "SOG", "GWG", "HIT", "BLK", "FW")
OFFENSE_STATS = ("G", "A", "P", "PM", "PPP", "SHP", "GWG")  # stats that track team scoring
GOALIE_STATS = ("W", "GA", "SV", "SO")

# Minimum games for a rolling window's FP/G to count (small samples are noise).
# Season FP/G always shows (from 1 game): a season always has at least as many games
# as any window inside it, so a player never shows recent form without a season figure.
MIN_GP = {"season": 1, "L7": 2, "L14": 3, "L30": 5}

# Weights for blending windows into proj_fp_pg. Missing windows (too few games) are
# dropped and the remaining weights renormalised. Chosen by backtest (Nov 1 - Dec 11,
# 2026): predicting each player's next-week FP/G, more season weight beat more recent
# weight for skaters and goalies alike; 70/20/10 keeps nearly all of season-only's
# accuracy while still reacting to real role changes. An L7 term made it worse.
BLEND_WEIGHTS = {"season": 0.7, "L30": 0.2, "L14": 0.1}


# ---------------------------------------------------------------------- helpers

def _window_starts(client: NHLClient, as_of: date, windows: tuple[int, ...]) -> tuple[dict[str, date], date]:
    """Start date for each window label, and the shared end date (yesterday)."""
    end = as_of - timedelta(days=1)  # completed games only
    season_start, _ = client.season_dates(as_of)
    starts = {"season": season_start}
    for n in windows:
        starts[f"L{n}"] = max(season_start, end - timedelta(days=n - 1))
    return starts, end


def _completed_team_games(client: NHLClient, start: date, end: date) -> pd.DataFrame:
    """One row per team per completed regular-season game between ``start`` and ``end``."""
    sched = client.schedule(start, end)
    return team_games(sched[sched["state"].isin(["OFF", "FINAL"])])


def _blend(out: pd.DataFrame, weights: dict[str, float] = BLEND_WEIGHTS) -> pd.Series:
    """Weighted average of the available ``<label>_fp_pg`` columns, row by row."""
    num = pd.Series(0.0, index=out.index)
    den = pd.Series(0.0, index=out.index)
    for label, w in weights.items():
        col = f"{label}_fp_pg"
        if col not in out:
            continue
        has = out[col].notna()
        num = num + out[col].fillna(0.0) * w
        den = den + has * w
    return num / den.replace(0, np.nan)


def _empty_window(columns: list[str]) -> pd.DataFrame:
    """A window with no games: the usual columns, no rows (e.g. the first days of a season)."""
    return pd.DataFrame(columns=columns, index=pd.Index([], name="player_id", dtype="int64"))


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den, blank where den is zero or missing."""
    return num / den.where(den > 0)


# ---------------------------------------------------------------------- skaters

def skater_window(store: GameStore, start: date, end: date) -> pd.DataFrame:
    """Skater totals for a date range from the local game store, indexed by player_id.

    Includes name, pos, GP, every stat total, per-game rates (``<stat>_pg``), TOI and
    PP TOI in minutes per game, and PP share (his power-play time as a fraction of his
    team's power-play time in the games he played).
    """
    games = store.skaters(start, end)
    if games.empty:
        return _empty_window(["name", "pos", "GP", *SKATER_STATS, *[f"{c}_pg" for c in SKATER_STATS],
                              "toi", "pp_toi", "pp_share"])
    games = games.sort_values("date")
    g = games.groupby("player_id")
    df = g[list(SKATER_STATS)].sum()
    df.insert(0, "GP", g.size())
    df.insert(0, "pos", g["pos"].last())
    df.insert(0, "name", g["name"].last())
    df.index.name = "player_id"

    gp = df["GP"].replace(0, np.nan)
    for c in SKATER_STATS:
        df[f"{c}_pg"] = df[c] / gp
    df["toi"] = g["toi_sec"].sum() / 60.0 / gp
    # Power-play time only exists for games with shift data; rate it over those games.
    with_shifts = games.dropna(subset=["pp_sec"]).groupby("player_id")
    pp_games = with_shifts.size().reindex(df.index)
    df["pp_toi"] = with_shifts["pp_sec"].sum().reindex(df.index) / 60.0 / pp_games.replace(0, np.nan)
    df["pp_share"] = _safe_ratio(with_shifts["pp_sec"].sum().reindex(df.index),
                                 with_shifts["team_pp_sec"].sum().reindex(df.index))
    return df


def build_skater_form(
    client: NHLClient,
    as_of: date | None = None,
    *,
    store: GameStore | None = None,
    windows: tuple[int, ...] = (7, 14, 30),
    scoring: LeagueScoring = LEAGUE_SCORING,
) -> pd.DataFrame:
    """Season and rolling-window form for every skater who has played this season.

    Args:
        client: NHL API client.
        as_of: Report date; windows end the day before (completed games). Defaults to today.
        windows: Rolling window lengths in days.
        scoring: League scoring used for fantasy points.

    Returns:
        Indexed by player_id with name, team (current), pos, and for each window label
        (``season``, ``L7``, ...): ``<label>_GP``, ``<label>_toi``, ``<label>_pp_toi``,
        ``<label>_pp_share``, ``<label>_<stat>_pg`` and ``<label>_fp_pg`` (blank when
        the window has too few games). Also ``trend_L<n>`` (window FP/G minus season
        FP/G), ``L<n>_missed`` (team games missed in the window: an injury or scratch
        flag), ``L<n>_pp_share_change`` (window minus season PP share; ``pp_share_change``
        is the L14 version) and ``proj_fp_pg``.
    """
    as_of = as_of or date.today()
    starts, end = _window_starts(client, as_of, windows)

    store = store or GameStore()
    season = skater_window(store, starts["season"], end)
    if season.empty:
        return pd.DataFrame()

    roster = client.rosters().set_index("player_id")
    out = season[["name", "pos"]].copy()
    out["team"] = roster["team"].reindex(out.index)

    rate_cols = ["GP", "toi", "pp_toi", "pp_share", *[f"{c}_pg" for c in SKATER_STATS]]
    for label, start in starts.items():
        w = season if label == "season" else skater_window(store, start, end)
        w = w.reindex(out.index)
        for col in rate_cols:
            out[f"{label}_{col}"] = w[col]
        out[f"{label}_GP"] = out[f"{label}_GP"].fillna(0).astype(int)
        fp = scoring.skater_fp(w, suffix="_pg")
        out[f"{label}_fp_pg"] = fp.where(out[f"{label}_GP"] >= MIN_GP.get(label, 1))

    for n in windows:
        out[f"trend_L{n}"] = out[f"L{n}_fp_pg"] - out["season_fp_pg"]

    # Games the player's current team played in each window that he missed:
    # a quick injury / scratch flag (the public API has no injury feed).
    tg = _completed_team_games(client, starts["season"], end)
    for n in windows:
        label = f"L{n}"
        team_gp = tg[tg["date"] >= starts[label]].groupby("team").size()
        missed = (out["team"].map(team_gp) - out[f"{label}_GP"]).clip(lower=0)
        out[f"{label}_missed"] = missed.astype("Int64")  # blank for players not on an NHL roster
        out[f"{label}_pp_share_change"] = out[f"{label}_pp_share"] - out["season_pp_share"]

    if "L14_pp_share" in out:
        out["pp_share_change"] = out["L14_pp_share_change"]
    out["proj_fp_pg"] = _blend(out)

    # Share of his fantasy points that come from scoring (vs. hits/blocks etc.): the part
    # that moves with how many goals the opponent allows. Used for matchup adjustments.
    offense_w = {k: v for k, v in scoring.skater.items() if k in OFFENSE_STATS}
    offense_fp = sum(out[f"season_{k}_pg"] * v for k, v in offense_w.items())
    total = out["season_fp_pg"].where(out["season_fp_pg"] > 0)
    out["offense_share"] = (offense_fp / total).clip(0, 1).fillna(0.0)

    out.attrs.update({"as_of": as_of, "end": end, "starts": starts, "scoring": scoring})
    return out


# ---------------------------------------------------------------------- goalies

def goalie_window(store: GameStore, start: date, end: date) -> pd.DataFrame:
    """Goalie totals and rates for a date range from the local game store, indexed by player_id."""
    games = store.goalies(start, end)
    if games.empty:
        return _empty_window(["name", "GP", "GS", "W", "SO", "SV", "SA", "GA",
                              *[f"{c}_pg" for c in GOALIE_STATS], "SV_pct", "GAA"])
    games = games.sort_values("date")
    g = games.groupby("player_id")
    df = g[["GS", "W", "SO", "SV", "SA", "GA", "toi_sec"]].sum()
    df.insert(0, "GP", g.size())
    df.insert(0, "name", g["name"].last())
    df.index.name = "player_id"
    gp = df["GP"].replace(0, np.nan)
    for c in GOALIE_STATS:
        df[f"{c}_pg"] = df[c] / gp
    df["SV_pct"] = df["SV"] / df["SA"].replace(0, np.nan)
    df["GAA"] = df["GA"] * 3600 / df["toi_sec"].replace(0, np.nan)
    return df.drop(columns=["toi_sec"])


def build_goalie_form(
    client: NHLClient,
    as_of: date | None = None,
    *,
    store: GameStore | None = None,
    windows: tuple[int, ...] = (7, 14, 30),
    scoring: LeagueScoring = LEAGUE_SCORING,
) -> pd.DataFrame:
    """Season and rolling-window form for every goalie, including share of team starts.

    ``<label>_fp_pg`` is fantasy points per game played (relief appearances included).
    ``<label>_start_share`` is starts divided by the team's completed games in that
    window: the best simple signal of who is the current No. 1.
    """
    as_of = as_of or date.today()
    starts, end = _window_starts(client, as_of, windows)

    store = store or GameStore()
    season = goalie_window(store, starts["season"], end)
    if season.empty:
        return pd.DataFrame()

    roster = client.rosters().set_index("player_id")
    out = season[["name"]].copy()
    out["team"] = roster["team"].reindex(out.index)

    tg = _completed_team_games(client, starts["season"], end)

    for label, start in starts.items():
        w = season if label == "season" else goalie_window(store, start, end)
        w = w.reindex(out.index)
        team_gp = tg[tg["date"] >= start].groupby("team").size()
        for col in ("GP", "GS", "W", "GA", "SV", "SO", "SV_pct", "GAA"):
            out[f"{label}_{col}"] = w[col]
        out[f"{label}_GP"] = out[f"{label}_GP"].fillna(0).astype(int)
        out[f"{label}_GS"] = out[f"{label}_GS"].fillna(0).astype(int)
        out[f"{label}_start_share"] = out[f"{label}_GS"] / out["team"].map(team_gp)
        fp = scoring.goalie_fp(w, suffix="_pg")
        out[f"{label}_fp_pg"] = fp.where(out[f"{label}_GP"] >= MIN_GP.get(label, 1))

    out["proj_fp_pg"] = _blend(out)
    # Goals against per game played: the baseline that opponent strength scales.
    out["ga_pg"] = out["season_GA"] / out["season_GP"].replace(0, np.nan)
    out.attrs.update({"as_of": as_of, "end": end, "starts": starts, "scoring": scoring})
    return out

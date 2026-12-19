"""Goalie scoring review: the numbers behind the report.

Reads every stored regular season from the local game store (data/games/) and writes
``data.json`` next to this file: per-season goalie fantasy points per start under the
league's scoring, smoothed distributions (points, saves, goals against, save %),
shot-quality context, what each alternative scoring rule would do, and this season's
tail ends (bad and big starts by goalie and team).

Run from the project root, then rebuild the page:

    python research/goalie_scoring_review/analysis.py
    python research/goalie_scoring_review/build.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.core.game_store import GameStore  # noqa: E402
from src.puck.scoring import LEAGUE_SCORING  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAMS = 10                 # league size: starters = 2 goalies and 10 skaters per team
MIN_STARTS = 8             # goalies need this many starts to appear in the tail-end lists
BAD_NIGHT, BIG_NIGHT = -3, 8

CURRENT = "Current (GA −1.2)"
SCENARIOS = {               # saves can only be scored in steps of 0.1
    CURRENT: {"W": 3, "GA": -1.2, "SV": 0.2, "SO": 2},
    "GA −1.0": {"W": 3, "GA": -1.0, "SV": 0.2, "SO": 2},
    "GA −0.8": {"W": 3, "GA": -0.8, "SV": 0.2, "SO": 2},
    "GA −0.6": {"W": 3, "GA": -0.6, "SV": 0.2, "SO": 2},
    "SV 0.3": {"W": 3, "GA": -1.2, "SV": 0.3, "SO": 2},
    "SV 0.3 + GA −1.6": {"W": 3, "GA": -1.6, "SV": 0.3, "SO": 2},
}

GRID_FP = np.linspace(-10, 16, 261)
GRID_SV = np.linspace(5, 50, 181)
GRID_GA = np.linspace(0, 9, 181)
GRID_SVP = np.linspace(0.75, 1.0, 126)


def points(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    return sum(df[c] * v for c, v in weights.items())


def density(values, grid: np.ndarray, bandwidth: float) -> list[float]:
    """Gaussian-smoothed histogram, scaled to integrate to 1."""
    v = np.asarray(values, dtype=float)
    d = np.exp(-0.5 * ((grid[:, None] - v[None, :]) / bandwidth) ** 2).sum(axis=1)
    return [round(float(x), 5) for x in d / (len(v) * bandwidth * np.sqrt(2 * np.pi))]


def label(season: int) -> str:
    return f"{str(season)[:4]}-{str(season)[6:]}"


def season_summary(store: GameStore, season: int, partial: bool) -> dict:
    g = store.load("goalies", season)
    g = g[g["game_type"] == 2]
    k = store.load("skaters", season)
    k = k[k["game_type"] == 2]
    teams = store.load("teams", season)
    teams = teams[teams["game_type"] == 2]
    starts = g[g["GS"] == 1].copy()
    starts["fp"] = points(starts, SCENARIOS[CURRENT])
    busy = starts[starts["SA"] >= 10]

    sh = store.load("shots", season)
    sh = sh[sh["game_type"] == 2]
    on_goal = sh[sh["event"].isin(["shot", "goal"]) & ~sh["empty_net"]]
    team_games = sh.groupby(["game_id", "team"]).ngroups
    hd, other = on_goal[on_goal["danger"] == "high"], on_goal[on_goal["danger"] != "high"]

    skater_totals = points(k, LEAGUE_SCORING.skater).groupby(k["player_id"]).sum().sort_values(ascending=False)
    scen = {}
    for name, w in SCENARIOS.items():
        per_start = points(starts, w)
        goalie_totals = points(g, w).groupby(g["player_id"]).sum().sort_values(ascending=False)
        top_g, top_k = goalie_totals.head(2 * TEAMS), skater_totals.head(10 * TEAMS)
        scen[name] = {"mean": round(per_start.mean(), 2), "median": round(per_start.median(), 2),
                      "neg": round((per_start < 0).mean(), 3), "bad": round((per_start <= BAD_NIGHT).mean(), 3),
                      "starter_g_avg": round(top_g.mean(), 1), "starter_k_avg": round(top_k.mean(), 1),
                      "g_to_k": round(top_g.mean() / top_k.mean(), 3)}

    w = SCENARIOS[CURRENT]
    return {
        "season": season, "label": label(season), "partial": partial, "starts": int(len(starts)),
        "sv_pct": round(g["SV"].sum() / g["SA"].sum(), 4),
        "ga_per_start": round(starts["GA"].mean(), 2), "sa_per_start": round(starts["SA"].mean(), 1),
        "gpg": round(teams["GF"].mean() * 2, 2),
        "win_pct_starts": round(starts["W"].mean(), 3), "so_rate": round(starts["SO"].mean(), 3),
        "hd_sog": round(len(hd) / team_games, 1), "oth_sog": round(len(other) / team_games, 1),
        "svp_hd": round(1 - (hd["event"] == "goal").mean(), 3),
        "svp_oth": round(1 - (other["event"] == "goal").mean(), 3),
        "components": {c: round(w[c] * starts[c].mean(), 2) for c in ("W", "SV", "GA", "SO")},
        "density": density(starts["fp"], GRID_FP, 0.9),
        "d_sv": density(starts["SV"], GRID_SV, 1.6),
        "d_ga": density(starts["GA"], GRID_GA, 0.45),
        "d_svp": density(busy["SV"] / busy["SA"], GRID_SVP, 0.012),
        "scen": scen,
        "tails": {"neg": round((starts["fp"] < 0).mean(), 3), "disaster": round((starts["fp"] <= BAD_NIGHT).mean(), 3),
                  "big": round((starts["fp"] >= BIG_NIGHT).mean(), 3), "huge": round((starts["fp"] >= 10).mean(), 3)},
    }


def tail_ends(store: GameStore, season: int) -> dict:
    """This season's bad and big starts: by goalie, by team, and the single best and worst games."""
    g = store.load("goalies", season)
    starts = g[(g["game_type"] == 2) & (g["GS"] == 1)].copy()
    starts["fp"] = points(starts, SCENARIOS[CURRENT])
    by = starts.groupby("player_id")
    gp = pd.DataFrame({
        "name": by["name"].last(), "team": by["team"].last(), "starts": by.size(), "avg": by["fp"].mean(),
        "neg": by["fp"].apply(lambda x: int((x < 0).sum())),
        "disaster": by["fp"].apply(lambda x: int((x <= BAD_NIGHT).sum())),
        "big": by["fp"].apply(lambda x: int((x >= BIG_NIGHT).sum())),
        "svp": by["SV"].sum() / by["SA"].sum(),
    })
    q = gp[gp["starts"] >= MIN_STARTS].copy()
    q["neg_rate"], q["big_rate"] = q["neg"] / q["starts"], q["big"] / q["starts"]
    cols = ["name", "team", "starts", "neg", "neg_rate", "disaster", "big", "big_rate", "avg", "svp"]

    def records(df: pd.DataFrame) -> list[dict]:
        return [{c: (round(float(r[c]), 3) if isinstance(r[c], float) else
                     (int(r[c]) if not isinstance(r[c], str) else r[c])) for c in cols} for _, r in df.iterrows()]

    bt = starts.groupby("team")
    teams = pd.DataFrame({"starts": bt.size(), "neg": bt["fp"].apply(lambda x: (x < 0).mean()),
                          "big": bt["fp"].apply(lambda x: (x >= BIG_NIGHT).mean()), "avg": bt["fp"].mean(),
                          "sa": bt["SA"].mean(), "ga": bt["GA"].mean()}).sort_values("avg")

    def games(df: pd.DataFrame) -> list[dict]:
        return [{"date": str(r.date), "name": r.name, "team": r.team, "opp": r.opp, "GA": int(r.GA),
                 "SA": int(r.SA), "fp": round(float(r.fp), 1)} for r in df.itertuples()]

    return {
        "min_starts": MIN_STARTS, "n_qual": int(len(q)), "cur_label": label(season),
        "worst_goalies": records(q.sort_values(["neg_rate", "avg"], ascending=[False, True]).head(10)),
        "best_goalies": records(q.sort_values(["big_rate", "avg"], ascending=[False, False]).head(10)),
        "teams": [{"team": t, **{c: round(float(v), 3) for c, v in r.items()}} for t, r in teams.iterrows()],
        "worst_games": games(starts.nsmallest(5, "fp")), "best_games": games(starts.nlargest(5, "fp")),
    }


def main() -> None:
    store = GameStore()
    seasons = store.seasons()[-5:]
    current = seasons[-1]
    rows = [season_summary(store, s, partial=(s == current)) for s in seasons]
    games = store.load("games", current)
    tails = tail_ends(store, current)
    tails["by_season"] = [{"label": r["label"], **r.pop("tails")} for r in rows]
    out = {
        "seasons": rows, "scenarios": list(SCENARIOS), "teams": TEAMS,
        "data_through": str(games["date"].max()), "tails": tails,
        "grid": [round(float(x), 2) for x in GRID_FP], "g_sv": [round(float(x), 2) for x in GRID_SV],
        "g_ga": [round(float(x), 3) for x in GRID_GA], "g_svp": [round(float(x), 4) for x in GRID_SVP],
    }
    (HERE / "data.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        c = r["scen"][CURRENT]
        print(f'{r["label"]}: {r["starts"]} starts, SV% {r["sv_pct"]:.3f}, {c["mean"]:.2f} pts/start, '
              f'{c["neg"]:.0%} below 0, goalie/skater value {c["g_to_k"]:.0%}')
    print(f'Data through {out["data_through"]} -> {HERE / "data.json"}')


if __name__ == "__main__":
    main()

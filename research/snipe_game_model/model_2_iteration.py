"""Model iteration 2: new features, forward/defense split, per-stat models, structured model.

Walk-forward test across every stored season: models are refit at fixed points in each
season (Oct 1, Nov 15, Jan 1, Feb 15) on all earlier games and predict the games up to
the next refit. 2022-23 is training only (it has no previous season).

Models (all scored on the same games):

* M0 current projection: the app's 70/20/10 FP/G with the matchup adjustment
* M1 gradient boosting, first-pass features (entry 1)
* M2 M1 + new features: opposing starting goalie, return from absence, teammates
* M3 M2, separate models for forwards and defensemen
* M4 M2 as per-stat models (G, A, PPP, SHP, GWG, +/-, HIT, BLK), summed with league scoring
* M5 M4, separate for forwards and defensemen
* M6 structured linear model: talent x deployment x context (~20 engineered features)

Run from the project root (about 30-40 minutes):

    python research/snipe_game_model/model_2_iteration.py

Writes predictions to data/snipe/model2_predictions.parquet and prints every table
quoted in notebook entry 2.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.core.game_store import GameStore  # noqa: E402
from src.puck.scoring import LEAGUE_SCORING  # noqa: E402
from src.snipe.features import add_absence, add_opp_goalie, add_teammates, build_skater_games  # noqa: E402
from src.snipe.pairs import load_pairs  # noqa: E402

OUT = ROOT / "data" / "snipe" / "model2_predictions.parquet"
REFITS = [(10, 1), (11, 15), (1, 1), (2, 15)]           # (month, day) in each season
COMPONENTS = {s: w for s, w in LEAGUE_SCORING.skater.items()}  # G A PM PPP SHP GWG HIT BLK
COUNT_STATS = {"G", "A", "PPP", "SHP", "GWG", "HIT", "BLK"}    # Poisson loss; PM uses squared error
NEW_PREFIXES = ("og_", "ab_", "lm_")
RNG = np.random.default_rng(0)


def build_table() -> pd.DataFrame:
    store = GameStore()
    df = build_skater_games(store)
    df = add_opp_goalie(df, store)
    df = add_absence(df)
    df = add_teammates(df, load_pairs(store.seasons()))
    df = df[df["base_fp"].notna()].reset_index(drop=True)
    df["is_D"] = (df["pos"] == "D").astype(int)
    return df


def feature_sets(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    old = [c for c in df.columns
           if (c.startswith(("s_", "l14_", "l30_", "g10_", "ps_", "c_", "tm_", "op_")) and df[c].dtype.kind in "fi")
           or c in ("home", "b2b", "game_no", "is_D", "base_fp", "base_adj_fp")]
    new = old + [c for c in df.columns if c.startswith(NEW_PREFIXES) and df[c].dtype.kind in "fi"]
    return old, new


def structured(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features for the linear model: talent, deployment, context."""
    gp_s, gp_c = df["s_GP"].fillna(0), df["c_GP"].fillna(0)
    lg = 1.8
    talent = (df["c_fp_pg"].fillna(lg) * gp_c + lg * 20) / (gp_c + 20)               # long-run, shrunk
    season = (df["s_fp_pg"].fillna(talent) * gp_s + talent * 15) / (gp_s + 15)        # this season, shrunk to talent
    x = pd.DataFrame({
        "talent": talent, "season": season, "prev": df["ps_fp_pg"].fillna(talent),
        "toi_l14_vs_s": (df["l14_toi_pg"] - df["s_toi_pg"]).fillna(0),
        "toi_s": df["s_toi_pg"].fillna(df["c_toi_pg"]).fillna(15),
        "pp_l14": df["l14_pp_share"].fillna(df["s_pp_share"]).fillna(0),
        "pp_s": df["s_pp_share"].fillna(df["c_pp_share"]).fillna(0),
        "hit_blk": (0.3 * (df["c_HIT_pg"] + df["c_BLK_pg"])).fillna(0.6),
        "sog": df["c_SOG_pg"].fillna(1.5),
        "opp_eff": df["op_skater_effect"].fillna(0), "tm_gf": df["tm_gf_index"].fillna(1),
        "og_svp": df["og_c_svp"].fillna(0.9) - 0.9, "home": df["home"], "b2b": df["b2b"].fillna(0),
        "back": df["ab_first_back"], "lm_es": df["lm_es_q"].fillna(df["lm_es_q"].median()),
        "out_fp": df["lm_team_out_fp"], "is_D": df["is_D"], "early": (gp_s < 10).astype(int),
    })
    x["lm_pp"] = df["lm_pp_q"].fillna(0) * x["pp_l14"]
    x["season_x_early"] = x["season"] * x["early"]
    x["talent_x_early"] = x["talent"] * x["early"]
    x["opp_x_talent"] = x["opp_eff"] * x["talent"]
    return x


def gb(loss: str = "squared_error", iters: int = 300) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss=loss, max_iter=iters, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=200, l2_regularization=1.0, random_state=0)


def fit_predict_total(tr, te, X, split):
    if not split:
        return gb().fit(tr[X], tr["y_fp"]).predict(te[X])
    p = np.zeros(len(te))
    for d in (0, 1):
        a, b = tr["is_D"] == d, (te["is_D"] == d).to_numpy()
        if b.any():
            p[b] = gb().fit(tr.loc[a, X], tr.loc[a, "y_fp"]).predict(te.loc[b, X])
    return p


def fit_predict_components(tr, te, X, split):
    total = np.zeros(len(te))
    groups = [(tr.index == tr.index, np.ones(len(te), bool))] if not split else \
        [((tr["is_D"] == d).to_numpy(), (te["is_D"] == d).to_numpy()) for d in (0, 1)]
    for stat, w in COMPONENTS.items():
        loss = "poisson" if stat in COUNT_STATS else "squared_error"
        iters = 100 if stat in ("SHP", "GWG") else 250
        for a, b in groups:
            if b.any():
                y = tr.loc[a, f"y_{stat}"]
                total[b] += w * gb(loss, iters).fit(tr.loc[a, X], y).predict(te.loc[b, X])
    return total


def blocks(df: pd.DataFrame):
    for season in sorted(df["season"].unique()):
        if season == df["season"].min():
            continue
        y0 = season // 10000
        cuts = [pd.Timestamp(y0 + (m < 7), m, d) for m, d in REFITS] + [pd.Timestamp(y0 + 1, 8, 1)]
        for a, b in zip(cuts, cuts[1:]):
            te = df[(df["season"] == season) & (df["date"] >= a) & (df["date"] < b)]
            if len(te):
                yield a, df[df["date"] < a], te


def main() -> None:
    t0 = time.time()
    df = build_table()
    old, new = feature_sets(df)
    print(f"table {len(df):,} rows; features: first pass {len(old)}, with new groups {len(new)} ({time.time() - t0:.0f}s)")
    S = structured(df)
    preds = []
    for cut, tr, te in blocks(df):
        t = time.time()
        p = pd.DataFrame(index=te.index)
        p["M0"] = te["base_adj_fp"]
        p["M1"] = fit_predict_total(tr, te, old, split=False)
        p["M2"] = fit_predict_total(tr, te, new, split=False)
        p["M3"] = fit_predict_total(tr, te, new, split=True)
        p["M4"] = fit_predict_components(tr, te, new, split=False)
        p["M5"] = fit_predict_components(tr, te, new, split=True)
        lin = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(S.loc[tr.index], tr["y_fp"])
        p["M6"] = lin.predict(S.loc[te.index])
        preds.append(p)
        print(f"  refit {cut.date()}: train {len(tr):,}, test {len(te):,} ({time.time() - t:.0f}s)", flush=True)
    P = pd.concat(preds)
    res = df.loc[P.index, ["game_id", "date", "season", "player_id", "pos", "is_D", "s_GP", "y_fp"]].join(P)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT)
    report(res)

    # Which new feature groups matter: permutation by group on the last block (M2-style model).
    cut, tr, te = list(blocks(df))[-1]
    model = gb().fit(tr[new], tr["y_fp"])
    sample = te.sample(min(len(te), 12000), random_state=0)
    base = np.sqrt(((sample["y_fp"] - model.predict(sample[new])) ** 2).mean())
    print("\nfeature-group importance (RMSE increase when the group is scrambled, last block):")
    groups = {"own: all stored games (c_)": "c_", "own: season (s_)": "s_", "own: last 14 days": "l14_",
              "own: last 30 days": "l30_", "own: last 10 games": "g10_", "own: previous season": "ps_",
              "team (tm_)": "tm_", "opponent (op_)": "op_", "opposing goalie (og_)": "og_",
              "return from absence (ab_)": "ab_", "teammates (lm_)": "lm_"}
    for name, pre in groups.items():
        cols = [c for c in new if c.startswith(pre)]
        x = sample[new].copy()
        perm = RNG.permutation(len(x))
        x[cols] = x[cols].to_numpy()[perm]
        print(f"   {name:32s} {np.sqrt(((sample['y_fp'] - model.predict(x)) ** 2).mean()) - base:+.4f}")
    print(f"\ntotal {time.time() - t0:.0f}s")


def rmse(a, b) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def report(res: pd.DataFrame) -> None:
    models = [c for c in res.columns if c.startswith("M")]
    pd.set_option("display.width", 250)
    rank = {m: res.groupby("date").apply(lambda h: h["y_fp"].corr(h[m], method="spearman"), include_groups=False).mean()
            for m in models}
    print("\noverall (walk-forward, 2023-24 to now):")
    print(pd.DataFrame({"RMSE": {m: rmse(res.y_fp, res[m]) for m in models}, "rank": rank}).round(4).to_string())
    print("\nRMSE by season:")
    print(res.groupby("season").apply(lambda h: pd.Series({m: rmse(h.y_fp, h[m]) for m in models}), include_groups=False).round(4).to_string())
    print("\nRMSE by stage (team games played before the game):")
    res = res.assign(stage=pd.cut(res["s_GP"], [0, 10, 20, 40, 82], labels=["1-10", "11-20", "21-40", "41+"]))
    print(res.groupby("stage", observed=True).apply(lambda h: pd.Series({"n": len(h), **{m: rmse(h.y_fp, h[m]) for m in models}}), include_groups=False).round(4).to_string())
    print("\nRMSE by position:")
    print(res.groupby("is_D").apply(lambda h: pd.Series({"n": len(h), **{m: rmse(h.y_fp, h[m]) for m in models}}), include_groups=False).round(4).to_string())
    print("\nmean prediction vs actual (calibration):")
    print(res[["y_fp"] + models].mean().round(3).to_string())

    # Start/sit replay: close calls the current projection rates within 0.5 FP of each other.
    rows = []
    for (date, d), h in res.groupby(["date", "is_D"]):
        if len(h) < 4:
            continue
        idx = h.index.to_numpy()
        a = RNG.choice(idx, size=min(60, len(idx)), replace=True)
        b = RNG.choice(idx, size=len(a), replace=True)
        keep = (a != b) & (np.abs(res.loc[a, "M0"].to_numpy() - res.loc[b, "M0"].to_numpy()) <= 0.5)
        rows.append(pd.DataFrame({"a": a[keep], "b": b[keep]}))
    pairs = pd.concat(rows, ignore_index=True)
    ya, yb = res.loc[pairs.a, "y_fp"].to_numpy(), res.loc[pairs.b, "y_fp"].to_numpy()
    print(f"\nstart/sit replay: {len(pairs):,} close calls (current projection within 0.5 FP)")
    for m in models:
        pa, pb = res.loc[pairs.a, m].to_numpy(), res.loc[pairs.b, m].to_numpy()
        pick = np.where(pa >= pb, ya, yb)
        other = np.where(pa >= pb, yb, ya)
        decided = ya != yb
        print(f"   {m}: picks the better player {((pick > other)[decided]).mean():.1%} of decided calls, "
              f"avg FP of pick {pick.mean():.3f}")


if __name__ == "__main__":
    main()

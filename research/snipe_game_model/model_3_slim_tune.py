"""Model iteration 3: slim down and tune the per-stat model, and fix its under-prediction.

Builds on entry 2's lead model (per-stat gradient boosting, summed with league scoring,
one model for all skaters). Walk-forward across every stored season with two refits
per season (Oct 1, Jan 1) to keep the run time down; every variant is scored on the
same games.

Feature variants:

* full     - everything entry 2's per-stat model used
* no_weak  - drops return-from-absence (ab_) and team (tm_) features, which showed nothing
* no_gameday - no_weak without the opposing starter (og_) and teammate (lm_) features,
               so no game-day lineup information is needed
* lean     - no_weak without the last-30-day and last-10-game windows

Tuning variants (on the best feature set): a smoother model (more, smaller steps,
larger leaves) and a more flexible one (bigger trees).

Calibration: each block's predictions are corrected by the average miss of the
previous block's out-of-sample predictions (nothing is used from the block itself).

    python research/snipe_game_model/model_3_slim_tune.py   # about 75 minutes

Each block's predictions are saved to data/snipe/model3_blocks/ as soon as they are
made, so an interrupted run (computer asleep) picks up where it stopped when re-run.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import model_2_iteration as m2  # noqa: E402

OUT = m2.ROOT / "data" / "snipe" / "model3_predictions.parquet"
CKPT = m2.ROOT / "data" / "snipe" / "model3_blocks"
REFITS = [(10, 1), (1, 1)]
SETTINGS = {
    "default": dict(learning_rate=0.05, max_iter=250, max_leaf_nodes=31, min_samples_leaf=200),
    "smooth": dict(learning_rate=0.03, max_iter=450, max_leaf_nodes=15, min_samples_leaf=400),
    "flexible": dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=63, min_samples_leaf=100),
}


def feature_variants(df: pd.DataFrame) -> dict[str, list[str]]:
    _, full = m2.feature_sets(df)
    no_weak = [c for c in full if not c.startswith(("ab_", "tm_"))]
    return {
        "full": full,
        "no_weak": no_weak,
        "no_gameday": [c for c in no_weak if not c.startswith(("og_", "lm_"))],
        "lean": [c for c in no_weak if not c.startswith(("l30_", "g10_"))],
    }


def per_stat(tr: pd.DataFrame, te: pd.DataFrame, X: list[str], setting: str) -> np.ndarray:
    total = np.zeros(len(te))
    for stat, w in m2.COMPONENTS.items():
        kw = dict(SETTINGS[setting])
        if stat in ("SHP", "GWG"):
            kw["max_iter"] = max(100, kw["max_iter"] // 2)
        loss = "poisson" if stat in m2.COUNT_STATS else "squared_error"
        model = HistGradientBoostingRegressor(loss=loss, l2_regularization=1.0, random_state=0, **kw)
        total += w * model.fit(tr[X], tr[f"y_{stat}"]).predict(te[X])
    return total


def blocks(df: pd.DataFrame):
    for season in sorted(df["season"].unique())[1:]:
        y0 = season // 10000
        cuts = [pd.Timestamp(y0 + (m < 7), m, d) for m, d in REFITS] + [pd.Timestamp(y0 + 1, 8, 1)]
        for a, b in zip(cuts, cuts[1:]):
            te = df[(df["season"] == season) & (df["date"] >= a) & (df["date"] < b)]
            if len(te):
                yield a, df[df["date"] < a], te


def main() -> None:
    t0 = time.time()
    df = m2.build_table()
    variants = feature_variants(df)
    print("features:", {k: len(v) for k, v in variants.items()}, f"({time.time() - t0:.0f}s)", flush=True)
    runs = [(f"{name} / default", X, "default") for name, X in variants.items()]
    preds = []
    for cut, tr, te in blocks(df):
        t = time.time()
        p = pd.DataFrame({"M0": te["base_adj_fp"]}, index=te.index)
        for label, X, setting in runs:
            p[label] = cached(label, cut, lambda: per_stat(tr, te, X, setting), te.index)
        preds.append(p)
        print(f"  refit {cut.date()}: train {len(tr):,}, test {len(te):,} ({time.time() - t:.0f}s)", flush=True)
    P = pd.concat(preds)
    res = df.loc[P.index, ["date", "season", "is_D", "s_GP", "y_fp"]].join(P)

    # Tuning on the best feature set by nightly ranking.
    best = max(variants, key=lambda v: rank(res, f"{v} / default"))
    print(f"\nbest feature set: {best}; tuning it", flush=True)
    tuned = []
    for cut, tr, te in blocks(df):
        t = time.time()
        p = pd.DataFrame(index=te.index)
        for setting in ("smooth", "flexible"):
            label = f"{best} / {setting}"
            p[label] = cached(label, cut, lambda: per_stat(tr, te, variants[best], setting), te.index)
        tuned.append(p)
        print(f"  refit {cut.date()} ({time.time() - t:.0f}s)", flush=True)
    res = res.join(pd.concat(tuned))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(OUT)
    report(res)
    print(f"\ntotal {time.time() - t0:.0f}s")


def cached(label: str, cut: pd.Timestamp, compute, index: pd.Index) -> np.ndarray:
    """Load this block's saved predictions, or compute and save them."""
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"{label.replace(' / ', '__')}_{cut:%Y%m%d}.parquet"
    if path.exists():
        saved = pd.read_parquet(path)["pred"]
        if len(saved) == len(index):
            return saved.to_numpy()
    pred = compute()
    pd.DataFrame({"pred": pred}).to_parquet(path)
    return pred


def rmse(a, b) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def rank(res: pd.DataFrame, col: str) -> float:
    return float(res.groupby("date").apply(lambda h: h["y_fp"].corr(h[col], method="spearman"),
                                           include_groups=False).mean())


def calibrated(res: pd.DataFrame, col: str) -> pd.Series:
    """Shift each block by the previous block's average miss (out-of-sample only)."""
    block = res["date"].map(lambda d: (d.year, d.month >= 10 or d.month < 1)).astype(str)
    order = res.groupby(block)["date"].min().sort_values().index
    miss = (res["y_fp"] - res[col]).groupby(block).mean().reindex(order)
    shift = miss.shift(1).fillna(0.0)
    return res[col] + block.map(shift)


def report(res: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    models = [c for c in res.columns if c == "M0" or " / " in c]
    print("\nwalk-forward, 2023-24 to now:")
    rows = {m: {"RMSE": rmse(res.y_fp, res[m]), "rank": rank(res, m), "mean pred": res[m].mean()} for m in models}
    print(pd.DataFrame(rows).T.round(4).to_string(), f"\n(actual mean {res.y_fp.mean():.3f})")
    print("\nRMSE by stage:")
    st = res.assign(stage=pd.cut(res["s_GP"], [0, 10, 20, 40, 82], labels=["1-10", "11-20", "21-40", "41+"]))
    print(st.groupby("stage", observed=True).apply(lambda h: pd.Series({m: rmse(h.y_fp, h[m]) for m in models}),
                                                   include_groups=False).round(4).to_string())
    best = min((m for m in models if m != "M0"), key=lambda m: -rank(res, m))
    cal = calibrated(res, best)
    print(f"\ncalibration fix on {best}: RMSE {rmse(res.y_fp, res[best]):.4f} -> {rmse(res.y_fp, cal):.4f}, "
          f"mean {res[best].mean():.3f} -> {cal.mean():.3f} (actual {res.y_fp.mean():.3f})")
    dec = pd.qcut(res[best], 10, labels=False)
    print("\npredicted vs actual by prediction decile (best model):")
    print(res.groupby(dec).agg(pred=(best, "mean"), actual=("y_fp", "mean"), n=("y_fp", "size")).round(3).to_string())


if __name__ == "__main__":
    main()

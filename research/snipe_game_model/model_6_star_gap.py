"""Model iteration 6: closing the leftover star gap.

After entry 5's calibration, the best players were still ~0.09 FP/G under-predicted.
Candidates, each a variant of the app model (src/snipe/game_model.py):

* base        - the app model as it stands (entry 4's "all" predictions, reused)
* rating_feat - the per-stat models also see the player's pre-game rating directly
* loose_GA    - goals and assists models with smaller leaves (100 games, 31 leaves),
                so they can follow the extremes more closely
* both        - rating_feat + loose_GA

Walk-forward with refits Oct 1 and Jan 1 (as in entry 4; each block saved to
data/snipe/model6_blocks/ so an interrupted run resumes). Then every variant gets entry 5's
calibration (a + b * prediction + c * rating), fit only on earlier blocks.

    python research/snipe_game_model/model_6_star_gap.py   # about 15 minutes
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import model_2_iteration as m2  # noqa: E402
import model_4_fantasy_relevant as m4  # noqa: E402
from src.snipe.game_model import GameModel, pregame_rating  # noqa: E402

CKPT = m2.ROOT / "data" / "snipe" / "model6_blocks"
LOOSE = {s: {"max_leaf_nodes": 31, "min_samples_leaf": 100} for s in ("G", "A")}
VARIANTS = {
    "rating_feat": dict(extra_features=("rating",), overrides={}),
    "loose_GA": dict(extra_features=(), overrides=LOOSE),
    "both": dict(extra_features=("rating",), overrides=LOOSE),
}


def cached(label, cut, compute, n):
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"{label}_{cut:%Y%m%d}.parquet"
    if path.exists():
        saved = pd.read_parquet(path)["pred"]
        if len(saved) == n:
            return saved.to_numpy()
    pred = np.asarray(compute())
    pd.DataFrame({"pred": pred}).to_parquet(path)
    return pred


def calibrated(res: pd.DataFrame, col: str) -> pd.Series:
    """Entry 5's calibration, each block fit on earlier blocks only (first block left NaN)."""
    out = pd.Series(np.nan, index=res.index)
    blocks = sorted(res["block"].unique(), key=lambda b: res.loc[res.block == b, "date"].min())
    for i, b in enumerate(blocks[1:], 1):
        past = res[res["block"].isin(blocks[:i])]
        fit = LinearRegression().fit(past[[col, "rating"]].to_numpy(), past["y_fp"].to_numpy())
        cur = res["block"] == b
        out[cur] = fit.predict(res.loc[cur, [col, "rating"]].to_numpy())
    return out


def main() -> None:
    t0 = time.time()
    df = m2.build_table()
    df["rating"] = pregame_rating(df)
    df["rank"] = m4.nightly_rank(df)
    df["is_top300"] = df["rank"] <= 300
    base = pd.read_parquet(m2.ROOT / "data" / "snipe" / "model4_predictions.parquet")["all"]
    preds = []
    for cut, tr, te in m4.blocks(df):
        t = time.time()
        p = pd.DataFrame({"M0": te["base_adj_fp"], "base": base.reindex(te.index)}, index=te.index)
        for label, kw in VARIANTS.items():
            p[label] = cached(label, cut, lambda: GameModel.fit(tr, **kw).predict_raw(te), len(te))
        preds.append(p)
        print(f"  refit {cut.date()}: train {len(tr):,}, test {len(te):,} ({time.time() - t:.0f}s)", flush=True)
    res = df.loc[pd.concat(preds).index, ["date", "season", "is_D", "y_fp", "is_top300", "rating"]].join(pd.concat(preds))
    res["block"] = res["date"].dt.year * 10 + (res["date"].dt.month >= 10).astype(int)
    models = ["base", *VARIANTS]
    for m in models:
        res[f"{m}+cal"] = calibrated(res, m)
    res = res.dropna(subset=[f"{m}+cal" for m in models])
    cols = ["M0"] + [f"{m}+cal" for m in models]
    pd.set_option("display.width", 250)
    for label, h in [("top-300 players (main scoreboard)", res[res.is_top300]), ("all skaters", res)]:
        print(f"\n== {label}: {len(h):,} games, actual mean {h.y_fp.mean():.3f}")
        t = pd.DataFrame({m: {"RMSE": m4.rmse(h.y_fp, h[m]), "rank": m4.rank_corr(h, m), "mean pred": h[m].mean()}
                          for m in cols}).T
        print(t.join(m4.close_calls(h, cols)).round(4).to_string())
    top = res[res.is_top300]
    grp = pd.qcut(top["rating"], 5, labels=["lowest 20%", "20-40%", "40-60%", "60-80%", "top 20%"])
    print("\ntop-300: mean predicted vs actual by rating group (calibrated)")
    print(top.groupby(grp, observed=True)[["y_fp"] + cols].mean().round(3).to_string())
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

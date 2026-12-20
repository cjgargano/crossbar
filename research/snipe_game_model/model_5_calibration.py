"""Model iteration 5: calibrating the model's level, especially for good players.

Entry 4 found the app model about 0.09 FP/G too low for top-300 players. This tests
corrections applied on top of its saved walk-forward predictions
(data/snipe/model4_predictions.parquet, column "all"; run model_4 first). Each block is
corrected using only the out-of-sample predictions of earlier blocks, so the first block
is scored without a correction and left out of the comparison.

* shift      - add the average miss of earlier blocks (one number for everyone)
* linear     - actual ~ a + b * predicted (stretches a squeezed model)
* isotonic   - any rising curve of predicted -> actual
* linear+rating - actual ~ a + b * predicted + c * pre-game rating (lets good players
                  get more than their prediction alone gives them; can re-order players)

    python research/snipe_game_model/model_5_calibration.py   # about a minute
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import model_2_iteration as m2  # noqa: E402
import model_4_fantasy_relevant as m4  # noqa: E402

PRED = m2.ROOT / "data" / "snipe" / "model4_predictions.parquet"
RNG = np.random.default_rng(0)


def rating(df: pd.DataFrame) -> pd.Series:
    """The pre-game rating used for the top-300 ranking (season FP/G blended with last season)."""
    s_gp, ps_gp = df["s_GP"].fillna(0), df["ps_GP"].fillna(0)
    has_prev = ps_gp >= 20
    blended = (df["s_fp_pg"].fillna(0) * s_gp + df["ps_fp_pg"].where(has_prev) * 10) / (s_gp + 10)
    return blended.where(has_prev, df["s_fp_pg"]).fillna(df["c_fp_pg"])


def block_of(dates: pd.Series) -> pd.Series:
    """Oct-Dec and Jan-Aug halves of each season, matching model_4's refits."""
    return dates.dt.year * 10 + (dates.dt.month >= 10).astype(int)


def calibrate(res: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=res.index)
    blocks = sorted(res["block"].unique(), key=lambda b: res.loc[res.block == b, "date"].min())
    for i, b in enumerate(blocks):
        cur = res["block"] == b
        if i == 0:
            continue
        past = res[res["block"].isin(blocks[:i])]
        x, y = past["all"].to_numpy(), past["y_fp"].to_numpy()
        out.loc[cur, "uncorrected"] = res.loc[cur, "all"]
        out.loc[cur, "shift"] = res.loc[cur, "all"] + (y - x).mean()
        lin = LinearRegression().fit(x[:, None], y)
        out.loc[cur, "linear"] = lin.predict(res.loc[cur, ["all"]].to_numpy())
        iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        out.loc[cur, "isotonic"] = iso.predict(res.loc[cur, "all"].to_numpy())
        X2 = past[["all", "rating"]].to_numpy()
        lr2 = LinearRegression().fit(X2, y)
        out.loc[cur, "linear+rating"] = lr2.predict(res.loc[cur, ["all", "rating"]].to_numpy())
        out.loc[cur, "M0"] = res.loc[cur, "M0"]
        if b == blocks[-1]:
            print(f"last block: linear a={lin.intercept_:.3f} b={lin.coef_[0]:.3f}; "
                  f"linear+rating a={lr2.intercept_:.3f} b={lr2.coef_[0]:.3f} c={lr2.coef_[1]:.3f}")
    return out.dropna()


def main() -> None:
    res = pd.read_parquet(PRED)
    df = m2.build_table()
    res["rating"] = rating(df).loc[res.index]
    res["block"] = block_of(res["date"])
    cal = calibrate(res)
    h = res.loc[cal.index, ["date", "season", "is_D", "y_fp", "is_top300", "rating"]].join(cal)
    models = ["M0", "uncorrected", "shift", "linear", "isotonic", "linear+rating"]
    pd.set_option("display.width", 250)
    for label, g in [("top-300 players (main scoreboard)", h[h.is_top300]), ("all skaters", h)]:
        print(f"\n== {label}: {len(g):,} games, actual mean {g.y_fp.mean():.3f}")
        t = pd.DataFrame({m: {"RMSE": m4.rmse(g.y_fp, g[m]), "rank": m4.rank_corr(g, m), "mean pred": g[m].mean()}
                          for m in models}).T
        print(t.join(m4.close_calls(g, models)).round(4).to_string())
    top = h[h.is_top300]
    print("\ntop-300: mean predicted vs actual by rating group")
    grp = pd.qcut(top["rating"], 5, labels=["lowest 20%", "20-40%", "40-60%", "60-80%", "top 20%"])
    print(top.groupby(grp, observed=True)[["y_fp"] + models].mean().round(3).to_string())
    print("\nall skaters: mean predicted vs actual by prediction decile (uncorrected vs linear)")
    dec = pd.qcut(h["uncorrected"], 10, labels=False) + 1
    print(h.groupby(dec)[["y_fp", "uncorrected", "shift", "linear", "linear+rating"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

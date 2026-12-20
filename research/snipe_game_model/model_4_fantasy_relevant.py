"""Model iteration 4: does focusing on fantasy-relevant players help?

In a 10-team league only about the top 300 players matter. Fantasy relevance is decided
**before each game**, from what was known then. A player's rating is his season-to-date
FP per game, blended with last season's (10 games' worth) when he played 20+ games last
season. He needs 5+ games this season, or 20+ last season, to be rated. Each night every
rated skater league-wide is ranked by his latest rating. The top N are fantasy-relevant
that night. (Choosing players by their end-of-season results would use hindsight, which
favors players who had lucky seasons.)

Versions of the app model (src/snipe/game_model.py), all scored on the same games:

* all       - trained on every skater (the app version as it stands)
* top300    - trained only on games of players in the top 300 at the time
* top384    - the same with the top 384 (32 teams x 20 skaters x 60%)
* weighted  - trained on every skater, games of top-300 players counted 3x

Scoreboard: games of top-300 players (main) and top-384 players, plus all skaters for the
versions trained on everyone. Walk-forward, refits Oct 1 and Jan 1 of each season, each
block saved to data/snipe/model4_blocks/ so an interrupted run resumes.

    python research/snipe_game_model/model_4_fantasy_relevant.py   # about 30 minutes
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import model_2_iteration as m2  # noqa: E402
from src.snipe.game_model import GameModel  # noqa: E402

CKPT = m2.ROOT / "data" / "snipe" / "model4_blocks"
OUT = m2.ROOT / "data" / "snipe" / "model4_predictions.parquet"
REFITS = [(10, 1), (1, 1)]
TOP_N = (300, 384)
WEIGHT = 3.0
RNG = np.random.default_rng(0)


def nightly_rank(df: pd.DataFrame) -> pd.Series:
    """League-wide rank (1 = best) of each row's player on that date, from pre-game ratings."""
    s_gp, ps_gp = df["s_GP"].fillna(0), df["ps_GP"].fillna(0)
    has_prev = ps_gp >= 20
    prev = df["ps_fp_pg"].where(has_prev)
    blended = (df["s_fp_pg"].fillna(0) * s_gp + prev * 10) / (s_gp + 10)
    rating = blended.where(has_prev, df["s_fp_pg"].where(s_gp >= 5))
    rating = rating.where((s_gp >= 5) | has_prev)

    rank = pd.Series(np.nan, index=df.index)
    for _, season in df.groupby("season"):
        latest: dict[int, float] = {}
        for date, night in season.sort_values("date").groupby("date"):
            for pid, r in zip(night["player_id"], rating.loc[night.index]):
                if pd.notna(r):
                    latest[pid] = r          # pre-game rating: known before tonight
                else:
                    latest.pop(pid, None)
            league = pd.Series(latest).rank(ascending=False, method="first")
            rank.loc[night.index] = night["player_id"].map(league).to_numpy()
    return rank


def blocks(df: pd.DataFrame):
    for season in sorted(df["season"].unique())[1:]:
        y0 = season // 10000
        cuts = [pd.Timestamp(y0 + (m < 7), m, d) for m, d in REFITS] + [pd.Timestamp(y0 + 1, 8, 1)]
        for a, b in zip(cuts, cuts[1:]):
            te = df[(df["season"] == season) & (df["date"] >= a) & (df["date"] < b)]
            if len(te):
                yield a, df[df["date"] < a], te


def cached(label: str, cut: pd.Timestamp, compute, n: int) -> np.ndarray:
    CKPT.mkdir(parents=True, exist_ok=True)
    path = CKPT / f"{label}_{cut:%Y%m%d}.parquet"
    if path.exists():
        saved = pd.read_parquet(path)["pred"]
        if len(saved) == n:
            return saved.to_numpy()
    pred = np.asarray(compute())
    pd.DataFrame({"pred": pred}).to_parquet(path)
    return pred


def with_shift(model: GameModel, tr: pd.DataFrame, cut: pd.Timestamp, rows: pd.DataFrame) -> np.ndarray:
    """Predict with the bias shift set from the 6 weeks before the refit.

    Those weeks are in the training data here, so this is a slightly optimistic stand-in
    for the app's out-of-sample shift. It's applied the same way to every version.
    """
    recent = tr[tr["date"] >= cut - pd.Timedelta(days=42)]
    shift = float((recent["y_fp"] - model.predict_raw(recent)).mean()) if len(recent) else 0.0
    return model.predict_raw(rows).to_numpy() + shift


def main() -> None:
    t0 = time.time()
    df = m2.build_table()
    df["rank"] = nightly_rank(df)
    for n in TOP_N:
        df[f"is_top{n}"] = df["rank"] <= n
    print(f"table {len(df):,} rows; share of games by top-300 players {df.is_top300.mean():.1%}, "
          f"top-384 {df.is_top384.mean():.1%} ({time.time() - t0:.0f}s)", flush=True)
    preds = []
    for cut, tr, te in blocks(df):
        t = time.time()
        p = pd.DataFrame({"M0": te["base_adj_fp"]}, index=te.index)
        p["all"] = cached("all", cut, lambda: with_shift(GameModel.fit(tr), tr, cut, te), len(te))
        for n in TOP_N:
            sub = tr[tr[f"is_top{n}"]]
            p[f"top{n}"] = cached(f"top{n}", cut, lambda: with_shift(GameModel.fit(sub), sub, cut, te), len(te))
        w = np.where(tr["is_top300"], WEIGHT, 1.0)
        p["weighted"] = cached("weighted", cut, lambda: with_shift(GameModel.fit(tr, sample_weight=w), tr, cut, te),
                               len(te))
        preds.append(p)
        print(f"  refit {cut.date()}: train {len(tr):,} (top-300 {int(tr.is_top300.sum()):,}), test {len(te):,} "
              f"({time.time() - t:.0f}s)", flush=True)
    P = pd.concat(preds)
    res = df.loc[P.index, ["date", "season", "s_GP", "is_D", "y_fp", "is_top300", "is_top384"]].join(P)
    res.to_parquet(OUT)
    report(res)
    print(f"\ntotal {time.time() - t0:.0f}s")


def rmse(a, b) -> float:
    return float(np.sqrt(((a - b) ** 2).mean()))


def rank_corr(h: pd.DataFrame, col: str) -> float:
    return float(h.groupby("date").apply(lambda g: g["y_fp"].corr(g[col], method="spearman"),
                                         include_groups=False).mean())


def close_calls(h: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for (_, d), g in h.groupby(["date", "is_D"]):
        if len(g) < 4:
            continue
        idx = g.index.to_numpy()
        a = RNG.choice(idx, size=min(60, len(idx)))
        b = RNG.choice(idx, size=len(a))
        keep = (a != b) & (np.abs(h.loc[a, "M0"].to_numpy() - h.loc[b, "M0"].to_numpy()) <= 0.5)
        rows.append(pd.DataFrame({"a": a[keep], "b": b[keep]}))
    pairs = pd.concat(rows, ignore_index=True)
    ya, yb = h.loc[pairs.a, "y_fp"].to_numpy(), h.loc[pairs.b, "y_fp"].to_numpy()
    out = {}
    for m in models:
        pa, pb = h.loc[pairs.a, m].to_numpy(), h.loc[pairs.b, m].to_numpy()
        pick, other = np.where(pa >= pb, ya, yb), np.where(pa >= pb, yb, ya)
        out[m] = {"close calls won": float((pick > other)[ya != yb].mean()), "avg FP of pick": float(pick.mean())}
    print(f"   ({len(pairs):,} close calls)")
    return pd.DataFrame(out).T


def report(res: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    models = ["M0", "all", "top300", "top384", "weighted"]
    for label, h in [("top-300 players (main scoreboard)", res[res.is_top300]), ("top-384 players", res[res.is_top384]),
                     ("all skaters", res)]:
        ms = models if label != "all skaters" else ["M0", "all", "weighted"]
        print(f"\n== {label}: {len(h):,} games, actual mean {h.y_fp.mean():.3f}")
        t = pd.DataFrame({m: {"RMSE": rmse(h.y_fp, h[m]), "rank": rank_corr(h, m), "mean pred": h[m].mean()}
                          for m in ms}).T
        print(t.join(close_calls(h, ms)).round(4).to_string())
        if label.startswith("top-300"):
            st = h.assign(stage=pd.cut(h["s_GP"], [0, 10, 20, 40, 82], labels=["1-10", "11-20", "21-40", "41+"]))
            print("   RMSE by stage:")
            print(st.groupby("stage", observed=True).apply(
                lambda g: pd.Series({m: rmse(g.y_fp, g[m]) for m in ms}), include_groups=False).round(4).to_string())
            print("   ranking by season:")
            print(h.groupby("season").apply(lambda g: pd.Series({m: rank_corr(g, m) for m in ms}),
                                            include_groups=False).round(4).to_string())


if __name__ == "__main__":
    main()

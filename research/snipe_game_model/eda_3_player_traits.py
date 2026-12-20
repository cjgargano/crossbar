"""EDA 3: age, draft position and NHL experience: year-over-year change, prediction bias, and model gain.

Part of the SNIPE per-game model notebook (research/snipe_game_model/index.html).
Run from the project root: python research/snipe_game_model/eda_3_player_traits.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from src.snipe.features import add_bio
from src.snipe.player_bio import PlayerProfiles
pd.set_option("display.width", 250)
pp = PlayerProfiles(); bio, career = pp.bio(), pp.career()
from src.snipe.features import build_skater_games
df = build_skater_games()
df = add_bio(df, bio, career)
print("coverage: age", df.age.notna().mean().round(3), "draft", (1 - df.undrafted.mean()).round(3), "nhl_GP median", df.nhl_GP.median())
# season-level year-over-year change
s = df.groupby(["player_id", "season"]).agg(GP=("y_fp", "size"), fp=("y_fp", "mean"), toi=("y_toi_sec", "mean"), age=("age", "min"),
                                            pick=("draft_overall", "first"), nhl_GP=("nhl_GP", "min"), pos=("pos", "first")).reset_index()
s["prev_season"] = s.season - 10001
s = s.merge(s[["player_id", "season", "GP", "fp", "toi"]].rename(columns={"season": "prev_season", "GP": "pGP", "fp": "pfp", "toi": "ptoi"}), on=["player_id", "prev_season"])
s = s[(s.GP >= 20) & (s.pGP >= 20)]
s["d_fp"] = s.fp - s.pfp; s["d_toi"] = (s.toi - s.ptoi) / 60
print(f"\n== year-over-year change in FP/G (both seasons 20+ GP), {len(s)} player-seasons")
s["age_b"] = pd.cut(s.age, [17, 21, 23, 25, 27, 29, 31, 33, 45])
print(s.groupby("age_b", observed=True).agg(n=("d_fp", "size"), d_fp=("d_fp", "mean"), d_toi_min=("d_toi", "mean"), fp=("fp", "mean")).round(3).to_string())
y = s[s.age < 24].copy()
y["pick_b"] = pd.cut(y.pick.astype(float), [0, 5, 15, 32, 64, 300]).astype(str).replace("nan", "undrafted")
print("\n  age < 24 by draft pick:"); print(y.groupby("pick_b").agg(n=("d_fp", "size"), d_fp=("d_fp", "mean"), d_toi_min=("d_toi", "mean"), pfp=("pfp", "mean")).round(3).to_string())
y["exp_b"] = pd.cut(y.nhl_GP, [-1, 82, 164, 1000]); print(y.groupby("exp_b", observed=True).agg(n=("d_fp", "size"), d_fp=("d_fp", "mean")).round(3).to_string())

# game-level residuals of the strongest simple predictor (career FP/G) by trait
d = df[df.base_fp.notna()].copy(); d["res_c"] = d.y_fp - d.c_fp_pg; d["res_b"] = d.y_fp - d.base_adj_fp
d["age_b"] = pd.cut(d.age, [17, 21, 23, 25, 28, 31, 34, 45]); d["pick_b"] = pd.cut(d.draft_overall.astype(float), [0, 5, 15, 32, 64, 300]).astype(str).replace("nan", "undrafted")
print("\n== game-level mean residual (actual - prediction) by trait")
print(d.groupby("age_b", observed=True)[["res_c", "res_b"]].agg(["mean", "size"]).round(3).to_string())
print(d[d.age < 24].groupby("pick_b")[["res_c", "res_b"]].mean().round(3).to_string())

# model gain from bio
d["is_D"] = (d.pos == "D").astype(int)
base_X = [c for c in d.columns if (c.startswith(("s_", "l14_", "l30_", "g10_", "ps_", "c_", "tm_", "op_")) and d[c].dtype.kind in "fi") or c in ("home", "b2b", "game_no", "is_D", "base_fp", "base_adj_fp")]
bio_X = ["age", "draft_overall", "yrs_since_draft", "undrafted", "nhl_GP", "nhl_seasons", "height_in", "weight_lb", "pre_GP"]
for c in bio_X: d[c] = d[c].astype(float)
rm = lambda a, b: np.sqrt(((a - b) ** 2).mean())
for test in (20252026, 20262027):
    tr, te = d[d.season < test], d[d.season == test]
    res = {}
    for name, X in [("without traits", base_X), ("with traits", base_X + bio_X)]:
        gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        gb.fit(tr[X], tr.y_fp); p = gb.predict(te[X]); res[name] = rm(te.y_fp, p)
        sp = te.assign(p=p).groupby("date").apply(lambda h: h.y_fp.corr(h.p, method="spearman"), include_groups=False).mean()
        print(f"test {test} {name:15s} RMSE {res[name]:.4f}  rank corr {sp:.4f}  (baseline {rm(te.y_fp, te.base_adj_fp):.4f})")

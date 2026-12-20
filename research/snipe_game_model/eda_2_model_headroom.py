"""EDA 2: how much a model could gain on single games: ridge and gradient boosting fit on earlier seasons, tested on later ones.

Part of the SNIPE per-game model notebook (research/snipe_game_model/index.html).
Run from the project root: python research/snipe_game_model/eda_2_model_headroom.py
"""
import sys, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
pd.set_option("display.width", 250)
from src.snipe.features import build_skater_games
df = build_skater_games()
d = df[df.base_fp.notna()].copy()
d["is_D"] = (d.pos == "D").astype(int)
X_all = [c for c in d.columns if (c.startswith(("s_", "l14_", "l30_", "g10_", "ps_", "c_", "tm_", "op_")) and d[c].dtype.kind in "fi")
         or c in ("home", "b2b", "game_no", "is_D", "base_fp", "base_adj_fp")]
X_all = [c for c in X_all if not c.endswith(("_team", "game_id"))]
simple = ["base_adj_fp", "c_fp_pg", "c_GP", "ps_fp_pg", "ps_GP", "s_GP", "s_toi_pg", "s_pp_share", "c_toi_pg"]
tests = [20252026, 20262027]
rm = lambda a, b: np.sqrt(((a - b) ** 2).mean())
for test in tests:
    tr, te = d[d.season < test], d[d.season == test]
    out = {"baseline base_adj_fp": rm(te.y_fp, te.base_adj_fp), "career in store": rm(te.y_fp, te.c_fp_pg)}
    # linear on a handful of features (NaN -> fill + indicator)
    def prep(h):
        z = h[simple].copy()
        for c in simple:
            z[c + "_na"] = z[c].isna().astype(int); z[c] = z[c].fillna(0)
        z["s_GPxbase"] = z.s_GP.clip(0, 82) * z.base_adj_fp; z["c_GPxc"] = np.log1p(z.c_GP) * z.c_fp_pg
        return z
    lr = RidgeCV(alphas=[0.1, 1, 10]).fit(prep(tr), tr.y_fp); out["ridge (9 features)"] = rm(te.y_fp, lr.predict(prep(te)))
    t = time.time()
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_leaf_nodes=31, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.15, random_state=0)
    gb.fit(tr[X_all], tr.y_fp); p = gb.predict(te[X_all]); out[f"gradient boosting ({len(X_all)} features)"] = rm(te.y_fp, p)
    print(f"test {test} (n={len(te):,}, fit on {len(tr):,}, gb {time.time()-t:.0f}s, iters {gb.n_iter_})")
    for k, v in out.items(): print(f"   {k:40s} RMSE {v:.4f}  vs baseline {v - out['baseline base_adj_fp']:+.4f}")
    te = te.assign(gb=p)
    te["gb_bin"] = pd.cut(te.s_GP, [0, 5, 10, 20, 40, 82])
    print(te.groupby("gb_bin", observed=True).apply(lambda h: pd.Series({"n": len(h), "base": rm(h.y_fp, h.base_adj_fp), "gb": rm(h.y_fp, h.gb)}), include_groups=False).round(3).to_string())
    # decision quality: rank correlation within each date (what start/sit actually uses)
    sp = te.groupby("date").apply(lambda h: pd.Series({"base": h.y_fp.corr(h.base_adj_fp, method="spearman"), "gb": h.y_fp.corr(h.gb, method="spearman")}), include_groups=False).mean()
    print("   mean within-night rank corr:", sp.round(4).to_dict())
    if test == tests[-1]:
        from sklearn.inspection import permutation_importance
        sm = te.sample(15000, random_state=0)
        pi = permutation_importance(gb, sm[X_all], sm.y_fp, n_repeats=3, random_state=0, scoring="neg_root_mean_squared_error")
        imp = pd.Series(pi.importances_mean, index=X_all).sort_values(ascending=False)
        print("   top permutation importances (RMSE increase):"); print(imp.head(20).round(4).to_string())

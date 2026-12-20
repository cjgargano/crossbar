"""EDA 1: the target, the noise ceiling, baseline errors, and which stats carry signal the baseline misses.

Part of the SNIPE per-game model notebook (research/snipe_game_model/index.html).
Run from the project root: python research/snipe_game_model/eda_1_target_baselines.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
from src.snipe.features import build_skater_games
df = build_skater_games()
y = df.y_fp
print("== target"); print(f"games {len(df):,}; mean {y.mean():.2f}; sd {y.std():.2f}; <=0 {(y<=0).mean():.1%}; ==0 {(y==0).mean():.1%}; >=5 {(y>=5).mean():.1%}; >=10 {(y>=10).mean():.1%}")
print(pd.cut(y, [-10, -0.01, 0, 1, 2, 3, 5, 8, 50]).value_counts(normalize=True).sort_index().round(3).to_string())
comp = {c: df[f"y_{c}"] * w for c, w in {"G": 3, "A": 2, "PM": .5, "PPP": 1, "HIT": .3, "BLK": .3}.items()}
print("share of FP by component:", {k: round(v.sum() / y.sum(), 3) for k, v in comp.items()})
print("variance share by component (cov with total):", {k: round(np.cov(v, y)[0, 1] / y.var(), 3) for k, v in comp.items()})

print("\n== noise ceiling: split-half reliability of FP/G within player-season (players with 40+ games)")
g = df.copy(); g["half"] = g.groupby(["player_id", "season"]).cumcount() % 2
ps = g.groupby(["player_id", "season", "half"]).y_fp.agg(["mean", "size"]).unstack()
ps = ps[(ps["size"][0] >= 20) & (ps["size"][1] >= 20)]
r = np.corrcoef(ps["mean"][0], ps["mean"][1])[0, 1]; n = ps["size"].mean(axis=1).mean() * 2
true_var = np.cov(ps["mean"][0], ps["mean"][1])[0, 1]
sub = g[g.set_index(["player_id", "season"]).index.isin(ps.index)]
print(f"player-seasons {len(ps)}; split-half r {r:.3f}; true-talent var {true_var:.3f}; per-game var {sub.y_fp.var():.3f}; "
      f"=> max explainable share {true_var / sub.y_fp.var():.1%}; best possible RMSE {np.sqrt(sub.y_fp.var() - true_var):.3f}")
for comp_name in ["G", "A", "PPP", "SOG", "HIT", "BLK", "PM", "toi_sec"]:
    m = g.groupby(["player_id", "season", "half"])[f"y_{comp_name}"].mean().unstack().loc[ps.index]
    tv = np.cov(m[0], m[1])[0, 1]; gv = sub[f"y_{comp_name}"].var()
    print(f"  {comp_name:8s} explainable share {tv / gv:6.1%}")

print("\n== baselines on single games (rows with a baseline)")
d = df[df.base_fp.notna()].copy()
cands = {"base_fp (70/20/10)": d.base_fp, "base_adj_fp (+matchup)": d.base_adj_fp, "season to date": d.s_fp_pg,
         "last 10 games": d.g10_fp_pg, "previous season": d.ps_fp_pg, "career in store": d.c_fp_pg,
         "league mean": pd.Series(d.y_fp.mean(), index=d.index)}
rm = lambda p, m: np.sqrt(((d.y_fp[m] - p[m]) ** 2).mean())
allm = pd.Series(True, index=d.index)
for name, p in cands.items():
    m = p.notna()
    print(f"  {name:25s} RMSE {rm(p, m):.4f}  (rows {m.mean():.0%})  common-rows RMSE {rm(p, m & d.ps_fp_pg.notna()):.4f}")
print("\n  RMSE by games into season (base_adj vs season-to-date vs prior season):")
d["gb"] = pd.cut(d.s_GP, [0, 5, 10, 20, 40, 82])
for b, h in d.groupby("gb", observed=True):
    f = lambda c: np.sqrt(((h.y_fp - h[c]) ** 2).mean())
    print(f"   {str(b):10s} n {len(h):6d} base_adj {f('base_adj_fp'):.3f} prior-season {np.sqrt(((h.y_fp - h.ps_fp_pg)**2)[h.ps_fp_pg.notna()].mean()):.3f}")

print("\n== residual correlations: which features carry info beyond base_adj_fp")
d["res"] = d.y_fp - d.base_adj_fp
feats = [c for c in d.columns if c[:3] in ("s_G", "s_t", "s_p", "s_S", "s_H", "s_B", "s_i", "s_C", "s_P", "s_s", "s_A", "s_o")
         or c.startswith(("l14_", "l30_", "g10_", "ps_", "c_", "tm_", "op_")) or c in ("home", "b2b", "game_no")]
rows = []
for c in feats:
    x = d[c]
    if x.dtype.kind not in "fi" or x.notna().mean() < .5: continue
    m = x.notna() & np.isfinite(x)
    rows.append((c, x[m].corr(d.res[m]), x[m].corr(d.y_fp[m]), m.mean()))
rc = pd.DataFrame(rows, columns=["feature", "corr_with_residual", "corr_with_fp", "coverage"]).set_index("feature")
rc = rc.reindex(rc.corr_with_residual.abs().sort_values(ascending=False).index)
print(rc.head(40).round(4).to_string())

"""The per-game skater model chosen for the app (SNIPE notebook, entries 2-3).

* **Per-stat models, summed:** one gradient-boosting model per scoring stat (G, A, PPP,
  SHP, GWG, +/-, HIT, BLK; Poisson loss for counts, squared error for +/-), added up
  with the league's scoring. One model for all skaters (a forward/defense split
  added nothing).
* **Lean features, no game-day information:** the player's season-to-date, last 14
  days, previous-season and all-stored-games windows, the opponent, home/away,
  back-to-back, game number, position, and the current projection. Dropped: last 30
  days, last 10 games, team, return from absence (no signal), and the opposing
  starting goalie and teammate features. Those need tonight's confirmed starter and
  lineup, which the app has no reliable feed for, and they added only ~0.001 in
  nightly ranking.
* **Smooth settings:** many small steps with large leaves. Bigger trees mostly fit luck.
* **Bias shift:** predictions are moved by the average miss over the previous period
  (out-of-sample), which fixes a ~0.02 FP/G under-prediction.

The training table comes from :func:`src.snipe.features.build_skater_games`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.puck.scoring import LEAGUE_SCORING

INCLUDE_PREFIXES = ("s_", "l14_", "ps_", "c_", "op_")
INCLUDE_COLUMNS = ("home", "b2b", "game_no", "is_D", "base_fp", "base_adj_fp")
COUNT_STATS = {"G", "A", "PPP", "SHP", "GWG", "HIT", "BLK"}   # Poisson loss; +/- uses squared error
RARE_STATS = {"SHP", "GWG"}                                   # half the boosting rounds
SETTINGS = dict(learning_rate=0.03, max_iter=450, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=1.0)


def app_features(df: pd.DataFrame) -> list[str]:
    """The model's feature columns, in a stable order."""
    return [c for c in df.columns
            if (c.startswith(INCLUDE_PREFIXES) and df[c].dtype.kind in "fi") or c in INCLUDE_COLUMNS]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns the model expects (position flag)."""
    out = df.copy()
    out["is_D"] = (out["pos"] == "D").astype(int)
    return out


@dataclass
class GameModel:
    """Fitted per-stat models plus the bias shift."""

    features: list[str]
    models: dict[str, HistGradientBoostingRegressor] = field(default_factory=dict)
    shift: float = 0.0

    @classmethod
    def fit(cls, train: pd.DataFrame, weights: dict[str, float] | None = None,
            sample_weight: pd.Series | np.ndarray | None = None) -> "GameModel":
        """Fit one model per scoring stat on completed games (rows of the training table).

        ``sample_weight`` optionally counts some games more than others (e.g. fantasy-relevant players).
        """
        weights = weights or LEAGUE_SCORING.skater
        X = app_features(train)
        model = cls(features=X)
        for stat in weights:
            kw = dict(SETTINGS)
            if stat in RARE_STATS:
                kw["max_iter"] //= 2
            loss = "poisson" if stat in COUNT_STATS else "squared_error"
            model.models[stat] = HistGradientBoostingRegressor(loss=loss, random_state=0, **kw).fit(
                train[X], train[f"y_{stat}"], sample_weight=sample_weight)
        return model

    def predict_stats(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Expected value of each stat for each row."""
        return pd.DataFrame({s: m.predict(rows[self.features]) for s, m in self.models.items()}, index=rows.index)

    def predict(self, rows: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
        """Expected fantasy points per game, bias shift included."""
        weights = weights or LEAGUE_SCORING.skater
        stats = self.predict_stats(rows)
        return sum(stats[s] * w for s, w in weights.items() if s in stats) + self.shift

    def set_shift(self, recent: pd.DataFrame) -> float:
        """Set the bias shift from games the model was NOT fit on (e.g. the weeks since the last refit)."""
        self.shift = 0.0
        if len(recent):
            self.shift = float(np.mean(recent["y_fp"] - self.predict(recent)))
        return self.shift

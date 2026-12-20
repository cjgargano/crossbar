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
* **Calibration** (entry 5): ``actual = a + b * prediction + c * rating``, fit on
  earlier out-of-sample predictions, where ``rating`` is the player's pre-game rating
  (:func:`pregame_rating`). The raw model treats good players too much like everyone
  else (top-fifth players ~0.2 FP/G low); the rating term halves that gap.
* **Rating as a feature** (entry 6): the per-stat models also see that rating, which
  closes a little more of the gap and helps ranking slightly on both scoreboards.

The training table comes from :func:`src.snipe.features.build_skater_games`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src.puck.scoring import LEAGUE_SCORING

INCLUDE_PREFIXES = ("s_", "l14_", "ps_", "c_", "op_")
INCLUDE_COLUMNS = ("home", "b2b", "game_no", "is_D", "base_fp", "base_adj_fp")
COUNT_STATS = {"G", "A", "PPP", "SHP", "GWG", "HIT", "BLK"}   # Poisson loss; +/- uses squared error
RARE_STATS = {"SHP", "GWG"}                                   # half the boosting rounds
SETTINGS = dict(learning_rate=0.03, max_iter=450, max_leaf_nodes=15, min_samples_leaf=400, l2_regularization=1.0)
EXTRA_FEATURES: tuple[str, ...] = ("rating",)  # the pre-game rating as a feature (notebook entry 6)
STAT_OVERRIDES: dict[str, dict] = {}          # per-stat settings, e.g. {"G": {"min_samples_leaf": 100}}


def app_features(df: pd.DataFrame) -> list[str]:
    """The model's feature columns, in a stable order."""
    return [c for c in df.columns
            if (c.startswith(INCLUDE_PREFIXES) and df[c].dtype.kind in "fi") or c in INCLUDE_COLUMNS]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived columns the model expects (position flag, pre-game rating)."""
    out = df.copy()
    out["is_D"] = (out["pos"] == "D").astype(int)
    out["rating"] = pregame_rating(out)
    return out


@dataclass
class GameModel:
    """Fitted per-stat models plus the bias shift."""

    features: list[str]
    models: dict[str, HistGradientBoostingRegressor] = field(default_factory=dict)
    calibration: tuple[float, float, float] = (0.0, 1.0, 0.0)   # a, b (prediction), c (rating)

    @classmethod
    def fit(cls, train: pd.DataFrame, weights: dict[str, float] | None = None,
            sample_weight: pd.Series | np.ndarray | None = None,
            extra_features: tuple[str, ...] = EXTRA_FEATURES,
            overrides: dict[str, dict] | None = None) -> "GameModel":
        """Fit one model per scoring stat on completed games (rows of the training table).

        ``sample_weight`` optionally counts some games more than others (e.g. fantasy-relevant
        players); ``extra_features`` and ``overrides`` (stat -> settings) are for experiments.
        """
        weights = weights or LEAGUE_SCORING.skater
        overrides = STAT_OVERRIDES if overrides is None else overrides
        X = app_features(train) + [c for c in extra_features if c in train]
        model = cls(features=X)
        for stat in weights:
            kw = dict(SETTINGS)
            if stat in RARE_STATS:
                kw["max_iter"] //= 2
            kw.update(overrides.get(stat, {}))
            loss = "poisson" if stat in COUNT_STATS else "squared_error"
            model.models[stat] = HistGradientBoostingRegressor(loss=loss, random_state=0, **kw).fit(
                train[X], train[f"y_{stat}"], sample_weight=sample_weight)
        return model

    def predict_stats(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Expected value of each stat for each row."""
        return pd.DataFrame({s: m.predict(rows[self.features]) for s, m in self.models.items()}, index=rows.index)

    def predict_raw(self, rows: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
        """Expected fantasy points per game from the per-stat models, before calibration."""
        weights = weights or LEAGUE_SCORING.skater
        stats = self.predict_stats(rows)
        return sum(stats[s] * w for s, w in weights.items() if s in stats)

    def predict(self, rows: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
        """Calibrated expected fantasy points per game."""
        a, b, c = self.calibration
        return a + b * self.predict_raw(rows, weights) + c * pregame_rating(rows)

    def set_calibration(self, rows: pd.DataFrame, raw: pd.Series | np.ndarray) -> tuple[float, float, float]:
        """Fit the calibration on out-of-sample predictions.

        ``raw`` must be uncalibrated predictions for ``rows`` from model(s) that were NOT
        trained on those games, e.g. a log of earlier weeks' predictions, or a walk-forward backfill.
        """
        X = np.column_stack([np.asarray(raw, dtype=float), pregame_rating(rows).to_numpy()])
        fit = LinearRegression().fit(X, rows["y_fp"].to_numpy())
        self.calibration = (float(fit.intercept_), float(fit.coef_[0]), float(fit.coef_[1]))
        return self.calibration


def pregame_rating(df: pd.DataFrame) -> pd.Series:
    """A player's rating before the game: season-to-date FP/G, blended with last season's
    (counted as 10 games) if he played 20+ games then; falls back to all stored games.

    The same rating ranks the nightly top-300 fantasy-relevant players (notebook entry 4).
    """
    s_gp, ps_gp = df["s_GP"].fillna(0), df["ps_GP"].fillna(0)
    has_prev = ps_gp >= 20
    blended = (df["s_fp_pg"].fillna(0) * s_gp + df["ps_fp_pg"].where(has_prev) * 10) / (s_gp + 10)
    return blended.where(has_prev, df["s_fp_pg"]).fillna(df["c_fp_pg"]).fillna(0.0)

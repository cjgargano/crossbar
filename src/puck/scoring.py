"""League scoring settings and fantasy-point calculations.

The league is head-to-head points: every stat is worth a fixed number of points.
Values are entered by hand for now. Once Yahoo API access is approved they can be
read from the league settings instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class LeagueScoring:
    """Points per stat for skaters and goalies.

    Keys are CROSSBAR stat codes: skaters use G, A, PM (+/-), PPP, SHP, GWG, HIT, BLK,
    SOG, PIM, FW; goalies use W, GA, SV, SO.
    """

    skater: dict[str, float] = field(default_factory=dict)
    goalie: dict[str, float] = field(default_factory=dict)

    def skater_fp(self, df: pd.DataFrame, suffix: str = "") -> pd.Series:
        """Fantasy points from skater stat columns named ``<stat><suffix>``.

        Pass per-game rate columns (``suffix="_pg"``) for FP per game, or totals
        (``suffix=""``) for total FP.
        """
        return _weighted_sum(df, self.skater, suffix)

    def goalie_fp(self, df: pd.DataFrame, suffix: str = "") -> pd.Series:
        """Fantasy points from goalie stat columns named ``<stat><suffix>``."""
        return _weighted_sum(df, self.goalie, suffix)


def _weighted_sum(df: pd.DataFrame, weights: dict[str, float], suffix: str) -> pd.Series:
    total = pd.Series(0.0, index=df.index)
    for stat, pts in weights.items():
        col = f"{stat}{suffix}"
        if col not in df.columns:
            raise KeyError(f"Scoring uses {stat!r} but column {col!r} is missing")
        total = total + df[col] * pts
    return total


# The league's current scoring (head-to-head points).
LEAGUE_SCORING = LeagueScoring(
    skater={"G": 3, "A": 2, "PM": 0.5, "PPP": 1, "SHP": 2, "GWG": 1, "HIT": 0.3, "BLK": 0.3},
    goalie={"W": 3, "GA": -1.2, "SV": 0.2, "SO": 2},
)

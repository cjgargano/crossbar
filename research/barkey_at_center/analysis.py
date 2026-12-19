"""Denver Barkey at center: the numbers behind the report.

Counts how often Barkey has lined up at center this season, from faceoffs taken in the
local game store (data/games/). A game counts as "at center" when he took at least
5 faceoffs and was one of Philadelphia's top four forwards in faceoffs that night.
Prints a game-by-game table, then season / last 60 days / last 30 days summaries.

The report page (index.html) is a hand-built snapshot of this output as of
Dec 18, 2026. Run this to check or refresh the figures:

    python research/barkey_at_center/analysis.py [--end YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.core.game_store import GameStore  # noqa: E402

PLAYER_ID = 8484142        # Denver Barkey
TEAM = "PHI"
SEASON_START = date(2026, 9, 1)
MIN_FACEOFFS, MAX_RANK = 5, 4


def game_log(end: date) -> pd.DataFrame:
    """One row per Barkey game: ice time, faceoffs, and his faceoff rank among PHI forwards."""
    sk = GameStore().skaters(SEASON_START, end)
    sk = sk[sk["game_type"] == 2]
    forwards = sk[(sk["team"] == TEAM) & (sk["pos"] != "D")].copy()
    forwards["rank"] = forwards.groupby("game_id")["FO"].rank(ascending=False, method="min")  # ties share the higher rank
    team_fo = forwards.groupby("game_id")["FO"].sum().rename("team_FO")
    mine = forwards[forwards["player_id"] == PLAYER_ID].join(team_fo, on="game_id").sort_values("date")
    df = pd.DataFrame({
        "date": pd.to_datetime(mine["date"]).dt.date, "opp": mine["opp"], "toi": mine["toi_sec"] / 60,
        "FO": mine["FO"], "FW": mine["FW"], "team_FO": mine["team_FO"], "rank": mine["rank"].astype(int),
    })
    df["at_C"] = (df["FO"] >= MIN_FACEOFFS) & (df["rank"] <= MAX_RANK)
    return df


def summary(df: pd.DataFrame, end: date) -> pd.DataFrame:
    rows = []
    for label, start in [("Season", SEASON_START), ("Last 60 days", end - timedelta(59)),
                         ("Last 30 days", end - timedelta(29))]:
        w = df[df["date"] >= start]
        c = w[w["at_C"]]
        rows.append({
            "window": label, "GP": len(w), "games_at_C": len(c), "share": len(c) / max(len(w), 1),
            "toi_at_C": c["toi"].sum(), "toi": w["toi"].sum(), "FO_per_game": w["FO"].mean(),
            "team_FO_share": w["FO"].sum() / max(w["team_FO"].sum(), 1),
            "FO_pct": w["FW"].sum() / max(w["FO"].sum(), 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 18))
    end = ap.parse_args().end
    df = game_log(end)
    pd.set_option("display.width", 200)
    print(df.round(1).to_string(index=False))
    print()
    print(summary(df, end).round(2).to_string(index=False))


if __name__ == "__main__":
    main()

"""Shared ice time between teammates for every stored game (who played with whom).

For each game, every pair of teammates and the seconds they were on the ice together
at 5-on-5 and on the power play, computed from the shift charts in the raw game
archive (see :func:`src.puck.linemates.game_together`). Saved per season in
``data/snipe/pairs/<season>.parquet`` and used for the linemate and power-play-unit
features in :mod:`src.snipe.features`.

    python -c "from src.snipe.pairs import build_all; build_all()"
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import pandas as pd

from src.core.game_store import GameStore
from src.puck.linemates import game_positions, game_together

logger = logging.getLogger(__name__)

PAIRS_DIR = Path(__file__).resolve().parents[2] / "data" / "snipe" / "pairs"


def season_pairs(store: GameStore, season: int, progress: Callable[[int, int], None] | None = None) -> pd.DataFrame:
    """Teammate pairs (player_id != mate_id) with shared 5v5 and PP seconds, for one season's regular-season games."""
    games = store.load("games", season)
    games = games[games["game_type"] == 2]
    frames = []
    for i, gid in enumerate(games["game_id"], 1):
        raw = store._load_raw(int(gid))
        if raw is None or raw[2] is None:
            continue
        box, _, shifts, _ = raw
        together = game_together(int(gid), shifts, game_positions(box))
        if together is None:
            continue
        p = together.pairs
        p = p[p["player_id"] != p["mate_id"]].copy()
        p["game_id"] = int(gid)
        frames.append(p)
        if progress and i % 200 == 0:
            progress(i, len(games))
    out = pd.concat(frames, ignore_index=True)
    out[["es_s", "pp_s"]] = out[["es_s", "pp_s"]].astype("float32")
    return out


def build_all(store: GameStore | None = None, seasons: list[int] | None = None, *, rebuild: bool = False) -> None:
    """Build (or refresh) the pairs file for each season. Past seasons are skipped once built."""
    store = store or GameStore()
    seasons = seasons or store.seasons()
    PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    current = max(store.seasons())
    for s in seasons:
        path = PAIRS_DIR / f"{s}.parquet"
        if path.exists() and not rebuild and s != current:
            continue
        df = season_pairs(store, s, progress=lambda i, n, s=s: print(f"  {s}: {i}/{n} games", flush=True))
        df.to_parquet(path, index=False)
        print(f"{s}: {df['game_id'].nunique()} games, {len(df):,} pairs", flush=True)


def load_pairs(seasons: list[int]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(PAIRS_DIR / f"{s}.parquet") for s in seasons], ignore_index=True)

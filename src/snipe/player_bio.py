"""Player profiles: birth date, draft position, size and career history by league.

The game store only covers stored seasons. This adds what's needed for age, years in
the league and draft-pedigree features, from each player's public NHL profile page
(``/v1/player/<id>/landing`` on api-web.nhle.com):

* ``bio.parquet`` - one row per player: birth date, position, shoots, height, weight,
  birth country, draft year / round / overall pick / team (missing = undrafted).
* ``career.parquet`` - one row per player, season, league and team: regular-season
  and playoff games, goals, assists and points, everywhere he has played (junior,
  college, AHL, Europe, NHL), so NHL seasons before the store starts and pre-NHL
  scoring are available too.

Raw profiles are archived gzipped in ``data/players/raw/`` so the tables can be
rebuilt without downloading again. Profiles change slowly (a new season line, a
trade), so a refresh only needs to re-fetch players who appear in new games.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import WEB_BASE, NHLClient

logger = logging.getLogger(__name__)

PLAYERS_DIR = Path(__file__).resolve().parents[2] / "data" / "players"


def _text(v: Any) -> Any:
    """NHL feeds wrap many strings as {"default": ...}."""
    return v.get("default") if isinstance(v, dict) else v


def parse_profile(d: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Turn one landing response into a bio row and career rows."""
    draft = d.get("draftDetails") or {}
    bio = {
        "player_id": d.get("playerId"),
        "name": f'{_text(d.get("firstName"))} {_text(d.get("lastName"))}',
        "pos": d.get("position"),
        "shoots": d.get("shootsCatches"),
        "birth_date": pd.to_datetime(d.get("birthDate"), errors="coerce"),
        "birth_country": d.get("birthCountry"),
        "height_in": d.get("heightInInches"),
        "weight_lb": d.get("weightInPounds"),
        "draft_year": draft.get("year"),
        "draft_round": draft.get("round"),
        "draft_overall": draft.get("overallPick"),
        "draft_team": draft.get("teamAbbrev"),
    }
    career = [{
        "player_id": d.get("playerId"),
        "season": s.get("season"),
        "game_type": s.get("gameTypeId"),
        "league": s.get("leagueAbbrev"),
        "team": _text(s.get("teamName")),
        "sequence": s.get("sequence"),
        "GP": s.get("gamesPlayed"),
        "G": s.get("goals"),
        "A": s.get("assists"),
        "P": s.get("points"),
    } for s in d.get("seasonTotals", [])]
    return bio, career


class PlayerProfiles:
    """Download, archive and load player profiles."""

    def __init__(self, root: Path = PLAYERS_DIR, client: NHLClient | None = None) -> None:
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.client = client

    def _raw_path(self, player_id: int) -> Path:
        return self.raw / f"{player_id}.json.gz"

    def have(self) -> set[int]:
        return {int(p.name.split(".")[0]) for p in self.raw.glob("*.json.gz")} if self.raw.exists() else set()

    def fetch(self, player_ids: list[int], *, refresh: bool = False,
              progress: Callable[[int, int], None] | None = None) -> int:
        """Download profiles not yet archived (or all, with ``refresh``). Returns the number fetched."""
        self.raw.mkdir(parents=True, exist_ok=True)
        client = self.client or NHLClient()
        todo = [p for p in player_ids if refresh or not self._raw_path(p).exists()]
        for i, pid in enumerate(todo, 1):
            try:
                data = client._get_json(f"{WEB_BASE}/player/{pid}/landing", refresh=refresh)
            except RuntimeError as exc:
                logger.warning("Profile %s failed: %s", pid, exc)
                continue
            with gzip.open(self._raw_path(pid), "wt", encoding="utf-8") as f:
                json.dump(data, f)
            if progress:
                progress(i, len(todo))
        return len(todo)

    def build(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Parse every archived profile into bio.parquet and career.parquet."""
        bios, careers = [], []
        for path in sorted(self.raw.glob("*.json.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as f:
                bio, career = parse_profile(json.load(f))
            bios.append(bio)
            careers.extend(career)
        bio_df = pd.DataFrame(bios)
        career_df = pd.DataFrame(careers)
        for col in ("draft_year", "draft_round", "draft_overall", "height_in", "weight_lb"):
            bio_df[col] = pd.to_numeric(bio_df[col], errors="coerce").astype("Int64")
        bio_df.to_parquet(self.root / "bio.parquet", index=False)
        career_df.to_parquet(self.root / "career.parquet", index=False)
        return bio_df, career_df

    def bio(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "bio.parquet")

    def career(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "career.parquet")


def store_player_ids(store: GameStore | None = None) -> list[int]:
    """Every skater and goalie who appears in the local game store."""
    store = store or GameStore()
    ids: set[int] = set()
    for season in store.seasons():
        for table in ("skaters", "goalies"):
            ids |= set(store.load(table, season)["player_id"].astype(int))
    return sorted(ids)

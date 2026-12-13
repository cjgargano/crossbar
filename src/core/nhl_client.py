"""Client for the NHL's public web and stats APIs (no authentication required).

Two services are used:

* ``api-web.nhle.com/v1``: schedules, rosters, standings.
* ``api.nhle.com/stats/rest/en``: bulk stat "reports" that total any date range for
  every player in one paged query. This is what makes rolling form windows
  (last 7/14/30 days) cheap to compute.

Both APIs are public but undocumented, so field names can change between seasons.
Responses are cached under ``data/cache/nhl/``.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import requests

from src.core.cache import ResponseCache

logger = logging.getLogger(__name__)

WEB_BASE = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
PAGE_SIZE = 100  # the stats API caps every page at 100 rows

REGULAR_SEASON = 2
PLAYOFFS = 3

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "nhl"

TTL_SCHEDULE = 3600.0
TTL_ROSTER = 12 * 3600.0
TTL_STATS = 6 * 3600.0

RETRY_STATUSES = {429, 500, 502, 503, 504}

Entity = Literal["skater", "goalie"]


def season_id_for(day: date) -> int:
    """NHL season ID containing ``day``, e.g. 2026-12-13 -> 20262027."""
    start_year = day.year if day.month >= 7 else day.year - 1
    return start_year * 10000 + start_year + 1


class NHLClient:
    """Cached, throttled access to the NHL public APIs."""

    def __init__(
        self,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        *,
        use_cache: bool = True,
        min_request_interval: float = 0.2,
        timeout: float = 20.0,
        retries: int = 3,
    ) -> None:
        """
        Args:
            cache_dir: Where cached responses are stored.
            use_cache: Disable to always hit the live API.
            min_request_interval: Minimum seconds between live requests.
            timeout: Per-request timeout in seconds.
            retries: Attempts per request on network errors / 429 / 5xx.
        """
        self.cache = ResponseCache(cache_dir) if use_cache else None
        self.min_request_interval = min_request_interval
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "crossbar/0.1 (personal project)"
        self._last_request_at = 0.0

    # ------------------------------------------------------------------ plumbing

    def _throttle(self) -> None:
        wait = self.min_request_interval - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    def _get_json(self, url: str, params: dict[str, Any] | None = None, *,
                  ttl: float | None = TTL_STATS, refresh: bool = False) -> Any:
        """GET a JSON endpoint with caching, throttling and retry/backoff."""
        key = ResponseCache.make_key("nhl", url, params or {})
        if self.cache and not refresh:
            cached = self.cache.get(key, ttl=ttl)
            if not ResponseCache.is_miss(cached):
                return cached

        last_exc: Exception | None = None
        for attempt in range(self.retries):
            self._throttle()
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
            else:
                if resp.status_code not in RETRY_STATUSES:
                    resp.raise_for_status()
                    data = resp.json()
                    if self.cache:
                        self.cache.set(key, data)
                    return data
                last_exc = requests.HTTPError(f"HTTP {resp.status_code} for {resp.url}")
            logger.warning("NHL API retry %d/%d for %s: %s", attempt + 1, self.retries, url, last_exc)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"NHL API request failed after {self.retries} attempts: {url}") from last_exc

    @staticmethod
    def _stats_ttl(end: date) -> float | None:
        """Windows that ended a few days ago are effectively final; cache them forever."""
        return None if end <= date.today() - timedelta(days=3) else TTL_STATS

    # ------------------------------------------------------------------ schedule

    def schedule_week(self, day: date, *, refresh: bool = False) -> dict[str, Any]:
        """Raw schedule response for the 7-day block starting at ``day``."""
        return self._get_json(f"{WEB_BASE}/schedule/{day.isoformat()}", ttl=TTL_SCHEDULE, refresh=refresh)

    def season_dates(self, day: date) -> tuple[date, date]:
        """Regular-season (start, end) dates for the season containing ``day``."""
        week = self.schedule_week(day)
        return (date.fromisoformat(week["regularSeasonStartDate"]),
                date.fromisoformat(week["regularSeasonEndDate"]))

    def schedule(self, start: date, end: date, *,
                 game_types: tuple[int, ...] = (REGULAR_SEASON,)) -> pd.DataFrame:
        """All games between ``start`` and ``end`` inclusive (dates are US/Eastern game dates).

        Returns:
            One row per game: game_id, date, game_type, state, away, home, away_id,
            home_id, away_score, home_score (blank until played), start_utc. ``state`` is
            e.g. FUT/PRE/LIVE/CRIT/FINAL/OFF.
        """
        cols = ["game_id", "date", "game_type", "state", "away", "home", "away_id", "home_id",
                "away_score", "home_score", "start_utc"]
        rows: list[dict[str, Any]] = []
        cursor = start
        while cursor <= end:
            days = self.schedule_week(cursor).get("gameWeek", [])
            if not days:
                break
            for day in days:
                d = date.fromisoformat(day["date"])
                if not start <= d <= end:
                    continue
                for g in day.get("games", []):
                    if game_types and g.get("gameType") not in game_types:
                        continue
                    rows.append({
                        "game_id": g["id"],
                        "date": d,
                        "game_type": g.get("gameType"),
                        "state": g.get("gameState"),
                        "away": g["awayTeam"]["abbrev"],
                        "home": g["homeTeam"]["abbrev"],
                        "away_id": g["awayTeam"]["id"],
                        "home_id": g["homeTeam"]["id"],
                        "away_score": g["awayTeam"].get("score"),
                        "home_score": g["homeTeam"].get("score"),
                        "start_utc": g.get("startTimeUTC"),
                    })
            cursor = max(date.fromisoformat(days[-1]["date"]), cursor) + timedelta(days=1)
        return pd.DataFrame(rows, columns=cols)

    # ------------------------------------------------------------------ teams & rosters

    def team_abbrevs(self) -> list[str]:
        """Abbreviations of all current NHL teams."""
        data = self._get_json(f"{WEB_BASE}/standings/now", ttl=TTL_SCHEDULE)
        return sorted(t["teamAbbrev"]["default"] for t in data["standings"])

    def roster(self, team: str) -> pd.DataFrame:
        """Current roster for one team: player_id, name, team, position (C/L/R/D/G)."""
        data = self._get_json(f"{WEB_BASE}/roster/{team}/current", ttl=TTL_ROSTER)
        rows = [
            {
                "player_id": p["id"],
                "name": f'{p["firstName"]["default"]} {p["lastName"]["default"]}',
                "team": team,
                "position": p.get("positionCode"),
            }
            for group in ("forwards", "defensemen", "goalies")
            for p in data.get(group, [])
        ]
        return pd.DataFrame(rows, columns=["player_id", "name", "team", "position"])

    def rosters(self) -> pd.DataFrame:
        """Current rosters for every team (one row per player, keyed by ``player_id``)."""
        frames = [self.roster(t) for t in self.team_abbrevs()]
        return pd.concat(frames, ignore_index=True).drop_duplicates("player_id", keep="last")

    # ------------------------------------------------------------------ stats reports

    def team_season_summary(self, season_id: int, *, game_type: int = REGULAR_SEASON) -> pd.DataFrame:
        """Season-to-date team summary (one row per team, with ``teamId``).

        Note: date-range (aggregated) team queries omit team IDs, so team context is
        season-level rather than windowed.
        """
        data = self._get_json(
            f"{STATS_BASE}/team/summary",
            {"isAggregate": "false", "isGame": "false", "limit": PAGE_SIZE,
             "cayenneExp": f"seasonId={season_id} and gameTypeId={game_type}"},
            ttl=TTL_STATS,
        )
        return pd.DataFrame(data.get("data", []))

    def stats_report(self, entity: Entity, report: str, start: date, end: date, *,
                     game_type: int = REGULAR_SEASON, refresh: bool = False) -> pd.DataFrame:
        """Totals for every skater/goalie/team over a date range, from one stats report.

        Args:
            entity: ``"skater"`` or ``"goalie"`` (team rows from this query lack IDs;
                use :meth:`team_season_summary` for teams).
            report: Report name, e.g. ``"summary"``, ``"realtime"``, ``"faceoffwins"``,
                ``"powerplay"`` (skaters) or ``"summary"`` (goalies/teams).
            start: First game date (inclusive).
            end: Last game date (inclusive).
            game_type: 2 = regular season, 3 = playoffs.

        Returns:
            One row per player (or team) with the report's raw columns.
        """
        if end < start:
            return pd.DataFrame()
        url = f"{STATS_BASE}/{entity}/{report}"
        base = {
            "isAggregate": "true",
            "isGame": "true",
            # A stable sort on a unique key keeps paging from skipping/duplicating rows.
            "sort": json.dumps([{"property": "playerId", "direction": "ASC"}]),
            "limit": PAGE_SIZE,
            "cayenneExp": (f'gameDate>="{start.isoformat()}" and gameDate<="{end.isoformat()}" '
                           f"and gameTypeId={game_type}"),
        }
        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            page = self._get_json(url, {**base, "start": offset}, ttl=self._stats_ttl(end), refresh=refresh)
            data = page.get("data", [])
            rows.extend(data)
            offset += PAGE_SIZE
            if not data or offset >= page.get("total", 0):
                break
        return pd.DataFrame(rows)

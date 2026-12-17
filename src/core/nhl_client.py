"""Client for the NHL's public web and stats APIs (no authentication required).

Three sources are used:

* ``api-web.nhle.com/v1``: schedules, rosters, standings, and per-game boxscores and
  play-by-play (the raw material for the local game store, src/core/game_store.py).
* ``api.nhle.com/stats/rest/en``: per-game shift charts. (Its stat "reports" stopped
  answering filtered queries in December 2026, which is why CROSSBAR now totals
  per-game data itself.)
* ``www.nhl.com/scores/htmlreports``: printable game reports, used for shifts when the
  shift-chart API has no data for a game.

The APIs are public but undocumented, so field names can change between seasons.
Responses are cached under ``data/cache/nhl/`` (the game store bypasses this cache so
raw game feeds aren't kept).
"""

from __future__ import annotations

import logging
import re
import time
from datetime import date, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.core.cache import ResponseCache

logger = logging.getLogger(__name__)

WEB_BASE = "https://api-web.nhle.com/v1"
STATS_BASE = "https://api.nhle.com/stats/rest/en"
REPORT_BASE = "https://www.nhl.com/scores/htmlreports"  # printable game reports (HTML)
SHIFT_COLUMNS = ["player_id", "name", "team", "period", "start_s", "end_s"]

REGULAR_SEASON = 2
PLAYOFFS = 3

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "nhl"

TTL_SCHEDULE = 3600.0
TTL_ROSTER = 12 * 3600.0
TTL_STATS = 6 * 3600.0

RETRY_STATUSES = {429, 500, 502, 503, 504}

class _CellCollector(HTMLParser):
    """Collects the text of every innermost <td>, flagging player-heading cells."""

    def __init__(self) -> None:
        super().__init__()
        self.cells: list[tuple[bool, str]] = []
        self._stack: list[tuple[bool, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "td":
            self._stack.append(("playerHeading" in (dict(attrs).get("class") or ""), []))

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._stack:
            heading, parts = self._stack.pop()
            self.cells.append((heading, " ".join("".join(parts).split())))

    def handle_data(self, data: str) -> None:
        if self._stack:
            self._stack[-1][1].append(data)


_CLOCK = re.compile(r"(\d+):(\d\d)\s*/")
_HEADING = re.compile(r"(\d+)\s+(.+)")


def parse_toi_report(html: str) -> pd.DataFrame:
    """Shifts from one team's NHL HTML time-on-ice report (TH/TV ...HTM).

    Returns:
        One row per shift: number (sweater), name, period, start_s, end_s, with times in
        seconds since the opening faceoff (each period counted as 20 minutes).
    """
    parser = _CellCollector()
    parser.feed(html)
    cells = parser.cells
    rows: list[dict[str, Any]] = []
    number, name = None, ""
    i = 0
    while i < len(cells):
        heading, text = cells[i]
        if heading and (m := _HEADING.fullmatch(text)):
            number = int(m.group(1))
            last, _, first = m.group(2).partition(",")
            name = f"{first.strip().title()} {last.strip().title()}".strip()
            i += 1
            continue
        # A shift row: Shift #, Per, Start (elapsed / game), End (elapsed / game), Duration, Event.
        if number is not None and text.isdigit() and i + 3 < len(cells):
            period = cells[i + 1][1]
            start, end = _CLOCK.match(cells[i + 2][1]), _CLOCK.match(cells[i + 3][1])
            if (period.isdigit() or period == "OT") and start and end:
                p = 4 if period == "OT" else int(period)
                s = (p - 1) * 1200 + int(start.group(1)) * 60 + int(start.group(2))
                e = (p - 1) * 1200 + int(end.group(1)) * 60 + int(end.group(2))
                if e > s:
                    rows.append({"number": number, "name": name, "period": p, "start_s": s, "end_s": e})
                i += 4
                continue
        i += 1
    return pd.DataFrame(rows, columns=["number", "name", "period", "start_s", "end_s"])


def fix_double_encoding(text: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 ('SlafkovskÃ½' -> 'Slafkovský').

    The shift-chart API sends accented names this way. Text that isn't affected is
    returned unchanged.
    """
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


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
                  ttl: float | None = TTL_STATS, refresh: bool = False, as_text: bool = False) -> Any:
        """GET a JSON endpoint (or, with ``as_text``, a page's text) with caching, throttling and retry/backoff."""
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
                    data = resp.text if as_text else resp.json()
                    if self.cache:
                        self.cache.set(key, data)
                    return data
                last_exc = requests.HTTPError(f"HTTP {resp.status_code} for {resp.url}")
            logger.warning("NHL API retry %d/%d for %s: %s", attempt + 1, self.retries, url, last_exc)
            time.sleep(2 ** attempt)
        raise RuntimeError(f"NHL API request failed after {self.retries} attempts: {url}") from last_exc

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

    # ------------------------------------------------------------------ games

    @staticmethod
    def _game_ttl(game_date: date | None) -> float | None:
        """Game data a couple of days old is final; newer data may still be filling in."""
        if game_date is not None and game_date <= date.today() - timedelta(days=2):
            return None
        return TTL_STATS

    def boxscore(self, game_id: int, game_date: date | None = None) -> dict[str, Any]:
        """Raw boxscore for one game (includes each player's position in that game)."""
        return self._get_json(f"{WEB_BASE}/gamecenter/{game_id}/boxscore", ttl=self._game_ttl(game_date))

    def play_by_play(self, game_id: int, game_date: date | None = None) -> dict[str, Any]:
        """Raw play-by-play for one game: every event (goals with assists and the skaters on
        the ice, faceoffs, hits, penalties ...) plus full player names in ``rosterSpots``."""
        return self._get_json(f"{WEB_BASE}/gamecenter/{game_id}/play-by-play", ttl=self._game_ttl(game_date))

    def club_stats(self, team: str, season_id: int, game_type: int = REGULAR_SEASON) -> dict[str, Any]:
        """A team's season totals per player (skaters and goalies). Used to check the game store."""
        return self._get_json(f"{WEB_BASE}/club-stats/{team}/{season_id}/{game_type}", ttl=TTL_STATS)

    def shift_chart(self, game_id: int, game_date: date | None = None) -> pd.DataFrame:
        """Every player shift in one game.

        Returns:
            One row per shift: player_id, name, team, period, start_s, end_s, where
            start_s/end_s are seconds since the opening faceoff (each period counted as
            20 minutes, so overtime starts at 3600).
        """
        data = self._get_json(f"{STATS_BASE}/shiftcharts", {"cayenneExp": f"gameId={game_id}"},
                              ttl=self._game_ttl(game_date))

        def seconds(clock: str | None) -> int | None:
            if not clock or ":" not in clock:
                return None
            minutes, secs = clock.split(":")
            return int(minutes) * 60 + int(secs)

        rows = []
        for s in data.get("data", []):
            if s.get("typeCode") != 517:  # 517 = shift; 505 = goal event
                continue
            start, end = seconds(s.get("startTime")), seconds(s.get("endTime"))
            if start is None or end is None or end <= start:
                continue
            offset = (int(s["period"]) - 1) * 1200
            rows.append({
                "player_id": s["playerId"],
                "name": fix_double_encoding(f'{s.get("firstName", "")} {s.get("lastName", "")}'.strip()),
                "team": s.get("teamAbbrev"),
                "period": int(s["period"]),
                "start_s": offset + start,
                "end_s": offset + end,
            })
        return pd.DataFrame(rows, columns=SHIFT_COLUMNS)

    def shift_report(self, game_id: int, game_date: date | None = None) -> pd.DataFrame:
        """Every player shift in one game, from the NHL's HTML time-on-ice reports.

        The shift-chart API has no data for some games; the printable reports on
        nhl.com (one per team) usually do. Players are listed by sweater number, which
        is matched to player IDs through the game's boxscore. Same columns as
        :meth:`shift_chart`.
        """
        box = self.boxscore(game_id, game_date)
        season = box.get("season") or season_id_for(game_date or date.today())
        stats = box.get("playerByGameStats", {})
        frames = []
        for side, prefix in (("homeTeam", "TH"), ("awayTeam", "TV")):
            team = box.get(side, {}).get("abbrev")
            by_number = {int(p["sweaterNumber"]): int(p["playerId"])
                         for group in ("forwards", "defense", "goalies")
                         for p in stats.get(side, {}).get(group, []) if p.get("sweaterNumber") is not None}
            url = f"{REPORT_BASE}/{season}/{prefix}{str(game_id)[4:]}.HTM"
            html = self._get_json(url, ttl=self._game_ttl(game_date), as_text=True)
            df = parse_toi_report(html)
            df["player_id"] = df.pop("number").map(by_number)
            frames.append(df.dropna(subset=["player_id"]).assign(team=team))
        out = pd.concat(frames, ignore_index=True)
        out["player_id"] = out["player_id"].astype(int)
        return out[SHIFT_COLUMNS]

    def game_shifts(self, game_id: int, game_date: date | None = None) -> pd.DataFrame:
        """Shifts for one game: the shift-chart API, or the HTML reports when the API has none."""
        shifts = self.shift_chart(game_id, game_date)
        if shifts.empty:
            shifts = self.shift_report(game_id, game_date)
        return shifts

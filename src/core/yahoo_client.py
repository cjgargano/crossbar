"""Yahoo Fantasy Sports connection for CROSSBAR.

Wraps :class:`yfpy.query.YahooFantasySportsQuery` with:

* configuration loaded from ``.env`` (never hardcoded credentials),
* the OAuth 2.0 handshake on first run, with the resulting token persisted back to
  ``.env`` as ``YAHOO_ACCESS_TOKEN_JSON`` so later runs refresh silently,
* request throttling plus yfpy's retry/backoff to stay under Yahoo's rate limits,
* an on-disk response cache in ``data/cache/``.

Typical use::

    from src.core.yahoo_client import YahooClient

    client = YahooClient()
    settings = client.league_settings()
    roster = client.team_roster(team_id=3, date="2026-12-13")
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from datetime import date as Date
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from yfpy.query import YahooFantasySportsQuery

from src.core.cache import ResponseCache

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# Cache lifetimes (seconds). Settings barely change; rosters/scoreboards change daily.
TTL_STATIC: float | None = None
TTL_SLOW = 24 * 3600.0
TTL_LIVE = 15 * 60.0


class YahooConfigError(RuntimeError):
    """Raised when required Yahoo settings are missing from the environment."""


@dataclass(frozen=True)
class YahooSettings:
    """Connection settings for one Yahoo Fantasy league.

    Attributes:
        consumer_key: Yahoo developer app Client ID.
        consumer_secret: Yahoo developer app Client Secret.
        league_id: Numeric league ID (``None`` is allowed for discovery calls only).
        game_code: Yahoo game code; ``"nhl"`` for fantasy hockey.
        game_id: Specific season's game ID; ``None`` means the current season.
    """

    consumer_key: str
    consumer_secret: str
    league_id: str | None = None
    game_code: str = "nhl"
    game_id: int | None = None

    @classmethod
    def from_env(cls, env_file: Path = ENV_FILE, *, require_league: bool = True) -> YahooSettings:
        """Load settings from ``.env`` (and the process environment).

        Args:
            env_file: Path to the ``.env`` file.
            require_league: Raise if ``YAHOO_LEAGUE_ID`` is not set.

        Raises:
            YahooConfigError: If required values are missing.
        """
        load_dotenv(env_file, override=False)

        key = os.getenv("YAHOO_CONSUMER_KEY", "").strip()
        secret = os.getenv("YAHOO_CONSUMER_SECRET", "").strip()
        league_id = os.getenv("YAHOO_LEAGUE_ID", "").strip() or None
        game_code = os.getenv("YAHOO_GAME_CODE", "nhl").strip() or "nhl"
        game_id_raw = os.getenv("YAHOO_GAME_ID", "").strip()

        missing = [name for name, val in
                   (("YAHOO_CONSUMER_KEY", key), ("YAHOO_CONSUMER_SECRET", secret)) if not val]
        if require_league and not league_id:
            missing.append("YAHOO_LEAGUE_ID")
        if missing:
            raise YahooConfigError(
                f"Missing {', '.join(missing)} in {env_file}. Copy .env.example to .env and fill it in."
            )

        return cls(
            consumer_key=key,
            consumer_secret=secret,
            league_id=league_id,
            game_code=game_code,
            game_id=int(game_id_raw) if game_id_raw else None,
        )


def has_saved_token() -> bool:
    """True if a Yahoo OAuth token is already present in the environment / ``.env``."""
    return bool(os.getenv("YAHOO_ACCESS_TOKEN_JSON") or os.getenv("YAHOO_REFRESH_TOKEN"))


class YahooClient:
    """Rate-limit-aware, caching wrapper around yfpy for a single league."""

    def __init__(
        self,
        settings: YahooSettings | None = None,
        *,
        cache_dir: Path = DEFAULT_CACHE_DIR,
        use_cache: bool = True,
        min_request_interval: float = 1.0,
        retries: int = 3,
        backoff: int = 2,
        env_file: Path = ENV_FILE,
    ) -> None:
        """
        Args:
            settings: Connection settings; loaded from ``.env`` when omitted.
            cache_dir: Where cached responses are stored.
            use_cache: Disable to always hit the live API.
            min_request_interval: Minimum seconds between live API calls.
            retries: yfpy retry count for failed requests.
            backoff: yfpy backoff multiplier between retries.
            env_file: ``.env`` path used to load settings and persist the OAuth token.
        """
        self.env_file = env_file
        self.settings = settings or YahooSettings.from_env(env_file)
        self.cache = ResponseCache(cache_dir) if use_cache else None
        self.min_request_interval = min_request_interval
        self._retries = retries
        self._backoff = backoff
        self._query: YahooFantasySportsQuery | None = None
        self._last_request_at = 0.0

    # ------------------------------------------------------------------ connection

    @property
    def query(self) -> YahooFantasySportsQuery:
        """The underlying yfpy query object, authenticating lazily on first access."""
        if self._query is None:
            self._query = self.connect()
        return self._query

    def connect(self) -> YahooFantasySportsQuery:
        """Authenticate with Yahoo, running the browser OAuth handshake if no token is saved.

        On a first-time handshake yfpy opens a browser and prompts for the verification
        code on stdin; the resulting token is written to ``.env`` as
        ``YAHOO_ACCESS_TOKEN_JSON`` so subsequent runs refresh without user interaction.
        """
        load_dotenv(self.env_file, override=False)
        first_time = not has_saved_token()
        if first_time:
            logger.info("No saved Yahoo token found; starting OAuth handshake.")

        # A saved YAHOO_ACCESS_TOKEN_JSON already carries the key/secret; passing them too
        # only triggers a yfpy override warning.
        query = YahooFantasySportsQuery(
            league_id=self.settings.league_id or "",
            game_code=self.settings.game_code,
            game_id=self.settings.game_id,
            yahoo_consumer_key=self.settings.consumer_key if first_time else None,
            yahoo_consumer_secret=self.settings.consumer_secret if first_time else None,
            env_var_fallback=True,
            retries=self._retries,
            backoff=self._backoff,
        )

        if first_time:
            self.save_token(query)
        return query

    def save_token(self, query: YahooFantasySportsQuery | None = None) -> None:
        """Persist the current OAuth token to ``.env`` as ``YAHOO_ACCESS_TOKEN_JSON``."""
        q = query or self.query
        q.save_access_token_data_to_env_file(
            self.env_file.parent, env_file_name=self.env_file.name, save_json_to_var_only=True
        )
        logger.info("Saved Yahoo OAuth token to %s", self.env_file)

    # ------------------------------------------------------------------ plumbing

    def _throttle(self) -> None:
        wait = self.min_request_interval - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    def _call(self, method: str, *args: Any, ttl: float | None = TTL_LIVE,
              refresh: bool = False, **kwargs: Any) -> Any:
        """Call a yfpy query method by name, serving from cache when fresh.

        Args:
            method: Name of a ``YahooFantasySportsQuery`` method, e.g. ``"get_league_settings"``.
            ttl: Cache lifetime in seconds (``None`` = never expires).
            refresh: Bypass the cache and fetch live data.
        """
        key = ResponseCache.make_key(
            method, self.settings.game_code, self.settings.game_id, self.settings.league_id,
            *args, **kwargs,
        )
        if self.cache and not refresh:
            cached = self.cache.get(key, ttl=ttl)
            if not ResponseCache.is_miss(cached):
                return cached

        # yfpy query methods first; then raw-query helpers defined on this class (``_raw_*``).
        fn: Callable[..., Any] = getattr(self.query, method, None) or getattr(self, method)
        self._throttle()
        result = fn(*args, **kwargs)

        if self.cache:
            self.cache.set(key, result)
        return result

    # ------------------------------------------------------------------ discovery

    def current_game(self, **kw: Any) -> Any:
        """Metadata for the current season of ``game_code`` (includes ``game_key``/``game_id``)."""
        return self._call("get_current_game_metadata", ttl=TTL_SLOW, **kw)

    def user_leagues(self, game_key: int | str | None = None, **kw: Any) -> list[Any]:
        """Leagues the logged-in user belongs to for a game (defaults to the current season)."""
        if game_key is None:
            game_key = self.current_game().game_key
        return self._call("get_user_leagues_by_game_key", game_key, ttl=TTL_SLOW, **kw)

    def user_teams(self, **kw: Any) -> list[Any]:
        """All of the logged-in user's teams across games/seasons."""
        return self._call("get_user_teams", ttl=TTL_SLOW, **kw)

    # ------------------------------------------------------------------ league

    def league_metadata(self, **kw: Any) -> Any:
        """League metadata (name, current week, season, etc.)."""
        return self._call("get_league_metadata", ttl=TTL_LIVE, **kw)

    def league_settings(self, **kw: Any) -> Any:
        """Scoring categories, roster positions, and league rules."""
        return self._call("get_league_settings", ttl=TTL_SLOW, **kw)

    def league_teams(self, **kw: Any) -> list[Any]:
        """All teams in the league."""
        return self._call("get_league_teams", ttl=TTL_SLOW, **kw)

    def league_standings(self, **kw: Any) -> Any:
        """Current league standings."""
        return self._call("get_league_standings", ttl=TTL_LIVE, **kw)

    def scoreboard(self, week: int, **kw: Any) -> Any:
        """Matchups and category totals for a given week."""
        return self._call("get_league_scoreboard_by_week", week, ttl=TTL_LIVE, **kw)

    def draft_results(self, **kw: Any) -> list[Any]:
        """Draft picks for the league (static once the draft is complete)."""
        return self._call("get_league_draft_results", ttl=TTL_STATIC, **kw)

    def transactions(self, **kw: Any) -> list[Any]:
        """League transactions (adds, drops, trades)."""
        return self._call("get_league_transactions", ttl=TTL_LIVE, **kw)

    def league_players(self, status: str = "FA", start: int = 0, count: int = 25, sort: str = "AR",
                       position: str | None = None, ttl: float | None = TTL_LIVE, **kw: Any) -> list[Any]:
        """One page of league players by availability: ``status`` "A" (available: free agents and
        waivers), "FA", "W" (on waivers) or "T" (taken), optionally at one ``position``, sorted by
        Yahoo's ``sort`` ("AR" = actual rank this season). Each player carries ``ownership``
        (incl. ``waiver_date`` for players on waivers)."""
        return self._call("_raw_league_players", status, start, count, sort, position or "", ttl=ttl, **kw)

    def search_players(self, name: str, **kw: Any) -> list[Any]:
        """League players whose name matches ``name`` (Yahoo's player search)."""
        return self._call("_raw_search_players", name, ttl=TTL_SLOW, **kw)

    def _raw_search_players(self, name: str) -> list[Any]:
        from urllib.parse import quote
        return self._players_url(f"search={quote(name)}/ownership")

    def _players_url(self, params: str) -> list[Any]:
        key = self.query.get_league_key()
        url = f"https://fantasysports.yahooapis.com/fantasy/v2/league/{key}/players;{params}"
        result = self.query.query(url, ["league", "players"])
        items = result.get("player", result) if isinstance(result, dict) else result
        if not isinstance(items, list):
            items = [items] if items else []
        return [i.get("player", i) if isinstance(i, dict) else i for i in items]

    def _raw_league_players(self, status: str, start: int, count: int, sort: str, position: str = "") -> list[Any]:
        pos = f"position={position};" if position else ""
        return self._players_url(f"status={status};{pos}sort={sort};start={start};count={count}/ownership")

    # ------------------------------------------------------------------ team

    def team_roster(self, team_id: int | str, date: str | Date | None = None, **kw: Any) -> list[Any]:
        """Roster with player info for a team on a given date (defaults to today).

        A past date's lineup is locked, so it is cached for good; today's and future
        rosters can still change and use the short live lifetime.
        """
        chosen = (date or Date.today())
        if isinstance(chosen, str):
            chosen = Date.fromisoformat(chosen)
        ttl = TTL_STATIC if chosen < Date.today() else TTL_LIVE
        return self._call("get_team_roster_player_info_by_date", team_id, chosen.isoformat(),
                          ttl=ttl, **kw)

    def team_stats_by_week(self, team_id: int | str, week: int, **kw: Any) -> Any:
        """A team's category stats for a given week."""
        return self._call("get_team_stats_by_week", team_id, week, ttl=TTL_LIVE, **kw)

    def team_matchups(self, team_id: int | str, **kw: Any) -> list[Any]:
        """All of a team's matchups this season."""
        return self._call("get_team_matchups", team_id, ttl=TTL_LIVE, **kw)

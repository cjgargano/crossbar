"""Local store of per-game NHL stats: one row per player (and per team) per game.

Since December 2026 the NHL's stats API no longer answers filtered queries (by date,
season, game or player), so CROSSBAR downloads each completed game once and does its
own totals. Three public feeds per game:

* **boxscore**: each player's line (goals, assists, +/-, hits, blocks, shots, PIM,
  ice time, shifts) and goalie saves / shots / goals against.
* **play-by-play**: every goal with its scorer, assists and the skaters on the ice
  (power-play and shorthanded points, game-winning goals), faceoffs (winner and loser),
  every shot attempt with its location (see :mod:`src.core.shots`), and full player names.
* **shift charts**: who was on the ice each second, for power-play and 5-on-5 time,
  power-play share, power-play opportunities and on-ice shot attempts (Corsi, Fenwick).

Files live in ``data/games/<season>/`` (git-ignored) as Parquet tables: ``games``
(the index: one row per game, with when it was fetched), ``skaters``, ``goalies``,
``teams`` and ``shots`` (one row per shot attempt). A full season is about 3 MB.

The three raw responses for each game are also kept, gzipped, in
``data/raw/<season>/<game_id>.json.gz`` (about 60 KB a game), so new stats can be
pulled out of past games with :meth:`GameStore.rebuild` instead of downloading again.

Games are re-fetched for a few days after they're played to pick up the NHL's stat
corrections (e.g. an assist credited to someone else); older games are final.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.core.nhl_client import SHIFT_COLUMNS, NHLClient
from src.core.shots import (INDIVIDUAL_COLUMNS, ON_ICE_COLUMNS, goalie_counts, individual_counts, on_ice_counts,
                            parse_attempts, team_counts)
from src.core.strength import count_segments, on_ice_states

logger = logging.getLogger(__name__)

STORE_DIR = Path(__file__).resolve().parents[2] / "data" / "games"
RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TABLES = ("games", "skaters", "goalies", "teams", "shots")

# Bump when parse_game adds or changes columns: games stored with an older schema are
# re-parsed (from the raw archive if it has them, otherwise downloaded again).
#   1 - original tables
#   2 - faceoffs taken, shot attempts (individual and on-ice 5-on-5), danger, shots table
#   3 - blocked attempts get no danger level (unreliable location)
#   4 - goalies who went in briefly with 0:00 boxscore ice time count as played
#   5 - ... only with 20+ seconds of shift time
#   6 - ... and only if no teammate is credited with the whole game
SCHEMA_VERSION = 6

RECHECK_DAYS = 3            # re-fetch games this recent to pick up stat corrections ...
RECHECK_AFTER_HOURS = 6     # ... at most this often
RETRY_INCOMPLETE_HOURS = 24  # retry games whose shift data was missing, at most this often
SAVE_EVERY = 25             # write to disk every N games, so an interrupted download keeps its progress
MIN_GOALIE_SHIFT_SECONDS = 20  # a 0:00-boxscore goalie needs this much shift time to count as played
PP_GAP_SECONDS = 5          # power-play stretches closer than this count as one opportunity

POSITION_GROUP = {"forwards": "F", "defense": "D", "goalies": "G"}


def season_of(game_id: int) -> int:
    """Season ID from a game ID: 2026020533 -> 20262027."""
    year = int(str(game_id)[:4])
    return year * 10000 + year + 1


def toi_seconds(clock: str | None) -> int:
    """'18:42' -> 1122."""
    if not clock or ":" not in str(clock):
        return 0
    minutes, secs = str(clock).split(":")
    return int(minutes) * 60 + int(secs)


# ---------------------------------------------------------------------- one game

@dataclass
class ParsedGame:
    """One game's rows for each table."""

    game: dict[str, Any]
    skaters: pd.DataFrame
    goalies: pd.DataFrame
    teams: pd.DataFrame
    shots: pd.DataFrame


@dataclass
class _Goal:
    team: str
    scorer: int | None
    assists: list[int]
    goalie_in_net: int | None
    second: int          # seconds since the opening faceoff
    power_play: bool
    shorthanded: bool


def _strength(code: str, scoring_home: bool) -> tuple[bool, bool]:
    """(power play, shorthanded) for a goal from its situation code.

    The code is four digits: away goalie in net (1/0), away skaters, home skaters, home
    goalie in net. A pulled goalie's extra attacker doesn't make a power play, so each
    side's skaters are counted as if its goalie were in net.
    """
    if not code or len(code) != 4 or not code.isdigit():
        return False, False
    away_g, away_sk, home_sk, home_g = (int(c) for c in code)
    away_eff, home_eff = away_sk - (1 - away_g), home_sk - (1 - home_g)
    own, opp = (home_eff, away_eff) if scoring_home else (away_eff, home_eff)
    return own > opp, own < opp


def parse_game(game: dict[str, Any], box: dict, pbp: dict, shifts: pd.DataFrame | None,
               fetched_at: datetime | None = None) -> ParsedGame:
    """Turn one game's three feeds into rows for the store.

    Args:
        game: game_id, date, game_type, away, home (from :meth:`NHLClient.schedule`).
        box: :meth:`NHLClient.boxscore` response.
        pbp: :meth:`NHLClient.play_by_play` response.
        shifts: :meth:`NHLClient.game_shifts` result, or ``None`` if unavailable (the
            power-play time and on-ice 5-on-5 columns are then left blank).
        fetched_at: When the feeds were downloaded (default now); kept when re-parsing
            from the raw archive.
    """
    gid = int(game["game_id"])
    away, home = box["awayTeam"]["abbrev"], box["homeTeam"]["abbrev"]
    team_by_id = {box["awayTeam"]["id"]: away, box["homeTeam"]["id"]: home}
    opp_of = {away: home, home: away}
    names = {int(r["playerId"]): f'{r["firstName"]["default"]} {r["lastName"]["default"]}'
             for r in pbp.get("rosterSpots", [])}

    # Goals (shootout goals don't count as goals), faceoffs taken and won.
    goals: list[_Goal] = []
    faceoff_wins: Counter[int] = Counter()
    faceoffs: Counter[int] = Counter()
    for play in pbp.get("plays", []):
        kind, d = play.get("typeDescKey"), play.get("details", {})
        period = play.get("periodDescriptor", {})
        if kind == "faceoff":
            if d.get("winningPlayerId"):
                faceoff_wins[int(d["winningPlayerId"])] += 1
                faceoffs[int(d["winningPlayerId"])] += 1
            if d.get("losingPlayerId"):
                faceoffs[int(d["losingPlayerId"])] += 1
        if kind != "goal" or period.get("periodType") == "SO":
            continue
        team = team_by_id.get(d.get("eventOwnerTeamId"))
        pp, sh = _strength(str(play.get("situationCode", "")), scoring_home=team == home)
        second = (int(period.get("number", 1)) - 1) * 1200 + toi_seconds(play.get("timeInPeriod"))
        goals.append(_Goal(team, d.get("scoringPlayerId"),
                           [d[k] for k in ("assist1PlayerId", "assist2PlayerId") if d.get(k)],
                           d.get("goalieInNetId"), second, pp, sh))
    goals.sort(key=lambda g: g.second)
    score = Counter(g.team for g in goals)

    # Winner, and the game-winning goal (the winner's goal that put them one past the loser's final total).
    box_score = {away: box["awayTeam"].get("score", 0), home: box["homeTeam"].get("score", 0)}
    winner = max(box_score, key=box_score.get) if box_score[away] != box_score[home] else None
    shootout = winner is not None and score[away] == score[home]
    gwg = None
    if winner and not shootout:
        winner_goals = [g for g in goals if g.team == winner]
        loser_total = score[opp_of[winner]]
        if len(winner_goals) > loser_total:
            gwg = winner_goals[loser_total]

    ppp, shp = Counter(), Counter()
    for g in goals:
        for pid in [g.scorer, *g.assists]:
            if pid is None:
                continue
            if g.power_play:
                ppp[int(pid)] += 1
            if g.shorthanded:
                shp[int(pid)] += 1

    # Positions for the shift analysis.
    stats = box.get("playerByGameStats", {})
    positions: dict[int, tuple[str, str]] = {}
    for side, team in (("awayTeam", away), ("homeTeam", home)):
        for key, group in POSITION_GROUP.items():
            for p in stats.get(side, {}).get(key, []):
                positions[int(p["playerId"])] = (team, group)

    state = on_ice_states(shifts, positions) if shifts is not None and not shifts.empty else None
    row_of = {pid: i for i, pid in enumerate(state.ids)} if state else {}

    attempts = parse_attempts(pbp, {pid: team for pid, (team, _) in positions.items()}, home)
    indiv = individual_counts(attempts)
    on_ice = on_ice_counts(attempts, state)
    goalie_danger = goalie_counts(attempts)

    def count(table: pd.DataFrame, pid: int, col: str, missing: float = 0) -> float:
        return int(table.at[pid, col]) if pid in table.index else missing

    def seconds_on(pid: int, mask: np.ndarray) -> float:
        i = row_of.get(pid)
        return float(state.on_ice[i, mask].sum()) if state is not None and i is not None else np.nan

    base = {"game_id": gid, "date": game["date"], "season": season_of(gid), "game_type": game.get("game_type", 2)}

    skater_rows = []
    for side, team in (("awayTeam", away), ("homeTeam", home)):
        for key in ("forwards", "defense"):
            for p in stats.get(side, {}).get(key, []):
                toi = toi_seconds(p.get("toi"))
                if toi <= 0:
                    continue
                pid = int(p["playerId"])
                skater_rows.append({
                    **base, "team": team, "opp": opp_of[team], "home": team == home,
                    "player_id": pid, "name": names.get(pid, p.get("name", {}).get("default", "")),
                    "pos": p.get("position"),
                    "G": p.get("goals", 0), "A": p.get("assists", 0), "P": p.get("points", 0),
                    "PM": p.get("plusMinus", 0), "PIM": p.get("pim", 0),
                    "PPP": ppp[pid], "SHP": shp[pid], "GWG": int(gwg is not None and gwg.scorer == pid),
                    "SOG": p.get("sog", 0), "HIT": p.get("hits", 0), "BLK": p.get("blockedShots", 0),
                    "FW": faceoff_wins[pid], "FO": faceoffs[pid], "PPG_box": p.get("powerPlayGoals", 0),
                    "GV": p.get("giveaways", 0), "TK": p.get("takeaways", 0),
                    "toi_sec": toi, "shifts": p.get("shifts", 0),
                    "es_sec": seconds_on(pid, state.even) if state else np.nan,
                    "pp_sec": seconds_on(pid, state.power_play[team]) if state else np.nan,
                    "team_pp_sec": float(state.power_play[team].sum()) if state else np.nan,
                    **{c: count(indiv, pid, c) for c in INDIVIDUAL_COLUMNS},
                    # On-ice 5-on-5 counts need shift data: blank without it.
                    **{f"{c}_5v5": count(on_ice, pid, c, np.nan if state is None else 0) for c in ON_ICE_COLUMNS},
                })

    # Goalies: the win goes to the winning team's goalie in net for the game-winning goal
    # (in a shootout, the one who finished the game); a shutout needs the whole game alone.
    # The boxscore sometimes shows 0:00 for a goalie who went in briefly; the shift chart
    # has his time, and the NHL counts the appearance. Not counted: shift-chart blips
    # under MIN_GOALIE_SHIFT_SECONDS, and shifts for a backup whose teammate is credited
    # with the whole game (shift-chart errors).
    shift_secs: dict[int, int] = {}
    if shifts is not None and not shifts.empty:
        shift_secs = (shifts["end_s"] - shifts["start_s"]).groupby(shifts["player_id"]).sum().astype(int).to_dict()

    game_secs = int(shifts["end_s"].max()) if shifts is not None and not shifts.empty else 3600

    def goalie_toi(p: dict, team_goalies: list[dict]) -> int:
        box = toi_seconds(p.get("toi"))
        if box:
            return box
        from_shifts = shift_secs.get(int(p["playerId"]), 0)
        teammates = sum(toi_seconds(o.get("toi")) for o in team_goalies if o["playerId"] != p["playerId"])
        if from_shifts < MIN_GOALIE_SHIFT_SECONDS or teammates >= game_secs - MIN_GOALIE_SHIFT_SECONDS:
            return 0
        return from_shifts

    goalie_rows = []
    for side, team in (("awayTeam", away), ("homeTeam", home)):
        dressed = stats.get(side, {}).get("goalies", [])
        played = [p for p in dressed if goalie_toi(p, dressed) > 0]
        win_goalie = None
        if winner == team and played:
            if len(played) == 1:
                win_goalie = int(played[0]["playerId"])
            elif gwg is not None and state is not None:
                in_net = [int(p["playerId"]) for p in played
                          if row_of.get(int(p["playerId"])) is not None
                          and state.on_ice[row_of[int(p["playerId"])], min(gwg.second, state.on_ice.shape[1] - 1)]]
                win_goalie = in_net[0] if in_net else None
            if win_goalie is None:  # shootout, or no shift data: the goalie who finished the game
                finisher = max(played, key=lambda p: max(shifts[shifts["player_id"] == int(p["playerId"])]["end_s"],
                                                          default=0) if shifts is not None else 0)
                win_goalie = int(finisher["playerId"])
        against = score[opp_of[team]]
        for p in played:
            pid = int(p["playerId"])
            goalie_rows.append({
                **base, "team": team, "opp": opp_of[team], "home": team == home,
                "player_id": pid, "name": names.get(pid, p.get("name", {}).get("default", "")),
                "GS": int(bool(p.get("starter"))), "W": int(pid == win_goalie),
                "SO": int(against == 0 and len(played) == 1),
                "GA": p.get("goalsAgainst", 0), "SA": p.get("shotsAgainst", 0), "SV": p.get("saves", 0),
                "ev_GA": p.get("evenStrengthGoalsAgainst", 0), "pp_GA": p.get("powerPlayGoalsAgainst", 0),
                "sh_GA": p.get("shorthandedGoalsAgainst", 0), "toi_sec": goalie_toi(p, dressed),
                **{c: count(goalie_danger, pid, c) for c in goalie_danger.columns},
            })

    team_rows = []
    for side, team in (("awayTeam", away), ("homeTeam", home)):
        opp = opp_of[team]
        team_rows.append({
            **base, "team": team, "opp": opp, "home": team == home,
            "GF": score[team], "GA": score[opp], "won": winner == team, "shootout": shootout,
            "SF": box[side].get("sog", 0),
            "SA": box["homeTeam" if side == "awayTeam" else "awayTeam"].get("sog", 0),
            "PPG": sum(g.power_play for g in goals if g.team == team),
            "SHG": sum(g.shorthanded for g in goals if g.team == team),
            "pp_sec": float(state.power_play[team].sum()) if state else np.nan,
            "pp_opps": count_segments(state.power_play[team], PP_GAP_SECONDS) if state else np.nan,
            **team_counts(attempts, team),
        })

    game_row = {**base, "away": away, "home": home, "away_score": box_score[away], "home_score": box_score[home],
                "has_shifts": state is not None, "fetched_at": fetched_at or datetime.now(),
                "schema": SCHEMA_VERSION}
    shots = attempts.assign(**base)[[*base, *attempts.columns]]
    return ParsedGame(game_row, pd.DataFrame(skater_rows), pd.DataFrame(goalie_rows), pd.DataFrame(team_rows), shots)


# ---------------------------------------------------------------------- the store

@dataclass
class UpdateResult:
    fetched: int = 0
    failed: list[int] = field(default_factory=list)


class GameStore:
    """Per-season Parquet tables of per-game stats under ``data/games/``."""

    def __init__(self, root: Path = STORE_DIR, raw_root: Path | None = RAW_DIR) -> None:
        self.root = Path(root)
        self.raw_root = Path(raw_root) if raw_root is not None else None
        self._cache: dict[tuple[str, int], tuple[float, pd.DataFrame]] = {}

    # -------------------------------------------------------------- files

    def _path(self, table: str, season: int) -> Path:
        return self.root / str(season) / f"{table}.parquet"

    def seasons(self) -> list[int]:
        return sorted(int(p.name) for p in self.root.glob("*") if p.is_dir() and p.name.isdigit())

    def load(self, table: str, season: int) -> pd.DataFrame:
        """One table for one season (empty if nothing is stored yet)."""
        path = self._path(table, season)
        if not path.exists():
            return pd.DataFrame()
        mtime = path.stat().st_mtime
        cached = self._cache.get((table, season))
        if cached and cached[0] == mtime:
            return cached[1]
        df = pd.read_parquet(path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"]).dt.date
        self._cache[(table, season)] = (mtime, df)
        return df

    def _save(self, table: str, season: int, df: pd.DataFrame) -> None:
        path = self._path(table, season)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)

    # -------------------------------------------------------------- raw archive

    def _raw_path(self, game_id: int) -> Path | None:
        if self.raw_root is None:
            return None
        return self.raw_root / str(season_of(game_id)) / f"{game_id}.json.gz"

    def _save_raw(self, game_id: int, box: dict, pbp: dict, shifts: pd.DataFrame | None,
                  fetched_at: datetime) -> None:
        path = self._raw_path(game_id)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"box": box, "pbp": pbp, "fetched_at": fetched_at.isoformat(),
                   "shifts": None if shifts is None else shifts.to_dict("records")}
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"), default=str)
        tmp.replace(path)

    def _load_raw(self, game_id: int) -> tuple[dict, dict, pd.DataFrame | None, datetime] | None:
        path = self._raw_path(game_id)
        if path is None or not path.exists():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError):
            logger.warning("Unreadable raw file %s", path)
            return None
        shifts = pd.DataFrame(payload["shifts"], columns=SHIFT_COLUMNS) if payload.get("shifts") else None
        return payload["box"], payload["pbp"], shifts, datetime.fromisoformat(payload["fetched_at"])

    def rebuild(self, season: int, progress: Callable[[int, int, str], None] | None = None) -> UpdateResult:
        """Re-parse a season's stored games from the raw archive, with no downloading.

        Use after :func:`parse_game` changes. Games missing from the archive are left as
        they are (and re-downloaded by the next :meth:`update` if their schema is old).
        """
        index = self.load("games", season)
        result = UpdateResult()
        batch: list[ParsedGame] = []
        records = index.sort_values("date").to_dict("records") if not index.empty else []
        for i, g in enumerate(records, start=1):
            raw = self._load_raw(int(g["game_id"]))
            if raw is None:
                result.failed.append(int(g["game_id"]))
            else:
                box, pbp, shifts, fetched_at = raw
                batch.append(parse_game(g, box, pbp, shifts, fetched_at))
                result.fetched += 1
            if len(batch) >= SAVE_EVERY * 4:
                self._write(batch)
                batch = []
            if progress:
                progress(i, len(records), f'{g["date"]:%b %d}: {g["away"]} @ {g["home"]}')
        if batch:
            self._write(batch)
        return result

    def version(self) -> float:
        """Changes whenever the store is updated (for app caches to key on)."""
        stamps = [self._path("games", s).stat().st_mtime for s in self.seasons() if self._path("games", s).exists()]
        return max(stamps, default=0.0)

    # -------------------------------------------------------------- reading

    def _range(self, table: str, start: date, end: date) -> pd.DataFrame:
        seasons = sorted({season_of(int(f"{y}020001")) for y in range(start.year - 1, end.year + 1)})
        frames = [self.load(table, s) for s in seasons]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        return df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)

    def skaters(self, start: date, end: date) -> pd.DataFrame:
        """One row per skater per game between two dates (inclusive)."""
        return self._range("skaters", start, end)

    def goalies(self, start: date, end: date) -> pd.DataFrame:
        """One row per goalie appearance between two dates (inclusive)."""
        return self._range("goalies", start, end)

    def teams(self, start: date, end: date) -> pd.DataFrame:
        """One row per team per game between two dates (inclusive)."""
        return self._range("teams", start, end)

    def shots(self, start: date, end: date) -> pd.DataFrame:
        """One row per shot attempt between two dates (inclusive); see :mod:`src.core.shots`."""
        return self._range("shots", start, end)

    # -------------------------------------------------------------- updating

    def pending(self, client: NHLClient, start: date, end: date, *, force: bool = False,
                now: datetime | None = None) -> pd.DataFrame:
        """Completed games between two dates that need downloading.

        New games, plus games from the last few days (for stat corrections) and games
        whose shift data was missing, each re-fetched at most every few hours, plus games
        stored with an older :data:`SCHEMA_VERSION`. ``force`` re-fetches the recent games
        regardless of when they were last fetched.

        Returns:
            The schedule rows, plus ``reason``: new, recent, no_shifts or schema.
        """
        now = now or datetime.now()
        sched = client.schedule(start, end)
        done = sched[sched["state"].isin(["OFF", "FINAL"])].copy()
        if done.empty:
            return done.assign(reason=pd.Series(dtype=str))
        index = pd.concat([self.load("games", s) for s in sorted({season_of(g) for g in done["game_id"]})],
                          ignore_index=True)
        if index.empty:
            return done.assign(reason="new")
        info = index.set_index("game_id")
        if "schema" not in info:
            info["schema"] = 1
        recent_cutoff = date.today() - timedelta(days=RECHECK_DAYS)

        def reason(row: pd.Series) -> str | None:
            if row.game_id not in info.index:
                return "new"
            fetched = pd.Timestamp(info.at[row.game_id, "fetched_at"]).to_pydatetime()
            age_h = (now - fetched).total_seconds() / 3600
            if row.date >= recent_cutoff and (force or age_h >= RECHECK_AFTER_HOURS):
                return "recent"
            if not bool(info.at[row.game_id, "has_shifts"]) and age_h >= RETRY_INCOMPLETE_HOURS:
                return "no_shifts"
            schema = info.at[row.game_id, "schema"]
            if pd.isna(schema) or int(schema) < SCHEMA_VERSION:
                return "schema"
            return None

        done["reason"] = done.apply(reason, axis=1)
        return done[done["reason"].notna()]

    def update(self, client: NHLClient, start: date, end: date, *, force: bool = False,
               progress: Callable[[int, int, str], None] | None = None) -> UpdateResult:
        """Download and store every pending game between two dates.

        Args:
            client: NHL client (its response cache is bypassed for game feeds, so raw
                responses aren't kept on disk).
            start: First game date.
            end: Last game date (usually yesterday).
            force: Re-fetch recent games even if fetched within the last few hours.
            progress: Called as ``progress(done, total, label)`` after each game.
        """
        todo = self.pending(client, start, end, force=force)
        result = UpdateResult()
        if todo.empty:
            return result
        fetcher = NHLClient(use_cache=False, min_request_interval=client.min_request_interval)
        batch: list[ParsedGame] = []
        total = len(todo)
        for i, g in enumerate(todo.sort_values("date").to_dict("records"), start=1):
            try:
                # Only a schema upgrade needed: re-parse the archived feeds if we have them.
                raw = self._load_raw(int(g["game_id"])) if g.get("reason") == "schema" else None
                if raw is not None:
                    box, pbp, shifts, fetched_at = raw
                else:
                    box = fetcher.boxscore(g["game_id"], g["date"])
                    pbp = fetcher.play_by_play(g["game_id"], g["date"])
                    try:
                        shifts = fetcher.game_shifts(g["game_id"], g["date"])
                    except Exception:  # no shift data from either source yet
                        logger.warning("No shift data for game %s", g["game_id"])
                        shifts = None
                    fetched_at = datetime.now()
                    self._save_raw(int(g["game_id"]), box, pbp, shifts, fetched_at)
                batch.append(parse_game(g, box, pbp, shifts, fetched_at))
                result.fetched += 1
            except Exception:
                logger.warning("Failed to fetch game %s", g["game_id"], exc_info=True)
                result.failed.append(int(g["game_id"]))
            if len(batch) >= SAVE_EVERY:
                self._write(batch)
                batch = []
            if progress:
                progress(i, total, f'{g["date"]:%b %d}: {g["away"]} @ {g["home"]}')
        if batch:
            self._write(batch)
        return result

    def _write(self, batch: list[ParsedGame]) -> None:
        """Replace these games' rows in every table (by season)."""
        by_season: dict[int, list[ParsedGame]] = {}
        for pg in batch:
            by_season.setdefault(pg.game["season"], []).append(pg)
        for season, games in by_season.items():
            ids = {pg.game["game_id"] for pg in games}
            new = {
                "games": pd.DataFrame([pg.game for pg in games]),
                "skaters": pd.concat([pg.skaters for pg in games], ignore_index=True),
                "goalies": pd.concat([pg.goalies for pg in games], ignore_index=True),
                "teams": pd.concat([pg.teams for pg in games], ignore_index=True),
                "shots": pd.concat([pg.shots for pg in games], ignore_index=True),
            }
            for table, rows in new.items():
                old = self.load(table, season)
                if not old.empty:
                    old = old[~old["game_id"].isin(ids)]
                combined = pd.concat([old, rows], ignore_index=True) if not old.empty else rows
                self._save(table, season, combined.sort_values(["date", "game_id"], kind="stable").reset_index(drop=True))

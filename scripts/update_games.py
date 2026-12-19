"""Download completed NHL games into the local game store (data/games/).

The app does this automatically when it opens; run this to update without opening the
app, or to download a past season for BANNER. Run from the project root:

    python -m scripts.update_games                  # this season, through yesterday
    python -m scripts.update_games --force          # also re-fetch the last few days now
    python -m scripts.update_games --season 20252026
    python -m scripts.update_games --check          # compare season totals with the NHL's
    python -m scripts.update_games --rebuild        # re-parse stored games from data/raw (no download)

Each game takes three requests (boxscore, play-by-play, shift chart), so a full
season's first download takes about 20 minutes; after that only new games are fetched.
The raw responses are archived in data/raw/, so ``--rebuild`` can pull new stats out
of past games (after the parser changes) in a minute or two without downloading.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import date, timedelta

import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient, season_id_for


def season_bounds(client: NHLClient, season: int) -> tuple[date, date]:
    """Regular-season start and end dates for a season ID like 20252026."""
    start_year = season // 10000
    return client.season_dates(date(start_year, 12, 1))


def _merge_duplicates(players: list[dict]) -> list[dict]:
    """The NHL sometimes lists a skater twice for one team (e.g. after a position change):
    add the rows together (faceoff % weighted by games, close enough for a check)."""
    merged: dict[int, dict] = {}
    for p in players:
        m = merged.get(p["playerId"])
        if m is None:
            merged[p["playerId"]] = dict(p)
            continue
        gp = m["gamesPlayed"] + p["gamesPlayed"]
        m["faceoffWinPctg"] = ((m.get("faceoffWinPctg") or 0) * m["gamesPlayed"]
                               + (p.get("faceoffWinPctg") or 0) * p["gamesPlayed"]) / max(gp, 1)
        for k in ("gamesPlayed", "goals", "assists", "plusMinus", "gameWinningGoals", "shots", "penaltyMinutes",
                  "powerPlayGoals"):
            m[k] = m.get(k, 0) + p.get(k, 0)
    return list(merged.values())


def check_totals(client: NHLClient, store: GameStore, season: int) -> int:
    """Compare stored season totals with the NHL's per-team totals; returns the number of mismatches.

    Recently played games can differ for a day or two while the NHL finalises stats.
    """
    sk = store.load("skaters", season)
    gk = store.load("goalies", season)
    if sk.empty:
        print("Nothing stored for that season yet.")
        return 0
    sk_cols = ["G", "A", "PM", "GWG", "SOG", "PIM", "PPG_box"] + [c for c in ("FW", "FO") if c in sk]
    mine_sk = sk.groupby(["team", "player_id"])[sk_cols].sum()
    mine_sk["GP"] = sk.groupby(["team", "player_id"]).size()
    mine_gk = gk.groupby(["team", "player_id"])[["W", "SO", "GA", "SV", "SA"]].sum()
    mine_gk["GP"] = gk.groupby(["team", "player_id"]).size()

    rows = []
    for team in sorted(sk["team"].unique()):
        data = client.club_stats(team, season)
        data = {"skaters": _merge_duplicates(data.get("skaters", [])), "goalies": data.get("goalies", [])}
        for p in data.get("skaters", []):
            key = (team, p["playerId"])
            nhl = {"GP": p["gamesPlayed"], "G": p["goals"], "A": p["assists"], "PM": p["plusMinus"],
                   "GWG": p["gameWinningGoals"], "SOG": p["shots"], "PIM": p["penaltyMinutes"],
                   "PPG_box": p["powerPlayGoals"]}
            ours = mine_sk.loc[key] if key in mine_sk.index else None
            for stat, val in nhl.items():
                got = int(ours[stat]) if ours is not None else 0
                if got != val:
                    rows.append({"team": team, "player": f'{p["firstName"]["default"]} {p["lastName"]["default"]}',
                                 "stat": stat, "nhl": val, "store": got})
            # Faceoff win % (the NHL publishes the percentage, not faceoffs taken).
            if ours is not None and "FO" in ours and ours["FO"] > 0:
                pct = float(ours["FW"]) / float(ours["FO"])
                if abs(pct - float(p.get("faceoffWinPctg") or 0)) > 0.0005:
                    rows.append({"team": team, "player": f'{p["firstName"]["default"]} {p["lastName"]["default"]}',
                                 "stat": "FO%", "nhl": round(float(p.get("faceoffWinPctg") or 0), 4),
                                 "store": round(pct, 4)})
        for p in data.get("goalies", []):
            key = (team, p["playerId"])
            nhl = {"GP": p.get("gamesPlayed", 0), "W": p.get("wins", 0), "SO": p.get("shutouts", 0), "GA": p.get("goalsAgainst", 0),
                   "SV": p.get("saves", 0), "SA": p.get("shotsAgainst", 0)}
            ours = mine_gk.loc[key] if key in mine_gk.index else None
            for stat, val in nhl.items():
                got = int(ours[stat]) if ours is not None else 0
                if got != val:
                    rows.append({"team": team, "player": f'{p["firstName"]["default"]} {p["lastName"]["default"]}',
                                 "stat": stat, "nhl": val, "store": got})
    checked = len(mine_sk) + len(mine_gk)
    if rows:
        df = pd.DataFrame(rows)
        print(f"{len(df)} mismatches across {checked} player-team totals:")
        print(df.groupby("stat").size().to_string())
        print(df.head(40).to_string(index=False))
    else:
        print(f"All {checked} player-team season totals match the NHL's.")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--season", type=int, help="Season ID, e.g. 20252026 (default: the current season).")
    parser.add_argument("--force", action="store_true", help="Re-fetch the last few days' games now.")
    parser.add_argument("--check", action="store_true", help="Compare stored totals with the NHL's season totals.")
    parser.add_argument("--rebuild", action="store_true",
                        help="Re-parse the season's stored games from the raw archive instead of downloading.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    client, store = NHLClient(), GameStore()
    season = args.season or season_id_for(date.today())
    start, end = season_bounds(client, season)
    end = min(end, date.today() - timedelta(days=1))

    t0 = time.monotonic()

    def progress(done: int, total: int, label: str) -> None:
        if done == 1 or done % 10 == 0 or done == total:
            elapsed = time.monotonic() - t0
            eta = elapsed / done * (total - done)
            print(f"  {done}/{total} games ({label}) · {elapsed / 60:.1f} min elapsed, ~{eta / 60:.1f} min left",
                  flush=True)

    print(f"Season {season}: games {start} to {end}")
    if args.rebuild:
        result = store.rebuild(season, progress=progress)
        if result.failed:
            print(f"{len(result.failed)} games aren't in the raw archive; run without --rebuild to download them.")
            result.failed = []
    else:
        result = store.update(client, start, end, force=args.force, progress=progress)
    print(f"Fetched {result.fetched} games" + (f"; {len(result.failed)} failed: {result.failed}" if result.failed else ""))
    games = store.load("games", season)
    if not games.empty:
        print(f"Stored: {len(games)} games ({int(games['has_shifts'].sum())} with shift data) in {store.root / str(season)}")
    if args.check:
        check_totals(client, store, season)
    return 1 if result.failed else 0


if __name__ == "__main__":
    sys.exit(main())

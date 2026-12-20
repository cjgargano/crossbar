"""Download NHL player profiles (birth date, draft, career by league) for everyone in the game store.

    python scripts/update_players.py            # fetch new players, then rebuild the tables
    python scripts/update_players.py --refresh  # re-fetch every profile (new season lines, trades)
    python scripts/update_players.py --rebuild  # rebuild the tables from the raw archive only

Safe to stop and restart: profiles already archived in data/players/raw are skipped.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.snipe.player_bio import PlayerProfiles, store_player_ids  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="re-fetch profiles already archived")
    ap.add_argument("--rebuild", action="store_true", help="only rebuild tables from the raw archive")
    args = ap.parse_args()

    profiles = PlayerProfiles()
    if not args.rebuild:
        ids = store_player_ids()
        started = time.monotonic()

        def progress(i: int, n: int) -> None:
            if i % 100 == 0 or i == n:
                rate = i / max(time.monotonic() - started, 1e-9)
                print(f"  {i}/{n} profiles ({(n - i) / rate / 60:.1f} min left)", flush=True)

        print(f"{len(ids)} players in the game store, {len(profiles.have())} profiles already archived")
        n = profiles.fetch(ids, refresh=args.refresh, progress=progress)
        print(f"Fetched {n} profiles")
    bio, career = profiles.build()
    print(f"bio: {len(bio)} players ({bio['draft_overall'].notna().mean():.0%} drafted), "
          f"career: {len(career)} season lines")


if __name__ == "__main__":
    main()

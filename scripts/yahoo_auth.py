"""One-time Yahoo OAuth handshake + connection check for CROSSBAR.

Run from the project root:

    python -m scripts.yahoo_auth
    python -m scripts.yahoo_auth --reauth   # ignore the saved token and sign in again

1. Opens a browser to Yahoo's consent page (first run only).
2. Prompts for the verification code Yahoo shows after you click "Agree".
3. Saves the token to .env as YAHOO_ACCESS_TOKEN_JSON.
4. Lists your fantasy hockey leagues so you can copy the right YAHOO_LEAGUE_ID.
5. If YAHOO_LEAGUE_ID is set, fetches league metadata to confirm everything works.
"""

from __future__ import annotations

import logging
import os
import sys

from src.core.yahoo_client import YahooClient, YahooConfigError, YahooSettings


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # yfpy is chatty at INFO; keep our own messages readable.
    logging.getLogger("yfpy").setLevel(logging.WARNING)

    if "--reauth" in sys.argv[1:]:
        # An empty value counts as "set", so load_dotenv won't pull the old token back in;
        # the client then runs the browser handshake and overwrites the token in .env.
        os.environ["YAHOO_ACCESS_TOKEN_JSON"] = ""
        os.environ["YAHOO_REFRESH_TOKEN"] = ""
        print("Ignoring the saved Yahoo token; starting a fresh sign-in.")

    try:
        settings = YahooSettings.from_env(require_league=False)
    except YahooConfigError as exc:
        print(f"\n[config] {exc}")
        return 1

    client = YahooClient(settings)
    _ = client.query  # triggers the OAuth handshake on first run
    print("\nAuthenticated with Yahoo.")

    game = client.current_game(refresh=True)
    print(f"\nCurrent {settings.game_code.upper()} season: {game.season} (game_key={game.game_key})")

    leagues = client.user_leagues(game.game_key, refresh=True)
    if not leagues:
        print("No leagues found for this season on this Yahoo account.")
    else:
        print("\nYour leagues this season:")
        for lg in leagues:
            print(f"  league_id={lg.league_id:<8} {lg.name}  ({lg.num_teams} teams, key={lg.league_key})")

    if not settings.league_id:
        print("\nNext: set YAHOO_LEAGUE_ID in .env to one of the league_id values above, then re-run.")
        return 0

    meta = client.league_metadata(refresh=True)
    print(f"\nConfigured league OK: {meta.name} — week {meta.current_week}, {meta.num_teams} teams.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Refresh the SNIPE per-game forecasts the app shows next to its projections.

    python -m scripts.update_snipe            # refit if the model is over a week old, then forecast
    python -m scripts.update_snipe --refit    # refit now
    python -m scripts.update_snipe --days 7   # forecast horizon (default 14)

Run it after ``scripts.update_games`` (the forecast uses every completed game in the store).
A refit takes a few minutes; forecasting alone takes about a minute.
"""

from __future__ import annotations

import argparse
import time

from src.snipe import forecast


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refit", action="store_true", help="refit the model even if it is recent")
    ap.add_argument("--days", type=int, default=forecast.HORIZON_DAYS, help="days ahead to forecast")
    args = ap.parse_args()
    t0 = time.time()
    forecast.run(refit=args.refit, days=args.days,
                 log=lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True))


if __name__ == "__main__":
    main()

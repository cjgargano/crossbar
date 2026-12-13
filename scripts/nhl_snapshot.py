"""Weekly NHL snapshot for lineup planning (no Yahoo access needed).

Run from the project root:

    python -m scripts.nhl_snapshot                 # this fantasy week
    python -m scripts.nhl_snapshot --next          # next fantasy week
    python -m scripts.nhl_snapshot --date 2026-12-21

Prints the nightly slate, each team's schedule, projected fantasy points for the
week (league scoring in src/puck/scoring.py), hot/cold skaters, power-play role
changes and goalie projections. The first run fetches a lot of data (about a
minute); later runs use the cache in data/cache/nhl/.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

import pandas as pd

from src.core.nhl_client import NHLClient
from src.puck.matchups import team_context
from src.puck.player_form import build_goalie_form, build_skater_form
from src.puck.projections import goalie_week_projection, skater_week_projection
from src.puck.schedule import daily_slate, fantasy_week, team_week_outlook


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def show(df: pd.DataFrame, cols: list[str], n: int, digits: int = 2) -> None:
    print(df[cols].head(n).round(digits).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today(),
                        help="Any date in the fantasy week to report on (default: today).")
    parser.add_argument("--next", action="store_true", help="Report on the fantasy week after --date.")
    parser.add_argument("--top", type=int, default=15, help="Rows per player list.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 30)

    client = NHLClient()
    target = args.date + timedelta(days=7) if args.next else args.date
    week_start, week_end = fantasy_week(target)
    as_of = min(args.date, date.today())  # form and team stats use completed games only

    # --- schedule ------------------------------------------------------------
    sched = client.schedule(week_start, week_end)
    section(f"Fantasy week {week_start:%a %b %d} - {week_end:%a %b %d}: nightly slate")
    print(daily_slate(sched, week_start, week_end).to_string(index=False))

    ctx = team_context(client, as_of)
    outlook = team_week_outlook(sched, week_start, week_end, team_context=ctx)
    section("Team schedules (off_night_games = games on light nights; opp_ga_index > 1 = soft opponents)")
    print(outlook.to_string(index=False))

    # --- skaters ------------------------------------------------------------
    print("\nBuilding player form (first run takes about a minute)...")
    form = skater_week_projection(build_skater_form(client, as_of), outlook)
    qualified = form[(form["season_GP"] >= 10) & (form["L14_GP"] >= 3)]

    proj_cols = ["name", "team", "pos", "games", "off_night_games", "L14_missed", "season_fp_pg", "L14_fp_pg",
                 "proj_fp_pg", "proj_week_fp", "proj_off_night_fp"]
    section("Top projected skaters this week (proj_week_fp = blended FP/G x games; "
            "L14_missed > 0 = recently out, check injury news)")
    show(form.sort_values("proj_week_fp", ascending=False), proj_cols, args.top)

    section("Best off-night value (points from games on light nights only)")
    show(form.sort_values("proj_off_night_fp", ascending=False), proj_cols, args.top)

    trend_cols = ["name", "team", "pos", "season_GP", "L14_GP", "season_fp_pg", "L14_fp_pg", "trend_L14",
                  "season_toi", "L14_toi", "season_pp_share", "L14_pp_share"]
    section("Hot skaters: fantasy points per game, last 14 days vs. season")
    show(qualified.sort_values("trend_L14", ascending=False), trend_cols, args.top)

    section("Cold skaters among the season's top 150 by FP/G")
    top150 = qualified.nlargest(150, "season_fp_pg")
    show(top150.sort_values("trend_L14"), trend_cols, args.top)

    section("Biggest power-play role changes (share of team PP time, L14 vs. season)")
    pp = qualified.assign(abs_change=qualified["pp_share_change"].abs())
    show(pp.sort_values("abs_change", ascending=False),
         ["name", "team", "pos", "season_pp_share", "L14_pp_share", "pp_share_change",
          "season_PPP_pg", "L14_PPP_pg", "season_fp_pg", "L14_fp_pg"], args.top)

    # --- goalies ------------------------------------------------------------
    goalies = goalie_week_projection(build_goalie_form(client, as_of), outlook)
    section("Goalie projections (exp_starts = L14 share of team starts x team games)")
    show(goalies[goalies["season_GS"] >= 3].sort_values("proj_week_fp", ascending=False),
         ["name", "team", "games", "start_share", "exp_starts", "season_fp_pg", "L14_fp_pg",
          "proj_fp_pg", "proj_week_fp", "season_SV_pct", "L14_SV_pct"], args.top + 5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

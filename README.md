# CROSSBAR

**C**ombined **R**oster **O**ptimization & **S**tatistical **S**ystem for **B**etter **A**nalytics & **R**ankings

CROSSBAR is a personal, non-commercial Python tool for managing my own team in a Yahoo Fantasy Hockey league. It runs locally on my own computer. It is not a hosted service and is not distributed to other users.

> **Status:** early development. The Yahoo connection and caching are in place. Access to the Yahoo Fantasy Sports API is pending Yahoo's approval.

## Launch the app

From PowerShell, in the project folder:

```powershell
cd C:\Users\chris\Documents\github\crossbar
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

The dashboard opens in your browser (or go to http://localhost:8501). Press **Ctrl+C** in the PowerShell window to stop it.

Or launch it in one line, without activating the virtual environment first:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## What it does

CROSSBAR is being built in three phases:

| Phase | Name | Purpose |
|-------|------|---------|
| 1 | **PUCK**: Personalized Utility for Coaching & Key Lineup Decisions | Roster diagnostics (category strengths and weaknesses vs. the league average and my weekly opponent), start/sit recommendations on heavy NHL nights, and add/drop recommendations. |
| 2 | **BANNER**: Benchmarks, Analytics & Notable Numbers for Evaluating Rosters | Archiving my league's past seasons (standings, drafts, transactions) locally to study championship trends. |
| 3 | **SNIPE**: Statistical NHL Intelligence & Predictive Engine | Player performance models built on public NHL statistics. |

## Yahoo Fantasy Sports data use

- **Read-only.** CROSSBAR reads league settings, rosters, matchups, standings, player stats, draft results and transactions for my own league. It does not write to Yahoo; lineup changes are made by hand in Yahoo.
- **One user, one league.** Requests are made only for my league, and only when I run the tool.
- **Low request volume.** Responses are cached locally (`data/cache/`) and requests are throttled to keep calls to Yahoo to a minimum.
- **Stays local.** Yahoo data is stored only on my computer. It is not published, shared, sold or used for advertising, and it is never committed to this repository.

## NHL game data storage

CROSSBAR keeps its own copy of every completed NHL game's stats on this computer and calculates all player and team numbers (season and last 7/14/30-day form, projections, matchups, actual points) from it. The NHL's stats API stopped answering filtered queries in December 2026, and the stored history is also the foundation for Phase 2 (BANNER).

- **Where:** `data/games/<season>/` (git-ignored), e.g. `data/games/20262027/`. Four Parquet tables per season: `games` (one row per game, with when it was downloaded), `skaters` and `goalies` (one row per player per game), and `teams` (one row per team per game).
- **What:** for each game, the NHL's boxscore (goals, assists, +/-, hits, blocks, shots, PIM, ice time, goalie saves and goals against), play-by-play (power-play and shorthanded points, game-winning goals, faceoff wins, goalie wins and shutouts) and shift chart (5-on-5 and power-play time, power-play share and opportunities). Only the calculated rows are saved, not the raw downloads.
- **Size:** about 1 MB for half a season, a few MB for a full season.
- **Updates are automatic:** every time the app loads it downloads any newly finished games (a few seconds on a normal day) and re-downloads games from the last 3 days, at most every 6 hours, to pick up the NHL's stat corrections. Older games are treated as final. Nothing updates while the app is closed; it catches up the next time it opens. The sidebar's **Refresh NHL data** button forces the check right away.
- **From PowerShell** (optional), in the project folder with the virtual environment active:

  ```powershell
  python -m scripts.update_games                    # update this season without opening the app
  python -m scripts.update_games --check            # compare stored season totals with the NHL's
  python -m scripts.update_games --season 20252026  # download a past season (for BANNER)
  ```

- **Starting over:** delete `data/games/` and the next app load (or `update_games`) downloads the season again. The first download of a season takes about 5–10 minutes.

## Project structure

```
crossbar/
├── app.py                  # Streamlit dashboard (streamlit run app.py)
├── scripts/
│   ├── yahoo_auth.py       # one-time Yahoo OAuth sign-in and connection check
│   ├── update_games.py     # download completed NHL games into the local game store
│   └── nhl_snapshot.py     # weekly slate, team schedules, player form (public NHL data)
├── src/
│   ├── core/
│   │   ├── yahoo_client.py # Yahoo Fantasy API wrapper (yfpy): auth, throttling, caching
│   │   ├── nhl_client.py   # public NHL API client: schedules, rosters, boxscores, play-by-play, shifts
│   │   ├── game_store.py   # local per-game stats store (data/games/), updated automatically
│   │   ├── strength.py     # who was on the ice each second: 5-on-5 and power-play states
│   │   └── cache.py        # local on-disk response cache
│   ├── puck/               # Phase 1: roster diagnostics and start/sit
│   │   ├── schedule.py     #   heavy/light nights, games per team, off-nights
│   │   ├── scoring.py      #   league point values (head-to-head points)
│   │   ├── player_form.py  #   fantasy points per game: last 7/14/30 days vs. season
│   │   ├── projections.py  #   weekly projections: FP/G x games
│   │   ├── matchups.py     #   opponent goals/shots allowed indexes
│   │   ├── linemates.py    #   lines, D pairs and PP units from NHL shift charts
│   │   ├── roster.py       #   my roster, league roster rules, validation
│   │   ├── lineup_optimizer.py # nightly optimal lineup and weekly start/sit plan
│   │   └── snapshot.py     #   one-call weekly data bundle for the CLI and the app
│   ├── ui/                 # Streamlit pages (Team Profile, Lineup, NHL Trends Snapshot), theme
│   ├── banner/             # Phase 2: league history
│   └── snipe/              # Phase 3: predictive models
├── .env.example            # template for local credentials
└── requirements.txt
```

## Setup

Requires Python 3.11+ and a Yahoo Developer app with Fantasy Sports API access.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then add your Yahoo Client ID and Client Secret
python -m scripts.yahoo_auth  # sign in to Yahoo and list your leagues
streamlit run app.py          # open the dashboard in your browser
```

Credentials, OAuth tokens and cached data stay in `.env` and `data/`, both of which are excluded from git.

## Built with

[yfpy](https://github.com/uberfastman/yfpy), pandas, numpy and Streamlit.

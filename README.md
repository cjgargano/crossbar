# CROSSBAR

**C**ombined **R**oster **O**ptimization & **S**tatistical **S**ystem for **B**etter **A**nalytics & **R**ankings

CROSSBAR is a personal, non-commercial Python tool for managing my own team in a Yahoo Fantasy Hockey league. It runs locally on my own computer. It is not a hosted service and is not distributed to other users.

> **Status:** early development. The Yahoo connection is live: the app syncs my roster, my real daily lineups and official score, this week's opponent and league ownership (read-only, cached for 15 minutes).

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

CROSSBAR keeps its own copy of every completed NHL game's stats on this computer and calculates all player and team numbers (season and last 7/14/30-day form, projections, matchups, actual points) from it. The NHL's stats API stopped answering filtered queries in December 2026, and the stored history is also the foundation for Phase 2 (BANNER) and Phase 3 (SNIPE). Stored so far: 2022-23, 2023-24, 2024-25, 2025-26 and the current season.

- **Where:** `data/games/<season>/` (git-ignored), e.g. `data/games/20262027/`. Five Parquet tables per season:
  - `games`: one row per game, with when it was downloaded.
  - `skaters`: one row per player per game. Boxscore stats, power-play and shorthanded points, game-winning goals, faceoffs taken and won, ice time (total, 5-on-5, power play), individual shot attempts (`iCF` all attempts, `iFF` unblocked, `MISS`, `BLKD` his attempts blocked, `iHDCF` high-danger), and on-ice 5-on-5 attempts for/against: Corsi (`CF_5v5`/`CA_5v5`), Fenwick (`FF`/`FA`), shots (`SF`/`SA`), goals (`GF`/`GA`) and high-danger (`HDCF`/`HDCA`).
  - `goalies`: one row per goalie per game. Starts, wins, shutouts, saves and goals against, by strength, and shots/goals faced by danger level (`hd_`, `md_`, `ld_` `SA`/`GA`).
  - `teams`: one row per team per game. Goals, shots, power play, and Corsi / Fenwick / high-danger for and against (all situations and 5-on-5).
  - `shots`: one row per shot attempt (about 150,000 a season): shooter, goalie, blocker, result, shot type, rink location (normalised so the shooter attacks toward +x), distance and angle to the net, danger level, rebound and rush flags, and game state (5v5, PP, SH, EV, empty net). Danger levels are defined in [src/core/shots.py](src/core/shots.py).
- **Raw downloads:** each game's three NHL responses (boxscore, play-by-play, shift chart) are also kept, gzipped, in `data/raw/<season>/` (about 60 KB a game, roughly 80 MB a season). When the parser learns a new stat, `--rebuild` re-reads them in a minute or two instead of downloading everything again.
- **Size:** about 3 MB of tables per full season, plus the raw archive.
- **Updates are automatic:** every time the app loads it downloads any newly finished games (a few seconds on a normal day) and re-downloads games from the last 3 days, at most every 6 hours, to pick up the NHL's stat corrections. Older games are treated as final. Nothing updates while the app is closed; it catches up the next time it opens. The sidebar's **Refresh NHL data** button forces the check right away.
- **From PowerShell** (optional), in the project folder with the virtual environment active:

  ```powershell
  python -m scripts.update_games                    # update this season without opening the app
  python -m scripts.update_games --check            # compare stored season totals with the NHL's
  python -m scripts.update_games --season 20252026  # download a past season
  python -m scripts.update_games --rebuild          # re-parse stored games from data/raw (no download)
  ```

- **When the parser changes:** each stored game remembers which version of the parser produced it. After an upgrade, the next update re-parses older games from `data/raw/` (or downloads them again if they aren't archived).
- **Starting over:** delete `data/games/` (and `data/raw/` for a full re-download) and the next app load (or `update_games`) downloads the season again. The first download of a season takes about 20 minutes.

### Absence history (SNIPE)

The NHL feeds have no injury data, so [src/snipe/absences.py](src/snipe/absences.py) works out each skater's absences from the stored games: stretches of team games he didn't play, with a best guess at why (`injury`, `scratch` or `unclear`), whether he left the game before it early, and per-season flags for a significant injury (10+ games) and nagging injuries (3+ short absences). It's calculated on demand, not stored, and can't tell an injury from a suspension or illness. Goalies aren't included.

### SNIPE per-game forecast (beta)

The Lineup page's **SNIPE pts** column is a second opinion from the SNIPE per-game model (see the research notebook). Once a model has been fit, the app redoes the forecast by itself (about 10 seconds) whenever new games reach the store, so SNIPE pts track the same up-to-date form as Proj pts. Fitting the model (a few minutes) is left to this script, run weekly or after the first setup:

```powershell
python -m scripts.update_snipe            # refit if the model is over a week old, then forecast the next 14 days
python -m scripts.update_snipe --refit    # refit now (a few minutes)
```

It saves the model to `data/snipe/game_model.joblib` and the forecast to `data/snipe/forecast.parquet`. It also logs every forecast to `data/snipe/forecast_log/` so the predictions can be scored against actual results later. Without a forecast the column stays blank.

## Project structure

```
crossbar/
├── app.py                  # Streamlit dashboard (streamlit run app.py)
├── scripts/
│   ├── yahoo_auth.py       # one-time Yahoo OAuth sign-in and connection check
│   ├── update_games.py     # download completed NHL games into the local game store
│   ├── update_players.py   # NHL player profiles (birth date, draft, career) for SNIPE research
│   ├── update_snipe.py     # refit the SNIPE per-game model and forecast the next 14 days
│   └── nhl_snapshot.py     # weekly slate, team schedules, player form (public NHL data)
├── research/               # stand-alone HTML reports + the scripts that build them (see research/README.md)
├── src/
│   ├── core/
│   │   ├── yahoo_client.py # Yahoo Fantasy API wrapper (yfpy): auth, throttling, caching
│   │   ├── nhl_client.py   # public NHL API client: schedules, rosters, boxscores, play-by-play, shifts
│   │   ├── game_store.py   # local per-game stats store (data/games/), updated automatically
│   │   ├── strength.py     # who was on the ice each second: 5-on-5 and power-play states
│   │   ├── shots.py        # shot attempts: location, danger, game state, Corsi/Fenwick counts
│   │   └── cache.py        # local on-disk response cache
│   ├── puck/               # Phase 1: roster diagnostics and start/sit
│   │   ├── schedule.py     #   heavy/light nights, games per team, off-nights
│   │   ├── scoring.py      #   league point values (head-to-head points)
│   │   ├── player_form.py  #   fantasy points per game: last 7/14/30 days vs. season
│   │   ├── projections.py  #   weekly projections: FP/G x games
│   │   ├── matchups.py     #   opponent goals/shots allowed indexes
│   │   ├── linemates.py    #   lines, D pairs and PP units from NHL shift charts
│   │   ├── roster.py       #   my roster, league roster rules, validation
│   │   ├── yahoo_league.py #   Yahoo rosters/lineups/opponent, matched to NHL player IDs
│   │   ├── actuals.py      #   points scored so far this week vs. projection
│   │   ├── lineup_optimizer.py # nightly optimal lineup and weekly start/sit plan
│   │   ├── add_drop.py     #   free-agent pickups scored by re-running the lineup plan
│   │   └── snapshot.py     #   one-call weekly data bundle for the CLI and the app
│   ├── ui/                 # Streamlit pages (Team Profile, Lineup, Add / Drop, NHL Trends Snapshot, Research), theme
│   ├── banner/             # Phase 2: league history
│   └── snipe/              # Phase 3: predictive models
│       ├── absences.py     #   absence history (likely injuries) from the game store
│       ├── features.py     #   per-game modelling table (pre-game features only), incl. upcoming games
│       ├── game_model.py   #   the per-stat per-game model the app uses
│       └── forecast.py     #   weekly refit + forecasts for upcoming games
├── .env.example            # template for local credentials
└── requirements.txt
```

## Setup

Requires Python 3.11+ and a Yahoo Developer app with Fantasy Sports API access.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then add your Yahoo Client ID, Client Secret and YAHOO_LEAGUE_ID
python -m scripts.yahoo_auth  # sign in to Yahoo and list your leagues (--reauth to sign in again)
streamlit run app.py          # open the dashboard in your browser
```

Credentials, OAuth tokens and cached data stay in `.env` and `data/`, both of which are excluded from git.

## Built with

[yfpy](https://github.com/uberfastman/yfpy), pandas, numpy and Streamlit.

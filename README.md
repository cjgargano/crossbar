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

## Project structure

```
crossbar/
├── app.py                  # Streamlit dashboard (streamlit run app.py)
├── scripts/
│   ├── yahoo_auth.py       # one-time Yahoo OAuth sign-in and connection check
│   └── nhl_snapshot.py     # weekly slate, team schedules, player form (public NHL data)
├── src/
│   ├── core/
│   │   ├── yahoo_client.py # Yahoo Fantasy API wrapper (yfpy): auth, throttling, caching
│   │   ├── nhl_client.py   # public NHL schedule/roster/stats API client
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

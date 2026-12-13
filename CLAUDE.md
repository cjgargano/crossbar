# CROSSBAR (CrissCross Analytics)
**C**ombined **R**oster **O**ptimization & **S**tatistical **S**ystem for **B**etter **A**nalytics & **R**ankings

## Project Overview
CROSSBAR is a Python-based Fantasy Hockey management, league intelligence, and NHL predictive analytics tool built by CrissCross Analytics. It is structured into three distinct phases:

1. **Phase 1 — "PUCK" (Current Focus):** **P**ersonalized **U**tility for **C**oaching & **K**ey Lineup Decisions. Focuses on deep diagnostics of the user's current roster (strengths, weaknesses, category/point balance) and superior start/sit recommendations—especially on heavy NHL slate nights where Yahoo's default projections fall short.
2. **Phase 2 — "BANNER" (League History & Championship Trends):** **B**enchmarks, **A**nalytics & **N**otable **N**umbers for **E**valuating **R**osters. Focuses on mining current and historical league data to uncover patterns among championship teams, positional value shifts over time (e.g., goalie value vs. rising NHL scoring), and winning draft strategies.
3. **Phase 3 — "SNIPE" (Predictive Engine):** **S**tatistical **N**HL **I**ntelligence & **P**redictive **E**ngine. Integrates external NHL/hockey data APIs to build sophisticated player performance prediction models.

## Module & Future Naming Conventions
Keep these reserved names/acronyms in mind when structuring packages, CLI commands, sub-modules, or future features:
- **CROSSBAR** (Core App / Umbrella Brand): Combined Roster Optimization & Statistical System for Better Analytics & Rankings.
- **PUCK** (Phase 1 — Team Optimization & Start/Sit): Personalized Utility for Coaching & Key Lineup Decisions.
- **BANNER** (Phase 2 — League History & Meta Analysis): Benchmarks, Analytics & Notable Numbers for Evaluating Rosters.
- **SNIPE** (Phase 3 — Predictive Engine): Statistical NHL Intelligence & Predictive Engine.
- **ICETIME** (In-Season Schedule & Deployment Module): Intelligent Coaching & Evaluation Tool for In-Season Management & Edge.
- **CREASE** (Goalie & High-Danger Analytics Module): Combined Roster Evaluation & Analytical Scoring Engine.
- **Other Reserved Monikers:** CrissCrossbar, CrissCross Check, Top Shelf Analytics, Gordie / HatTrick, Zamboni, DYNASTY, HOF, TAPE.

## Tech Stack & Preferences
- **Language:** Python 3.11+
- **Yahoo Fantasy Integration:** `yfpy` (Yahoo Fantasy Sports API wrapper)
- **Frontend / Dashboard:** `streamlit` (clean, multi-page or tabbed UI corresponding to PUCK, BANNER, and SNIPE)
- **Data Manipulation & Storage:** `pandas`, `numpy`, plus local persistence (`sqlite` or `parquet` files in `data/`) to store multi-season league history for Phase 2 without repeatedly querying Yahoo.
- **Modeling (Phase 3):** `scikit-learn`, `scipy`
- **Environment & Secrets:** `python-dotenv` (never hardcode Yahoo Client IDs, Secrets, or OAuth tokens; ensure `.env`, `token.json`, and `data/` are in `.gitignore`).

## Phase 1 ("PUCK") Architecture Goals
1. **Auth & Connection (`src/core/yahoo_client.py`):** Clean wrapper around `yfpy` handling OAuth 2.0 authentication, token refreshing, and rate-limit-safe caching.
2. **Team Diagnostics (`src/puck/team_analyzer.py`):**
   - Evaluate roster strengths and weaknesses across all league scoring categories/metrics compared to league averages and the current weekly opponent.
   - Identify positional bottlenecks (e.g., crowded C/LW nights vs. thin RW/D nights).
3. **Smart Start/Sit Engine (`src/puck/lineup_optimizer.py`):**
   - Outperform Yahoo's generic start/sit defaults on heavy game nights by weighing matchup context, recent rolling form (last 7/14/30 days vs. season average), deployment (PP1 time), and specific category needs in the current weekly matchup.
   - Flag injured (`IR`, `DTD`, `O`) starters and empty active slots.
4. **Dashboard (`app.py`):** A Streamlit interface with dedicated views for Team Profile (Strengths/Weaknesses) and Heavy-Slate Start/Sit Recommendations.

## Phase 2 ("BANNER") Preparation Notes
- Design Yahoo data ingestion models cleanly in Phase 1 so historical league seasons (past standings, draft results, transactions, and historical scoring) can be archived locally into SQLite/Parquet for longitudinal analysis of positional value trends and championship blueprints.

## Coding Standards for Claude
- Write modular, well-typed Python functions with clear docstrings.
- Keep `src/` organized by phase/domain (`src/core/`, `src/puck/`, `src/banner/`, `src/snipe/`).
- Cache raw Yahoo API responses in `data/cache/` during development to avoid rate limits.
- Before adding dependencies, verify necessity and keep `requirements.txt` clean.

# Research

One-off analyses written up as stand-alone HTML reports. Each folder holds everything
needed to read the report or rebuild it:

| File | What it is |
|---|---|
| `index.html` | The finished report. Self-contained: open it in any browser, no server or app needed. It only reaches out for web fonts and falls back to system fonts offline. |
| `analysis.py` | Reads the local game store (`data/games/`) and produces the numbers in the report. |
| `template.html`, `build.py` | For reports built from data: `build.py` injects `data.json` into the template and writes `index.html`. |
| `data.json` | The analysis output the report was built from, kept so the page can be rebuilt without re-running the analysis. |

Each report also has an entry on the app's **Research** page (`src/ui/research_page.py`),
which shows it inline, offers it as a download, and lists its category, tags and dates.

Run every script from the project root with the project's virtual environment.

## Reports

### Goalie scoring review (`goalie_scoring_review/`)
Published Dec 19, 2026, data through Dec 18, 2026. Recommends changing goals against
from −1.2 to −1.0. Five seasons of goalie starts scored with the league settings, as
ridgeline charts; this season's bad and big nights; and what other scoring rules would do.

```powershell
.venv\Scripts\python research\goalie_scoring_review\analysis.py   # writes data.json
.venv\Scripts\python research\goalie_scoring_review\build.py      # writes index.html
```

The analysis uses the five most recent stored seasons. Re-running it later updates the
numbers and charts. The written conclusions and the "Published / Data through" line in
`template.html` are text, so update them by hand when you refresh the report.

### Denver Barkey at center (`barkey_at_center/`)
Published Dec 19, 2026, data through Dec 18, 2026. Faceoffs taken in every game show
Barkey centering Philadelphia's third line since Nov 21.

```powershell
.venv\Scripts\python research\barkey_at_center\analysis.py --end 2026-12-18
```

`index.html` is a hand-built snapshot of that output. The script prints the game log and
the season / last 60 / last 30 day summaries that the page quotes.

### SNIPE notebook: per-game model (`snipe_game_model/`)
Started Dec 20, 2026. A living log, not a one-off report: scope and decisions, hypothesis,
data, how models are judged, dated findings entries, working thoughts and next steps for
the per-game skater fantasy-points model. Each EDA script prints the numbers quoted in an
entry; the per-game table comes from `src/snipe/features.py` and player profiles from
`scripts/update_players.py`.

```powershell
.venv\Scripts\python scripts\update_players.py                          # player profiles (age, draft, career)
.venv\Scripts\python research\snipe_game_model\eda_1_target_baselines.py  # target, noise ceiling, baselines
.venv\Scripts\python research\snipe_game_model\eda_2_model_headroom.py    # model vs baseline, later seasons
.venv\Scripts\python research\snipe_game_model\eda_3_player_traits.py     # age, draft, experience
.venv\Scripts\python -c "from src.snipe.pairs import build_all; build_all()"  # teammate shared ice time
.venv\Scripts\python research\snipe_game_model\model_2_iteration.py      # entry 2 models (~45 min)
.venv\Scripts\python research\snipe_game_model\model_3_slim_tune.py      # entry 3 slim + tune (~30 min, resumable)
.venv\Scripts\python research\snipe_game_model\model_4_fantasy_relevant.py # entry 4 top-300 players (~25 min, resumable)
.venv\Scripts\python research\snipe_game_model\model_5_calibration.py    # entry 5 calibration (~1 min, needs entry 4's predictions)
.venv\Scripts\python research\snipe_game_model\model_6_star_gap.py      # entry 6 star gap (~15 min, resumable)
.venv\Scripts\python -m scripts.update_snipe                            # the app's weekly refit + 14-day forecast
```

When adding to it, add a new "Entry N · date" block under Findings, update the
"Last updated" line and the decision log, and keep earlier entries as they were.

## Adding a report
1. Create `research/<short_name>/` containing `analysis.py` and the finished `index.html`,
   plus `template.html`, `build.py` and `data.json` if the page is built from data.
2. Put a "Published … · Data through …" line near the top of the page.
3. Add a `Research(...)` entry to `RESEARCH` in `src/ui/research_page.py`, with `path`
   pointing at the HTML and an optional `share_url`.

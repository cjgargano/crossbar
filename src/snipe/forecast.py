"""SNIPE forecasts: per-game fantasy points for upcoming games, from the app's game model.

The weekly job (``scripts/update_snipe.py``) does this:

1. **Build the table with upcoming games in it.** Each scheduled game gets a row for
   every skater likely to dress: anyone who played for the team in one of its last
   :data:`LIKELY_GAMES_BACK` games and whose latest game was for that team. The rows get
   features from every completed game before their date, the same way training rows do.
2. **Refit** (at most weekly). Held-out copies of the model, refit each Oct 1 and Jan 1
   from last season on, predict the games up to their next refit; the calibration is fit
   on those out-of-sample predictions (:func:`fit_model`). Then the full model is fit on
   every completed game.
3. **Predict** every game from today on (finished ones too) and save them to ``data/snipe/forecast.parquet``. Each
   run's forecast is also appended to ``data/snipe/forecast_log/`` so it can be scored
   once the games are played.

The app reads the saved forecast, and re-forecasts with the saved model (seconds) whenever
new games reach the store or the day changes (:func:`is_stale`), so SNIPE's form windows
stay as current as Proj pts. It never fits a model itself: refits stay in the weekly job.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd

from src.core.game_store import GameStore
from src.core.nhl_client import NHLClient
from src.snipe.features import build_skater_games
from src.snipe.game_model import GameModel, prepare

ROOT = Path(__file__).resolve().parents[2]
SNIPE_DIR = ROOT / "data" / "snipe"
MODEL_PATH = SNIPE_DIR / "game_model.joblib"
FORECAST_PATH = SNIPE_DIR / "forecast.parquet"
FORECAST_LOG = SNIPE_DIR / "forecast_log"

LIKELY_GAMES_BACK = 5      # a skater counts as on the team if he played one of its last 5 games
REFIT_DAYS = 7             # refit when the saved model is older than this
HORIZON_DAYS = 14


# ---------------------------------------------------------------------- upcoming rows

def likely_skaters(store: GameStore, season: int, games_back: int = LIKELY_GAMES_BACK) -> pd.DataFrame:
    """Skaters expected to dress for each team: team, player_id, name, pos."""
    k = store.load("skaters", season)
    k = k[k["game_type"] == 2].copy()
    k["date"] = pd.to_datetime(k["date"])
    team_dates = k[["team", "date"]].drop_duplicates()
    team_dates["n_back"] = team_dates.groupby("team")["date"].rank(ascending=False, method="dense")
    recent = k.merge(team_dates, on=["team", "date"])
    recent = recent[recent["n_back"] <= games_back]
    latest = k.sort_values("date").groupby("player_id").tail(1)[["player_id", "team"]]
    out = recent.merge(latest, on=["player_id", "team"])   # still with that team
    out = out.sort_values("date").groupby("player_id").tail(1)
    return out[["team", "player_id", "name", "pos"]].reset_index(drop=True)


def scheduled_games(client: NHLClient, store: GameStore, start: date, days: int = HORIZON_DAYS) -> pd.DataFrame:
    """Regular-season games from ``start`` for ``days`` days that aren't in the store yet.

    Games already stored (e.g. an afternoon game that finished today) keep their own rows,
    whose features also come only from earlier dates.
    """
    sched = client.schedule(start, start + timedelta(days=days - 1))
    if sched.empty:
        return sched
    season = max(store.seasons())
    stored = set(store.load("skaters", season)["game_id"])
    return sched[~sched["game_id"].isin(stored)].reset_index(drop=True)


def upcoming_rows(store: GameStore, client: NHLClient, start: date,
                  days: int = HORIZON_DAYS) -> pd.DataFrame:
    """One row per (scheduled game, likely skater), in the shape build_skater_games takes."""
    sched = scheduled_games(client, store, start, days)
    if sched.empty:
        return pd.DataFrame()
    season = max(store.seasons())
    sides = pd.concat([
        pd.DataFrame({"game_id": sched["game_id"], "date": sched["date"], "team": sched["home"],
                      "opp": sched["away"], "home": True}),
        pd.DataFrame({"game_id": sched["game_id"], "date": sched["date"], "team": sched["away"],
                      "opp": sched["home"], "home": False}),
    ], ignore_index=True)
    sides["season"] = season
    sides["date"] = pd.to_datetime(sides["date"])
    return sides.merge(likely_skaters(store, season), on="team")


def build_forecast_table(store: GameStore, client: NHLClient, start: date,
                         days: int = HORIZON_DAYS) -> pd.DataFrame:
    """The training table plus upcoming rows (``upcoming`` True), prepared for the model.

    ``forecast_rows`` marks the rows to predict: every game dated ``start`` or later.
    """
    up = upcoming_rows(store, client, start, days)
    df = build_skater_games(store, upcoming=up if len(up) else None)
    if "upcoming" not in df:
        df["upcoming"] = False
    # The table counts only completed games; number each team's upcoming games in order.
    fut = df["upcoming"]
    if fut.any():
        order = df.loc[fut].groupby("team")["date"].rank(method="dense") - 1
        df.loc[fut, "game_no"] = df.loc[fut, "game_no"] + order
    df = prepare(df)
    df["forecast_rows"] = df["date"] >= pd.Timestamp(start)
    return df


# ---------------------------------------------------------------------- fitting

def training_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Completed games with a current projection (the rows the model was tested on), before the
    forecast window, so a game the forecast covers is never also in training."""
    past = ~df["forecast_rows"] if "forecast_rows" in df else ~df["upcoming"]
    return df[past & ~df["upcoming"] & df["base_fp"].notna() & df["y_fp"].notna()]


def calibration_cuts(today: date, last_season_start: date) -> list[pd.Timestamp]:
    """Refit dates for the held-out calibration models: every Oct 1 and Jan 1 from the start
    of last season up to two weeks before ``today`` (the walk-forward schedule of entry 4)."""
    cuts = []
    for y in range(last_season_start.year, today.year + 1):
        for m, d in ((10, 1), (1, 1)):
            c = date(y + (m == 1), m, d)
            if last_season_start - timedelta(days=30) <= c <= today - timedelta(days=14):
                cuts.append(pd.Timestamp(c))
    return sorted(set(cuts))


def fit_model(df: pd.DataFrame, today: date, log=print) -> GameModel:
    """Fit the calibration out of sample, then the full model (see the module docstring).

    The calibration needs predictions for games the model hadn't seen. As in the research
    (entries 4-6), held-out models are refit on Oct 1 and Jan 1 from last season on, each
    predicting the games up to the next refit: over a year of out-of-sample games. (A
    6-week window alone was too short: it under-weighted the rating and left stars low.)
    """
    done = training_rows(df)
    seasons = sorted(done["season"].unique())
    last_start = done.loc[done["season"] == seasons[-2], "date"].min().date() if len(seasons) > 1 \
        else done["date"].min().date()
    cuts = calibration_cuts(today, last_start)
    ends = cuts[1:] + [pd.Timestamp(today)]
    rows, raws = [], []
    for cut, end in zip(cuts, ends):
        train, test = done[done["date"] < cut], done[(done["date"] >= cut) & (done["date"] < end)]
        if len(test) == 0 or len(train) == 0:
            continue
        log(f"calibration model {cut:%Y-%m-%d}: train {len(train):,} games, predict {len(test):,}")
        rows.append(test)
        raws.append(GameModel.fit(train).predict_raw(test))
    log(f"full model: train {len(done):,} games")
    model = GameModel.fit(done)
    a, b, c = model.set_calibration(pd.concat(rows), pd.concat(raws))
    log(f"calibration on {sum(map(len, rows)):,} out-of-sample games: a {a:+.3f}, b {b:.3f}, c {c:.3f}")
    return model


@dataclass
class SavedModel:
    model: GameModel
    fitted: datetime
    trained_through: date


def save_model(saved: SavedModel, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(saved, path)


def load_model(path: Path = MODEL_PATH) -> SavedModel | None:
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:   # a model saved by older code
        return None


# ---------------------------------------------------------------------- forecasts

FORECAST_COLUMNS = ["game_id", "date", "team", "opp", "home", "player_id", "name", "pos",
                    "snipe_fp", "snipe_raw", "base_fp", "base_adj_fp", "rating"]


def forecast(model: GameModel, df: pd.DataFrame) -> pd.DataFrame:
    """Calibrated predictions for the rows to forecast (games from the start date on)."""
    rows = df[df["forecast_rows"]].copy()
    if rows.empty:
        return pd.DataFrame(columns=FORECAST_COLUMNS)
    rows["snipe_raw"] = model.predict_raw(rows)
    rows["snipe_fp"] = model.predict(rows)
    return rows[FORECAST_COLUMNS].reset_index(drop=True)


def save_forecast(fc: pd.DataFrame, saved: SavedModel, made: datetime, start: date,
                  store_version: float) -> Path:
    """Write the live forecast and append a copy to the log.

    ``start`` (the first forecast date) and ``store_version`` (the game store it was built
    from) let the app tell when the forecast is out of date (:func:`is_stale`).
    """
    fc = fc.copy()
    fc["made_at"] = pd.Timestamp(made)
    fc["model_fitted"] = pd.Timestamp(saved.fitted)
    fc["start_date"] = pd.Timestamp(start)
    fc["store_version"] = float(store_version)
    SNIPE_DIR.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(FORECAST_PATH, index=False)
    FORECAST_LOG.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(FORECAST_LOG / f"{made:%Y%m%d_%H%M}.parquet", index=False)
    return FORECAST_PATH


def load_forecast(path: Path = FORECAST_PATH) -> pd.DataFrame | None:
    """The latest saved forecast, or None if the job hasn't run."""
    if not path.exists():
        return None
    fc = pd.read_parquet(path)
    fc["date"] = pd.to_datetime(fc["date"]).dt.date
    return fc


def is_stale(fc: pd.DataFrame | None, store_version: float, today: date) -> bool:
    """True if the forecast predates the store's latest games or was made on an earlier day."""
    if fc is None or "store_version" not in fc or fc.empty:
        return True
    return (float(fc["store_version"].iloc[0]) != float(store_version)
            or pd.Timestamp(fc["start_date"].iloc[0]).date() != today)


def needs_refit(saved: SavedModel | None, now: datetime) -> bool:
    return saved is None or (now - saved.fitted) > timedelta(days=REFIT_DAYS)


def run(today: date | None = None, refit: bool = False, days: int = HORIZON_DAYS,
        store: GameStore | None = None, client: NHLClient | None = None, log=print,
        allow_refit: bool = True) -> pd.DataFrame | None:
    """Build, refit if due, forecast and save. Returns the forecast.

    With ``allow_refit=False`` (the app) it only forecasts with the saved model, however
    old, and returns None if there is no saved model.
    """
    now = datetime.now()
    today = today or now.date()
    store, client = store or GameStore(), client or NHLClient()
    saved = load_model()
    if saved is None and not allow_refit:
        return None
    store_version = store.version()
    df = build_forecast_table(store, client, today, days)
    log(f"table {len(df):,} rows, {int(df['upcoming'].sum()):,} upcoming skater-games")
    if allow_refit and (refit or needs_refit(saved, now)):
        model = fit_model(df, today, log)
        last = training_rows(df)["date"].max()
        saved = SavedModel(model=model, fitted=now, trained_through=last.date())
        save_model(saved)
    else:
        log(f"using the model fitted {saved.fitted:%Y-%m-%d %H:%M} (refits after {REFIT_DAYS} days)")
    fc = forecast(saved.model, df)
    save_forecast(fc, saved, now, today, store_version)
    log(f"saved {len(fc):,} predictions for {fc['date'].nunique() if len(fc) else 0} dates")
    return fc


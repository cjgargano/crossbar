"""Per-game modelling table for skaters: one row per skater per regular-season game.

The target is the fantasy points he scored in that game under the league's scoring.
Every feature on a row uses only games played **before** that game's date, so the
table can be used to fit and test models honestly (fit on earlier seasons, score
on later ones).

Feature groups (column prefixes):

* windows of the player's own games: ``s_`` season to date, ``l30_`` / ``l14_`` the
  last 30 / 14 days, ``g10_`` his last 10 games (across seasons), ``ps_`` the
  previous season, ``c_`` every stored game before this one. Each window has games
  played (``GP``), fantasy points per game, ice time, power-play share, shooting and
  shot-quality rates, hits and blocks, and 5v5 on-ice shares.
* ``base_fp`` - the app's current projection (70/20/10 season / L30 / L14 FP per
  game), and ``base_adj_fp`` - the same with the opponent matchup adjustment. These
  are the baselines a model has to beat.
* ``tm_`` his team and ``op_`` his opponent, season to date and last 14 days: goals,
  shots, 5v5 shot share, power play and penalty kill, plus rest days.
* game context: home/away, back-to-back, game number in the season.
* ``og_`` the opposing starting goalie (:func:`add_opp_goalie`), ``ab_`` return from
  an absence (:func:`add_absence`) and ``lm_`` linemates, power-play mates and
  missing teammates (:func:`add_teammates`). The starting goalies and tonight's
  lineups are usually known before puck drop (morning skates, confirmed starters),
  so these use tonight's actual starters and dressed players.
  They are research-only: the app's model (:mod:`src.snipe.game_model`) leaves them
  out, because they added ~0.001 in ranking and the app has no reliable starter feed.

Player traits (age, draft position, NHL experience) come from
:mod:`src.snipe.player_bio` and are joined by :func:`add_bio`. They added little to
the per-game model and are kept for the season-long (draft) model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.game_store import GameStore
from src.puck.matchups import INDEX_WEIGHTS, skater_effect
from src.puck.player_form import BLEND_WEIGHTS, MIN_GP, OFFENSE_STATS
from src.puck.scoring import LEAGUE_SCORING

# Counting columns summed over each window of a player's games.
PLAYER_SUMS = ["GP", "fp", "off_fp", "G", "A", "PPP", "SOG", "HIT", "BLK", "PM", "toi_sec", "es_sec", "pp_sec",
               "team_pp_sec", "iCF", "iFF", "iHDCF", "CF_5v5", "CA_5v5", "HDCF_5v5", "HDCA_5v5", "GF_5v5",
               "GA_5v5"]
TEAM_SUMS = ["GP", "GF", "GA", "SF", "SA", "CF_5v5", "CA_5v5", "HDCF_5v5", "HDCA_5v5", "PPG", "pp_opps",
             "PPGA", "pk_opps"]
DAY = np.timedelta64(1, "D")


# ---------------------------------------------------------------------- window sums

def _window_sums(df: pd.DataFrame, key: str, cols: list[str], start: np.ndarray,
                 end: np.ndarray | None = None) -> pd.DataFrame:
    """Sums of ``cols`` over each row's earlier rows of the same ``key`` dated on/after ``start``.

    ``df`` must be sorted by (key, date). The window is [start, end), where ``end`` defaults
    to the row's own date (games on that date are excluded). An earlier ``end`` freezes an
    upcoming game's windows at the forecast date.
    """
    codes = pd.factorize(df[key])[0].astype(np.int64)
    days = (df["date"].values.astype("datetime64[D]") - np.datetime64("2000-01-01")).astype(np.int64)
    k = codes * 100_000 + days
    k_start = codes * 100_000 + (start.astype("datetime64[D]") - np.datetime64("2000-01-01")).astype(np.int64)
    lo = np.searchsorted(k, k_start, side="left")
    if end is None:
        k_end = k
    else:
        k_end = codes * 100_000 + (end.astype("datetime64[D]") - np.datetime64("2000-01-01")).astype(np.int64)
    hi = np.searchsorted(k, k_end, side="left")
    vals = df[cols].to_numpy(dtype=float)
    cs = np.vstack([np.zeros((1, len(cols))), np.nancumsum(vals, axis=0)])
    return pd.DataFrame(cs[hi] - cs[lo], columns=cols, index=df.index)


def _last_n_sums(df: pd.DataFrame, key: str, cols: list[str], n: int) -> pd.DataFrame:
    """Sums over each row's previous ``n`` rows of the same ``key`` (df sorted by key, date)."""
    pos = np.arange(len(df))
    first = df.groupby(key, sort=False).cumcount().to_numpy()
    lo = np.maximum(pos - n, pos - first)
    vals = df[cols].to_numpy(dtype=float)
    cs = np.vstack([np.zeros((1, len(cols))), np.nancumsum(vals, axis=0)])
    return pd.DataFrame(cs[pos] - cs[lo], columns=cols, index=df.index)


def _window_end(df: pd.DataFrame) -> np.ndarray:
    """Where each row's windows end: its date, or for upcoming games the forecast date
    (the first upcoming date), so a game two weeks out uses the same form as tonight's."""
    dates = df["date"].to_numpy()
    if "upcoming" not in df or not df["upcoming"].any():
        return dates
    asof = df.loc[df["upcoming"], "date"].min().to_datetime64()
    return np.where(df["upcoming"].to_numpy(), np.minimum(dates, asof), dates)


def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.where(b > 0)


def _player_rates(w: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Per-game, per-60 and share rates from a window's sums."""
    gp, toi = w["GP"], w["toi_sec"] / 3600.0
    out = {
        "GP": gp,
        "fp_pg": _ratio(w["fp"], gp),
        "off_share": _ratio(w["off_fp"], w["fp"]),
        "toi_pg": _ratio(w["toi_sec"] / 60, gp),
        "pp_toi_pg": _ratio(w["pp_sec"] / 60, gp),
        "pp_share": _ratio(w["pp_sec"], w["team_pp_sec"]),
        "G_pg": _ratio(w["G"], gp),
        "A_pg": _ratio(w["A"], gp),
        "PPP_pg": _ratio(w["PPP"], gp),
        "SOG_pg": _ratio(w["SOG"], gp),
        "HIT_pg": _ratio(w["HIT"], gp),
        "BLK_pg": _ratio(w["BLK"], gp),
        "PM_pg": _ratio(w["PM"], gp),
        "P60": _ratio(w["G"] + w["A"], toi),
        "iCF60": _ratio(w["iCF"], toi),
        "iHDCF60": _ratio(w["iHDCF"], toi),
        "SOG60": _ratio(w["SOG"], toi),
        "sh_pct": _ratio(w["G"], w["SOG"]),
        "CF_pct": _ratio(w["CF_5v5"], w["CF_5v5"] + w["CA_5v5"]),
        "HDCF_pct": _ratio(w["HDCF_5v5"], w["HDCF_5v5"] + w["HDCA_5v5"]),
        "GF_pct": _ratio(w["GF_5v5"], w["GF_5v5"] + w["GA_5v5"]),
    }
    return pd.DataFrame({f"{prefix}{k}": v for k, v in out.items()})


# ---------------------------------------------------------------------- teams

def _team_table(store: GameStore, seasons: list[int], upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    """Team-game rows with the opponent's power-play numbers attached (for PK).

    ``upcoming`` (game_id, date, season, team, opp, home) adds placeholder rows for games
    not yet played: zero stats and GP 0, so they only receive features.
    """
    frames = []
    for s in seasons:
        t = store.load("teams", s)
        frames.append(t[t["game_type"] == 2])
    t = pd.concat(frames, ignore_index=True)
    t["date"] = pd.to_datetime(t["date"])
    opp = t[["game_id", "team", "PPG", "pp_opps"]].rename(columns={"team": "opp", "PPG": "PPGA", "pp_opps": "pk_opps"})
    t = t.merge(opp, on=["game_id", "opp"], how="left")
    t["GP"] = 1
    t["upcoming"] = False
    if upcoming is not None and len(upcoming):
        up = upcoming[["game_id", "date", "season", "team", "opp", "home"]].copy()
        up["date"] = pd.to_datetime(up["date"])
        for c in TEAM_SUMS:
            up[c] = 0
        up["game_type"] = 2
        up["upcoming"] = True
        t = pd.concat([t, up], ignore_index=True)
    return t.sort_values(["team", "date"], ignore_index=True)


def team_features(store: GameStore, seasons: list[int], upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    """Season-to-date and last-14-day team rates before each team-game, plus rest days."""
    t = _team_table(store, seasons, upcoming)
    season_start = t.groupby("season")["date"].transform("min").to_numpy()
    end = _window_end(t)
    out = t[["game_id", "team", "date", "season"]].copy()
    for prefix, start in [("s_", season_start),
                          ("l30_", np.maximum(season_start, end - 30 * DAY)),
                          ("l14_", np.maximum(season_start, end - 14 * DAY))]:
        w = _window_sums(t, "team", TEAM_SUMS, start, end)
        out[f"{prefix}GP"] = w["GP"]
        out[f"{prefix}GF_pg"] = _ratio(w["GF"], w["GP"])
        out[f"{prefix}GA_pg"] = _ratio(w["GA"], w["GP"])
        if prefix != "l30_":
            out[f"{prefix}SF_pg"] = _ratio(w["SF"], w["GP"])
            out[f"{prefix}SA_pg"] = _ratio(w["SA"], w["GP"])
            out[f"{prefix}CF_pct"] = _ratio(w["CF_5v5"], w["CF_5v5"] + w["CA_5v5"])
            out[f"{prefix}HDCF_pct"] = _ratio(w["HDCF_5v5"], w["HDCF_5v5"] + w["HDCA_5v5"])
            out[f"{prefix}PP_pct"] = _ratio(w["PPG"], w["pp_opps"])
            out[f"{prefix}PK_pct"] = 1 - _ratio(w["PPGA"], w["pk_opps"])
            out[f"{prefix}PPO_pg"] = _ratio(w["pp_opps"], w["GP"])
            out[f"{prefix}TSH_pg"] = _ratio(w["pk_opps"], w["GP"])
    prev = t.groupby("team")["date"].shift(1)
    out["rest_days"] = ((t["date"] - prev).dt.days - 1).where(t["season"] == t.groupby("team")["season"].shift(1))

    # League-relative goals indexes as the app builds them (70/20/10), and the skater effect.
    for col in ("GF", "GA"):
        idx = 0.0
        for label, w in INDEX_WEIGHTS.items():
            p = {"season": "s_", "L30": "l30_", "L14": "l14_"}[label]
            rate = out[f"{p}{col}_pg"].fillna(out[f"s_{col}_pg"])
            league = rate.groupby(out["date"]).transform("mean")  # teams' rates entering that date
            idx = idx + w * rate / league
        out[f"{col.lower()}_index"] = idx
    out["skater_effect"] = skater_effect(out["ga_index"], out["s_GP"])
    return out


# ---------------------------------------------------------------------- skaters

def _skater_games(store: GameStore, seasons: list[int], upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    frames = []
    for s in seasons:
        k = store.load("skaters", s)
        frames.append(k[k["game_type"] == 2])
    k = pd.concat(frames, ignore_index=True)
    k["date"] = pd.to_datetime(k["date"])
    k["GP"] = 1
    k["fp"] = LEAGUE_SCORING.skater_fp(k)
    off = {s: v for s, v in LEAGUE_SCORING.skater.items() if s in OFFENSE_STATS}
    k["off_fp"] = sum(k[s] * v for s, v in off.items())
    k["upcoming"] = False
    if upcoming is not None and len(upcoming):
        up = upcoming[["game_id", "date", "season", "team", "opp", "home", "player_id", "name", "pos"]].copy()
        up["date"] = pd.to_datetime(up["date"])
        stat_cols = [c for c in k.columns if c not in up.columns and k[c].dtype.kind in "fiub" and c != "upcoming"]
        for c in stat_cols:
            up[c] = 0
        up["game_type"] = 2
        up["upcoming"] = True
        k = pd.concat([k, up], ignore_index=True)
    return k.sort_values(["player_id", "date"], ignore_index=True)


def build_skater_games(store: GameStore | None = None, seasons: list[int] | None = None,
                       upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    """The per-game modelling table (see the module docstring).

    ``upcoming`` adds rows for games not yet played (game_id, date, season, team, opp,
    home, player_id, name, pos): they get features from every completed game before
    their date, an ``upcoming`` flag, and blank targets. Each team's upcoming games
    are taken from these rows.
    """
    store = store or GameStore()
    seasons = seasons or store.seasons()
    k = _skater_games(store, seasons, upcoming)
    dates = _window_end(k)
    season_start = k.groupby("season")["date"].transform("min").to_numpy()
    # Windows as the app defines them: L30 = the 30 days before the game, within the season.
    # (g10_ counts rows, so for upcoming games it also counts earlier upcoming rows; the app
    # model doesn't use it.)
    windows = {
        "s_": _window_sums(k, "player_id", PLAYER_SUMS, season_start, dates),
        "l30_": _window_sums(k, "player_id", PLAYER_SUMS, np.maximum(season_start, dates - 30 * DAY), dates),
        "l14_": _window_sums(k, "player_id", PLAYER_SUMS, np.maximum(season_start, dates - 14 * DAY), dates),
        "g10_": _last_n_sums(k, "player_id", PLAYER_SUMS, 10),
        "c_": _window_sums(k, "player_id", PLAYER_SUMS, np.full(len(k), np.datetime64("1900-01-01")), dates),
    }
    keep = ["game_id", "date", "season", "team", "opp", "home", "player_id", "name", "pos",
            "fp", "off_fp", "G", "A", "PPP", "SHP", "GWG", "SOG", "HIT", "BLK", "PM", "toi_sec", "pp_sec"]
    out = k[keep].rename(columns={c: f"y_{c}" for c in keep[9:]}).copy()
    out["upcoming"] = k["upcoming"].to_numpy()
    out.loc[out["upcoming"], [f"y_{c}" for c in keep[9:]]] = np.nan
    out = pd.concat([out] + [_player_rates(w, p) for p, w in windows.items()], axis=1)

    # Previous season, joined by player.
    ps = k.groupby(["player_id", "season"])[PLAYER_SUMS].sum()
    ps = _player_rates(ps, "ps_").reset_index()
    ps["season"] = ps["season"] + 10001  # 20232024 -> 20242025
    out = out.merge(ps, on=["player_id", "season"], how="left")

    # The app's projection: 70/20/10 of the windows that meet their minimum games.
    num = den = 0.0
    for label, w in BLEND_WEIGHTS.items():
        p = {"season": "s_", "L30": "l30_", "L14": "l14_"}[label]
        ok = out[f"{p}GP"] >= MIN_GP.get(label, 1)
        num = num + out[f"{p}fp_pg"].where(ok).fillna(0.0) * w
        den = den + ok * w
    out["base_fp"] = num / den.where(den > 0)

    # Team and opponent context.
    up_teams = None
    if upcoming is not None and len(upcoming):
        up_teams = upcoming.drop_duplicates(["game_id", "team"])[["game_id", "date", "season", "team", "opp", "home"]]
    tf = team_features(store, seasons, up_teams)
    tcols = [c for c in tf.columns if c not in ("date", "season")]
    out = out.merge(tf[tcols].add_prefix("tm_").rename(columns={"tm_game_id": "game_id", "tm_team": "team"}),
                    on=["game_id", "team"], how="left")
    out = out.merge(tf[tcols].add_prefix("op_").rename(columns={"op_game_id": "game_id", "op_team": "opp"}),
                    on=["game_id", "opp"], how="left")
    out["base_adj_fp"] = out["base_fp"] * (1 + out["s_off_share"].fillna(0).clip(0, 1)
                                           * out["op_skater_effect"].fillna(0))
    out["game_no"] = out["tm_s_GP"] + 1
    out["b2b"] = (out["tm_rest_days"] == 0).astype(float).where(out["tm_rest_days"].notna())
    out["home"] = out["home"].astype(int)
    return out


def add_bio(games: pd.DataFrame, bio: pd.DataFrame, career: pd.DataFrame) -> pd.DataFrame:
    """Join age, draft position, size and NHL experience (as of each game) onto the table."""
    b = bio[["player_id", "birth_date", "height_in", "weight_lb", "shoots", "draft_year", "draft_round",
             "draft_overall"]].copy()
    out = games.merge(b, on="player_id", how="left")
    out["age"] = (out["date"] - pd.to_datetime(out["birth_date"])).dt.days / 365.25
    start_year = out["season"] // 10000
    out["yrs_since_draft"] = start_year - out["draft_year"].astype("float")
    out["undrafted"] = out["draft_overall"].isna().astype(int)

    # NHL regular-season games before the first stored season, from the career lines.
    first = int(games["season"].min())
    nhl = career[(career["league"] == "NHL") & (career["game_type"] == 2) & (career["season"] < first)]
    pre = nhl.groupby("player_id").agg(pre_GP=("GP", "sum"), pre_seasons=("season", "nunique"))
    out = out.merge(pre, on="player_id", how="left")
    out[["pre_GP", "pre_seasons"]] = out[["pre_GP", "pre_seasons"]].fillna(0)
    out["nhl_GP"] = out["pre_GP"] + out["c_GP"]        # career NHL games before this one
    stored_seasons = out.groupby("player_id")["season"].transform(lambda s: s.rank(method="dense")) - 1
    out["nhl_seasons"] = out["pre_seasons"] + stored_seasons  # NHL seasons before this one
    return out.drop(columns=["birth_date"])


# ---------------------------------------------------------------------- opposing goalie

LEAGUE_SVP, LEAGUE_HD_SVP = 0.900, 0.800   # priors for shrinking goalie save %
SVP_PRIOR_SHOTS, HD_PRIOR_SHOTS = 1500, 300


def add_opp_goalie(games: pd.DataFrame, store: GameStore, seasons: list[int] | None = None) -> pd.DataFrame:
    """Join the opposing starting goalie's save % before the game (shrunk toward the league norm)."""
    seasons = seasons or store.seasons()
    g = pd.concat([store.load("goalies", s) for s in seasons], ignore_index=True)
    g = g[g["game_type"] == 2].copy()
    g["date"] = pd.to_datetime(g["date"])
    g["GP"] = 1
    g = g.sort_values(["player_id", "date"], ignore_index=True)
    cols = ["GP", "SA", "GA", "hd_SA", "hd_GA"]
    start_s = g.groupby("season")["date"].transform("min").to_numpy()
    ws = _window_sums(g, "player_id", cols, start_s)
    wc = _window_sums(g, "player_id", cols, np.full(len(g), np.datetime64("1900-01-01")))
    out = g[["game_id", "team", "player_id", "GS"]].copy()
    out["og_c_GP"] = wc["GP"]
    out["og_c_svp"] = (wc["SA"] - wc["GA"] + SVP_PRIOR_SHOTS * LEAGUE_SVP) / (wc["SA"] + SVP_PRIOR_SHOTS)
    out["og_s_svp"] = (ws["SA"] - ws["GA"] + SVP_PRIOR_SHOTS / 3 * LEAGUE_SVP) / (ws["SA"] + SVP_PRIOR_SHOTS / 3)
    out["og_c_hd_svp"] = (wc["hd_SA"] - wc["hd_GA"] + HD_PRIOR_SHOTS * LEAGUE_HD_SVP) / (wc["hd_SA"] + HD_PRIOR_SHOTS)
    starters = out[out["GS"] == 1].drop(columns=["GS", "player_id"]).rename(columns={"team": "opp"})
    starters = starters.drop_duplicates(["game_id", "opp"])
    return games.merge(starters, on=["game_id", "opp"], how="left")


# ---------------------------------------------------------------------- absences

def add_absence(games: pd.DataFrame) -> pd.DataFrame:
    """Team games missed right before this game, and games played since his last 3+ game absence."""
    df = games.sort_values(["player_id", "date"]).copy()
    prev_no = df.groupby("player_id")["game_no"].shift(1)
    same = (df.groupby("player_id")["team"].shift(1) == df["team"]) & \
           (df.groupby("player_id")["season"].shift(1) == df["season"])
    df["ab_missed"] = (df["game_no"] - prev_no - 1).where(same).clip(lower=0)
    back = (df["ab_missed"] >= 3).astype(int)
    stint = back.groupby(df["player_id"]).cumsum()
    since = df.groupby([df["player_id"], stint]).cumcount()
    df["ab_games_back"] = since.where(stint > 0).clip(upper=10)  # 0 = first game back; NaN = no absence yet
    df["ab_first_back"] = ((df["ab_missed"] >= 3) & same).astype(int)
    return df.sort_index()


# ---------------------------------------------------------------------- teammates

LINEMATE_GAMES_BACK = 5
PRIOR_HOURS, PRIOR_PP_HOURS = 5.0, 2.0   # shrink teammates' scoring rates toward the league mean


def _shrunk_rates(games: pd.DataFrame) -> pd.DataFrame:
    """Each player's career-to-date scoring per 60 (all situations) and PPP per PP-60, shrunk."""
    gp = games["c_GP"]
    hours = (games["c_toi_pg"] * gp / 60).fillna(0)
    pts = ((games["c_G_pg"] + games["c_A_pg"]) * gp).fillna(0)
    pp_hours = (games["c_pp_toi_pg"] * gp / 60).fillna(0)
    ppp = (games["c_PPP_pg"] * gp).fillna(0)
    lg_p60 = pts.sum() / hours.sum()
    lg_ppp60 = ppp.sum() / pp_hours.sum()
    return pd.DataFrame({
        "q_p60": (pts + PRIOR_HOURS * lg_p60) / (hours + PRIOR_HOURS),
        "q_ppp60": (ppp + PRIOR_PP_HOURS * lg_ppp60) / (pp_hours + PRIOR_PP_HOURS),
        "q_fp": games["s_fp_pg"].fillna(games["c_fp_pg"]),
    }, index=games.index)


def add_teammates(games: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Linemate and power-play-mate quality (mates dressed tonight), and who is missing.

    Shared ice time comes from each player's previous ``LINEMATE_GAMES_BACK`` games.

    * ``lm_es_q`` / ``lm_pp_q``: tonight's dressed teammates' scoring rates, weighted by
      the 5-on-5 / power-play time he has recently shared with each.
    * ``lm_es_missing`` / ``lm_pp_missing``: share of his recent 5-on-5 / PP shared time
      that was with teammates who aren't playing tonight.
    * ``lm_team_out_fp``: FP per game (season) of his team's recent regulars (3+ of the
      team's last 5 games) who aren't playing tonight.
    """
    df = games.sort_values(["player_id", "date"]).copy()
    df["k"] = df.groupby("player_id").cumcount()
    q = _shrunk_rates(df)
    df = df.join(q)
    gk = df[["player_id", "game_id", "k"]]

    # Each pair-game contributes to the player's next LINEMATE_GAMES_BACK games.
    p = pairs.merge(gk, on=["player_id", "game_id"], how="inner")[["player_id", "mate_id", "k", "es_s", "pp_s"]]
    p = p[p["mate_id"].isin(df["player_id"].unique())]          # skaters only (drops goalies)
    spread = pd.concat([p.assign(k=p["k"] + j) for j in range(1, LINEMATE_GAMES_BACK + 1)], ignore_index=True)
    spread = spread.groupby(["player_id", "k", "mate_id"], as_index=False)[["es_s", "pp_s"]].sum()
    spread = spread.merge(gk, on=["player_id", "k"], how="inner")  # target game

    tonight = df[["game_id", "team", "player_id", "q_p60", "q_ppp60"]].rename(
        columns={"player_id": "mate_id", "team": "mate_team"})
    spread = spread.merge(tonight, on=["game_id", "mate_id"], how="left")
    team_of = df.set_index(["player_id", "game_id"])["team"]
    spread["team"] = team_of.reindex(pd.MultiIndex.from_frame(spread[["player_id", "game_id"]])).to_numpy()
    spread["dressed"] = spread["mate_team"] == spread["team"]

    d = spread[spread["dressed"]]
    agg = pd.DataFrame({
        "es_w": d.groupby(["player_id", "game_id"])["es_s"].sum(),
        "es_q": (d["es_s"] * d["q_p60"]).groupby([d["player_id"], d["game_id"]]).sum(),
        "pp_w": d.groupby(["player_id", "game_id"])["pp_s"].sum(),
        "pp_q": (d["pp_s"] * d["q_ppp60"]).groupby([d["player_id"], d["game_id"]]).sum(),
    })
    tot = spread.groupby(["player_id", "game_id"])[["es_s", "pp_s"]].sum()
    agg = agg.join(tot, how="right").fillna({"es_w": 0, "pp_w": 0, "es_q": 0, "pp_q": 0})
    feats = pd.DataFrame({
        "lm_es_q": agg["es_q"] / agg["es_w"].where(agg["es_w"] > 0),
        "lm_pp_q": agg["pp_q"] / agg["pp_w"].where(agg["pp_w"] > 600),   # needs 10+ PP minutes together
        "lm_es_missing": 1 - agg["es_w"] / agg["es_s"].where(agg["es_s"] > 0),
        "lm_pp_missing": 1 - agg["pp_w"] / agg["pp_s"].where(agg["pp_s"] > 600),
    }).reset_index()
    df = df.merge(feats, on=["player_id", "game_id"], how="left")

    # Team regulars missing tonight: played 3+ of the team's previous 5 games.
    tg = df[["team", "game_no", "season", "player_id", "q_fp"]]
    rows = []
    for j in range(1, 6):
        x = tg.copy()
        x["game_no"] = x["game_no"] + j
        rows.append(x)
    recent = pd.concat(rows).groupby(["team", "season", "game_no", "player_id"]).agg(n=("q_fp", "size"), q=("q_fp", "last"))
    recent = recent[recent["n"] >= 3].reset_index()
    played = df[["team", "season", "game_no", "player_id"]].assign(playing=1)
    recent = recent.merge(played, on=["team", "season", "game_no", "player_id"], how="left")
    out = recent[recent["playing"].isna()].groupby(["team", "season", "game_no"])["q"].sum().rename("lm_team_out_fp")
    df = df.merge(out.reset_index(), on=["team", "season", "game_no"], how="left")
    df["lm_team_out_fp"] = df["lm_team_out_fp"].fillna(0.0)
    return df.drop(columns=["k", "q_p60", "q_ppp60", "q_fp"])

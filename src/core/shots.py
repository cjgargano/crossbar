"""Shot attempts from the play-by-play: location, danger, game state and who was on the ice.

Every unblocked or blocked attempt (goal, shot on goal, missed shot, blocked shot) in a
game becomes one row. Shootout attempts are left out. The rows feed:

* the store's ``shots`` table (one row per attempt, for shot-quality / expected-goals
  models later),
* individual attempt counts per skater (iCF, iFF, missed, blocked),
* on-ice 5-on-5 shot shares per skater (Corsi, Fenwick, shots, goals, high-danger),
* shots and goals faced by danger level per goalie, and team shot shares.

Coordinates
    The feed's x runs -100..100 along the rink (goal lines at about ±89) and y
    -42.5..42.5 across it. Each attempt is flipped so the shooting team attacks toward
    +x, using ``homeTeamDefendingSide`` (falling back to the sign of x). The net is at
    (89, 0). Distances are in feet.

Danger (see :func:`danger_level`)
    **High**: from the inner slot (within 20 ft of the goal line, between the posts
    extended about 9 ft either side of centre), within 10 ft of the net from any angle
    (wraparounds, jams from below the goal line), or a rebound. **Medium**: the rest of the
    slot out to the top of the circles, between the faceoff dots (x ≥ 54, |y| ≤ 22).
    **Low**: everything else. x, y, distance, angle and the rebound / rush flags are kept,
    so the definition can be changed without downloading again. **Blocked attempts get
    no danger level** (``danger`` is empty): the location the feed records for them isn't
    reliable, so high-danger counts (iHDCF, HDCF/HDCA) cover unblocked attempts only, as
    public expected-goals models do. That gives about 12 high-danger attempts per team per
    game, 12% of which are goals.

Strength (from the event's situation code)
    ``5v5``, ``PP`` / ``SH`` (more / fewer skaters, a pulled goalie's extra attacker not
    counting), ``EV`` (other even strength: 4-on-4, 3-on-3), ``EN`` (the defending net was
    empty).

Each attempt's team comes from the shooter's roster entry, not the event's owner field,
which the feed fills inconsistently for blocked shots.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.core.strength import OnIce

ATTEMPT_TYPES = {"goal": "goal", "shot-on-goal": "shot", "missed-shot": "miss", "blocked-shot": "block"}

NET_X = 89.0
BLUE_LINE_X = 25.0
REBOUND_SECONDS = 3      # an attempt this soon after the same team's previous attempt is a rebound
RUSH_SECONDS = 4         # ... after any event outside the shooting team's offensive zone is a rush
HIGH_DANGER_X = 69.0     # within 20 ft of the goal line
HIGH_DANGER_Y = 9.0      # about the posts extended
MEDIUM_DANGER_X = 54.0   # top of the circles
MEDIUM_DANGER_Y = 22.0   # the faceoff dots
CLOSE_RANGE_FT = 10.0    # any attempt this close to the net is high danger

SHOT_COLUMNS = ["period", "second", "team", "opp", "home", "shooter_id", "goalie_id", "blocker_id", "event",
                "shot_type", "x", "y", "distance", "angle", "danger", "rebound", "rush", "strength",
                "skaters_for", "skaters_against", "empty_net"]


def danger_level(x: float, y: float, rebound: bool) -> str:
    """'high', 'medium' or 'low' from normalised coordinates (attacking toward +x)."""
    if np.isnan(x) or np.isnan(y):
        return "high" if rebound else "low"
    if rebound or math.hypot(NET_X - x, y) <= CLOSE_RANGE_FT or (HIGH_DANGER_X <= x <= NET_X + 2
                                                                 and abs(y) <= HIGH_DANGER_Y):
        return "high"
    if MEDIUM_DANGER_X <= x <= NET_X + 2 and abs(y) <= MEDIUM_DANGER_Y:
        return "medium"
    return "low"


def _situation(code: str, shooter_home: bool) -> tuple[str, float, float, bool]:
    """(strength, skaters for, skaters against, empty net) from a four-digit situation code.

    The code reads: away goalie in net (1/0), away skaters, home skaters, home goalie in net.
    """
    if not code or len(code) != 4 or not code.isdigit():
        return "", np.nan, np.nan, False
    away_g, away_sk, home_sk, home_g = (int(c) for c in code)
    own_sk, opp_sk, own_g, opp_g = ((home_sk, away_sk, home_g, away_g) if shooter_home
                                    else (away_sk, home_sk, away_g, home_g))
    if not opp_g:
        return "EN", own_sk, opp_sk, True
    own_eff, opp_eff = own_sk - (1 - own_g), opp_sk
    if own_eff > opp_eff:
        strength = "PP"
    elif own_eff < opp_eff:
        strength = "SH"
    else:
        strength = "5v5" if own_eff == 5 else "EV"
    return strength, own_sk, opp_sk, False


def _second(play: dict[str, Any]) -> int:
    period = int(play.get("periodDescriptor", {}).get("number", 1))
    clock = str(play.get("timeInPeriod") or "0:00")
    minutes, _, secs = clock.partition(":")
    return (period - 1) * 1200 + int(minutes or 0) * 60 + int(secs or 0)


def parse_attempts(pbp: dict[str, Any], team_of: dict[int, str], home: str) -> pd.DataFrame:
    """One row per shot attempt in a game (shootout excluded).

    Args:
        pbp: :meth:`NHLClient.play_by_play` response.
        team_of: player_id -> team abbreviation (from the boxscore).
        home: Home team abbreviation.

    Returns:
        Columns :data:`SHOT_COLUMNS` (empty frame with those columns if none).
    """
    teams = sorted(set(team_of.values()))
    plays = [p for p in pbp.get("plays", []) if p.get("periodDescriptor", {}).get("periodType") != "SO"]
    plays.sort(key=lambda p: (p.get("sortOrder", 0)))

    def attack_sign(play: dict[str, Any], team: str, raw_x: float) -> int:
        side = play.get("homeTeamDefendingSide")
        if side in ("left", "right"):
            home_attacks_right = side == "left"
            attacks_right = home_attacks_right if team == home else not home_attacks_right
            return 1 if attacks_right else -1
        return 1 if raw_x >= 0 else -1

    rows = []
    last_attempt: dict[str, tuple[int, int]] = {}   # team -> (period, second) of its previous attempt
    prev: dict[str, Any] | None = None
    for play in plays:
        kind = play.get("typeDescKey")
        d = play.get("details", {})
        event = ATTEMPT_TYPES.get(kind)
        if event:
            shooter = d.get("scoringPlayerId") if event == "goal" else d.get("shootingPlayerId")
            team = team_of.get(int(shooter)) if shooter else None
            if team is None:
                prev = play
                continue
            opp = teams[1] if team == teams[0] else teams[0]
            period, second = int(play.get("periodDescriptor", {}).get("number", 1)), _second(play)
            raw_x, raw_y = d.get("xCoord"), d.get("yCoord")
            if raw_x is not None and raw_y is not None:
                sign = attack_sign(play, team, float(raw_x))
                x, y = sign * float(raw_x), sign * float(raw_y)
                distance = math.hypot(NET_X - x, y)
                angle = math.degrees(math.atan2(abs(y), abs(NET_X - x))) if distance > 0 else 0.0
            else:
                sign, x, y, distance, angle = 1, np.nan, np.nan, np.nan, np.nan
            before = last_attempt.get(team)
            rebound = before is not None and before[0] == period and 0 <= second - before[1] <= REBOUND_SECONDS
            rush = False
            if prev is not None and prev.get("details", {}).get("xCoord") is not None:
                prev_second = _second(prev)
                prev_x = sign * float(prev["details"]["xCoord"])
                rush = (int(prev.get("periodDescriptor", {}).get("number", 1)) == period
                        and 0 <= second - prev_second <= RUSH_SECONDS and prev_x < BLUE_LINE_X)
            strength, sk_for, sk_against, empty = _situation(str(play.get("situationCode", "")), team == home)
            rows.append({
                "period": period, "second": second, "team": team, "opp": opp, "home": team == home,
                "shooter_id": int(shooter), "goalie_id": d.get("goalieInNetId"),
                "blocker_id": d.get("blockingPlayerId"), "event": event, "shot_type": d.get("shotType"),
                "x": x, "y": y, "distance": distance, "angle": angle,
                "danger": None if event == "block" else danger_level(x, y, rebound),
                "rebound": rebound, "rush": rush,
                "strength": strength, "skaters_for": sk_for, "skaters_against": sk_against, "empty_net": empty,
            })
            last_attempt[team] = (period, second)
        prev = play
    df = pd.DataFrame(rows, columns=SHOT_COLUMNS)
    for col in ("goalie_id", "blocker_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


# ---------------------------------------------------------------------- per-player counts

INDIVIDUAL_COLUMNS = ["iCF", "iFF", "MISS", "BLKD", "iHDCF"]
ON_ICE_COLUMNS = ["CF", "CA", "FF", "FA", "SF", "SA", "GF", "GA", "HDCF", "HDCA"]


def individual_counts(attempts: pd.DataFrame) -> pd.DataFrame:
    """Per shooter (all situations): attempts (iCF), unblocked attempts (iFF), missed,
    blocked (his attempts that were blocked) and high-danger attempts (iHDCF)."""
    if attempts.empty:
        return pd.DataFrame(columns=INDIVIDUAL_COLUMNS)
    a = attempts
    g = a.groupby("shooter_id")
    out = pd.DataFrame({
        "iCF": g.size(),
        "iFF": a[a["event"] != "block"].groupby("shooter_id").size(),
        "MISS": a[a["event"] == "miss"].groupby("shooter_id").size(),
        "BLKD": a[a["event"] == "block"].groupby("shooter_id").size(),
        "iHDCF": a[a["danger"] == "high"].groupby("shooter_id").size(),
    }).fillna(0).astype(int)
    return out


def on_ice_counts(attempts: pd.DataFrame, state: OnIce | None) -> pd.DataFrame:
    """Per skater: 5-on-5 attempts for and against while he was on the ice.

    CF/CA = all attempts (Corsi), FF/FA = unblocked (Fenwick), SF/SA = shots on goal
    (including goals), GF/GA = goals, HDCF/HDCA = high-danger attempts. Uses the
    event's own situation code for 5-on-5 and the shift chart for who was on the ice.
    """
    if state is None or attempts.empty:
        return pd.DataFrame(columns=ON_ICE_COLUMNS)
    ev = attempts[attempts["strength"] == "5v5"]
    n_sec = state.on_ice.shape[1]
    skater = state.group_of != "G"
    totals = {c: np.zeros(len(state.ids), dtype=int) for c in ON_ICE_COLUMNS}
    for a in ev.itertuples():
        t = min(int(a.second), n_sec - 1)
        on = state.on_ice[:, t] & skater
        for_mask, against_mask = on & (state.team_of == a.team), on & (state.team_of == a.opp)
        flags = {"C": True, "F": a.event != "block", "S": a.event in ("shot", "goal"),
                 "G": a.event == "goal", "HDC": a.danger == "high"}
        for prefix, hit in flags.items():
            if hit:
                totals[f"{prefix}F"] += for_mask
                totals[f"{prefix}A"] += against_mask
    out = pd.DataFrame(totals, index=pd.Index(state.ids, name="player_id"))
    return out[skater]


def goalie_counts(attempts: pd.DataFrame) -> pd.DataFrame:
    """Per goalie in net: shots on goal faced and goals allowed by danger level (all situations)."""
    cols = [f"{lvl}_{k}" for lvl in ("hd", "md", "ld") for k in ("SA", "GA")]
    on_goal = attempts[attempts["event"].isin(["shot", "goal"]) & attempts["goalie_id"].notna()]
    if on_goal.empty:
        return pd.DataFrame(columns=cols)
    out = {}
    for lvl, name in (("hd", "high"), ("md", "medium"), ("ld", "low")):
        sub = on_goal[on_goal["danger"] == name]
        out[f"{lvl}_SA"] = sub.groupby("goalie_id").size()
        out[f"{lvl}_GA"] = sub[sub["event"] == "goal"].groupby("goalie_id").size()
    df = pd.DataFrame(out).reindex(columns=cols).fillna(0).astype(int)
    df.index = df.index.astype(int)
    return df


def team_counts(attempts: pd.DataFrame, team: str) -> dict[str, int]:
    """A team's attempts for and against: all situations and 5-on-5 (Corsi, Fenwick, high danger)."""
    out = {}
    for label, sub in (("", attempts), ("_5v5", attempts[attempts["strength"] == "5v5"])):
        mine, theirs = sub[sub["team"] == team], sub[sub["team"] != team]
        out[f"CF{label}"], out[f"CA{label}"] = len(mine), len(theirs)
        out[f"FF{label}"] = int((mine["event"] != "block").sum())
        out[f"FA{label}"] = int((theirs["event"] != "block").sum())
        out[f"HDCF{label}"] = int((mine["danger"] == "high").sum())
        out[f"HDCA{label}"] = int((theirs["danger"] == "high").sum())
    return out

"""Slate and schedule analysis for lineup decisions.

Answers questions like: which nights this fantasy week are heavy (lineup crunch) or
light ("off-nights", where streamers and bench players can actually be started)? How
many games does each NHL team play this week, and how many fall on off-nights?
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

# A night is "light" with <= LIGHT_MAX games (1-5), "medium" with 6-9 and "heavy" with
# >= HEAVY_MIN games. With 32 teams, 10+ games means 20+ teams playing, so lineup slots
# are the bottleneck; 5 or fewer means at most 10 teams, so bench players get starts.
LIGHT_MAX = 5
HEAVY_MIN = 10


def fantasy_week(day: date) -> tuple[date, date]:
    """Monday-Sunday bounds of the Yahoo fantasy week containing ``day``."""
    monday = day - timedelta(days=day.weekday())
    return monday, monday + timedelta(days=6)


def slate_tier(n_games: int, light_max: int = LIGHT_MAX, heavy_min: int = HEAVY_MIN) -> str:
    """Classify a night as ``"light"``, ``"medium"`` or ``"heavy"`` by game count."""
    if n_games <= light_max:
        return "light"
    if n_games >= heavy_min:
        return "heavy"
    return "medium"


def team_games(sched: pd.DataFrame) -> pd.DataFrame:
    """Expand a game schedule to one row per team per game: date, team, opp, home."""
    if sched.empty:
        return pd.DataFrame(columns=["game_id", "date", "team", "opp", "home"])
    away = sched.assign(team=sched["away"], opp=sched["home"], home=False)
    home = sched.assign(team=sched["home"], opp=sched["away"], home=True)
    cols = ["game_id", "date", "team", "opp", "home"]
    return pd.concat([away[cols], home[cols]], ignore_index=True).sort_values(["date", "team"])


def daily_slate(sched: pd.DataFrame, start: date, end: date, *,
                light_max: int = LIGHT_MAX, heavy_min: int = HEAVY_MIN) -> pd.DataFrame:
    """Games per night between ``start`` and ``end`` (nights with no games included).

    Returns:
        Columns: date, weekday, games, teams_playing, tier.
    """
    counts = sched.groupby("date").size() if not sched.empty else pd.Series(dtype=int)
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    rows = []
    for d in days:
        n = int(counts.get(d, 0))
        rows.append({
            "date": d,
            "weekday": d.strftime("%a"),
            "games": n,
            "teams_playing": 2 * n,
            "tier": slate_tier(n, light_max, heavy_min) if n else "none",
        })
    return pd.DataFrame(rows)


def team_week_outlook(sched: pd.DataFrame, start: date, end: date, *,
                      light_max: int = LIGHT_MAX,
                      team_context: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-team schedule summary for a date range (typically one fantasy week).

    Args:
        sched: Output of :meth:`NHLClient.schedule` covering at least ``start``..``end``.
        start: First date (inclusive).
        end: Last date (inclusive).
        light_max: Nights with this many games or fewer count as off-nights.
        team_context: Optional output of :func:`src.puck.matchups.team_context`; adds
            opponent-strength columns for the week.

    Returns:
        One row per team: games, off_night_games, back_to_backs, opponents and, if
        ``team_context`` is given:

        * opp_ga_index / opp_sa_index / opp_gf_index: average opponent goals-allowed,
          shots-allowed and goals-scored indexes (>1 = above league average).
        * opp_ga_sum, opp_ga_sum_off, opp_gf_sum: sums of the opponents' skater_effect
          over all games / off-night games, and of their goalie_effect over all games
          (see :mod:`src.puck.matchups`), used by the matchup-adjusted weekly projections.
    """
    week = sched[(sched["date"] >= start) & (sched["date"] <= end)]
    tg = team_games(week)
    if tg.empty:
        return pd.DataFrame(columns=["team", "games", "off_night_games", "back_to_backs", "opponents"])

    per_night = week.groupby("date").size()
    tg = tg.assign(off_night=tg["date"].map(per_night) <= light_max)

    rows = []
    for team, g in tg.groupby("team"):
        dates = sorted(g["date"])
        b2b = sum(1 for a, b in zip(dates, dates[1:]) if (b - a).days == 1)
        opps = [("vs " if h else "@") + o for o, h in zip(g["opp"], g["home"])]
        row = {
            "team": team,
            "games": len(g),
            "off_night_games": int(g["off_night"].sum()),
            "back_to_backs": b2b,
            "opponents": ", ".join(opps),
        }
        if team_context is not None and not team_context.empty:
            ctx = team_context.reindex(g["opp"])
            ga_idx = ctx["ga_index"].fillna(1.0).to_numpy()
            gf_idx = ctx["gf_index"].fillna(1.0).to_numpy()
            off = g["off_night"].to_numpy()
            row["opp_ga_index"] = round(float(ga_idx.mean()), 2)
            row["opp_gf_index"] = round(float(gf_idx.mean()), 2)
            if "sa_index" in ctx:
                row["opp_sa_index"] = round(float(ctx["sa_index"].mean()), 2)
            sk_eff = ctx["skater_effect"].fillna(0.0).to_numpy()
            g_eff = ctx["goalie_effect"].fillna(0.0).to_numpy()
            row["opp_ga_sum"] = float(sk_eff.sum())
            row["opp_ga_sum_off"] = float((sk_eff * off).sum())
            row["opp_gf_sum"] = float(g_eff.sum())
        rows.append(row)

    out = pd.DataFrame(rows)
    return out.sort_values(["games", "off_night_games"], ascending=False, ignore_index=True)


def opponents_on(sched: pd.DataFrame, day: date) -> dict[str, tuple[str, bool]]:
    """Map each team playing on ``day`` to ``(opponent, is_home)``."""
    tg = team_games(sched[sched["date"] == day])
    return {t: (o, bool(h)) for t, o, h in zip(tg["team"], tg["opp"], tg["home"])}

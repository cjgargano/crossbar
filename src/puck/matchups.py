"""Opponent context: how generous each NHL team's defense has been this season.

Indexes are relative to the league average, so ``ga_index`` 1.15 means the team
allows 15% more goals per game than average: a softer matchup for skaters.
``gf_index`` is the same idea for offense, useful when judging a goalie's opponent.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.core.nhl_client import NHLClient, season_id_for


def team_context(client: NHLClient, as_of: date) -> pd.DataFrame:
    """Season-to-date offensive/defensive rates and league-relative indexes per team.

    Returns:
        Indexed by team abbreviation, with gp, gf_pg, ga_pg, sf_pg, sa_pg, pp_pct,
        pk_pct, ga_index, sa_index, gf_index.
    """
    raw = client.team_season_summary(season_id_for(as_of))
    if raw.empty:
        return pd.DataFrame()

    # The stats API identifies teams by numeric ID; map IDs to abbreviations via the schedule.
    season_start, _ = client.season_dates(as_of)
    sched = client.schedule(season_start, as_of)
    id_to_abbrev = dict(zip(sched["away_id"], sched["away"])) | dict(zip(sched["home_id"], sched["home"]))

    df = pd.DataFrame({
        "team": raw["teamId"].map(id_to_abbrev),
        "gp": raw["gamesPlayed"],
        "gf_pg": raw["goalsForPerGame"],
        "ga_pg": raw["goalsAgainstPerGame"],
        "sf_pg": raw["shotsForPerGame"],
        "sa_pg": raw["shotsAgainstPerGame"],
        "pp_pct": raw["powerPlayPct"],
        "pk_pct": raw["penaltyKillPct"],
    }).dropna(subset=["team"]).set_index("team")

    df["ga_index"] = df["ga_pg"] / df["ga_pg"].mean()
    df["sa_index"] = df["sa_pg"] / df["sa_pg"].mean()
    df["gf_index"] = df["gf_pg"] / df["gf_pg"].mean()
    return df.round(3)

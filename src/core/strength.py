"""Who was on the ice, second by second, and the game state (5-on-5, power play).

Built from one game's shifts (:meth:`NHLClient.game_shifts`) plus each player's
team and position group from the boxscore. Used by the linemates module (shared ice
time between teammates) and the game store (power-play time and opportunities).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class OnIce:
    """Second-by-second on-ice state for one game.

    ``on_ice[i, t]`` is True when player ``ids[i]`` was on the ice during second ``t``
    (seconds since the opening faceoff, each period counted as 20 minutes).
    """

    ids: list[int]
    team_of: np.ndarray            # team abbreviation per player row
    group_of: np.ndarray           # "F", "D" or "G" per player row
    teams: list[str]               # the two teams
    on_ice: np.ndarray             # bool, players x seconds
    even: np.ndarray               # bool per second: 5-on-5, both goalies in net
    power_play: dict[str, np.ndarray]  # team -> bool per second: that team on the power play

    def rows(self, team: str, skaters_only: bool = True) -> np.ndarray:
        """Row indexes of a team's players (skaters only by default)."""
        mask = self.team_of == team
        if skaters_only:
            mask &= self.group_of != "G"
        return np.flatnonzero(mask)


def on_ice_states(shifts: pd.DataFrame, positions: dict[int, tuple[str, str]]) -> OnIce | None:
    """Second-by-second on-ice matrix and game-state masks for one game.

    A team is on the **power play** when it has more skaters than its opponent, both
    goalies are in net, and the opponent has at least three skaters. **5-on-5** means
    both teams have five skaters and a goalie.

    Args:
        shifts: Columns player_id, start_s, end_s (see :meth:`NHLClient.game_shifts`).
        positions: player_id -> (team, group) with group F, D or G.

    Returns:
        ``None`` if there are no usable shifts or the shifts don't cover two teams.
    """
    shifts = shifts[shifts["player_id"].isin(positions)]
    if shifts.empty:
        return None
    ids = sorted(int(p) for p in shifts["player_id"].unique())
    row = {pid: i for i, pid in enumerate(ids)}
    length = int(shifts["end_s"].max())
    on_ice = np.zeros((len(ids), length), dtype=bool)
    for s in shifts.itertuples():
        on_ice[row[s.player_id], s.start_s:s.end_s] = True

    team_of = np.array([positions[p][0] for p in ids])
    group_of = np.array([positions[p][1] for p in ids])
    teams = list(dict.fromkeys(team_of))
    if len(teams) != 2:
        return None
    skaters = {t: on_ice[(team_of == t) & (group_of != "G")].sum(axis=0) for t in teams}
    goalie_in = {t: on_ice[(team_of == t) & (group_of == "G")].any(axis=0) for t in teams}
    both_goalies = goalie_in[teams[0]] & goalie_in[teams[1]]
    even = both_goalies & (skaters[teams[0]] == 5) & (skaters[teams[1]] == 5)
    power_play = {}
    for t in teams:
        opp = teams[1] if t == teams[0] else teams[0]
        power_play[t] = both_goalies & (skaters[t] > skaters[opp]) & (skaters[opp] >= 3)
    return OnIce(ids, team_of, group_of, teams, on_ice, even, power_play)


def count_segments(mask: np.ndarray, min_gap: int = 1) -> int:
    """Number of separate stretches where ``mask`` is True.

    Stretches separated by fewer than ``min_gap`` False seconds count as one (e.g. a
    5-on-3 that becomes a 5-on-4 is still one power play).
    """
    if not mask.any():
        return 0
    idx = np.flatnonzero(mask)
    return int(1 + np.sum(np.diff(idx) > min_gap))

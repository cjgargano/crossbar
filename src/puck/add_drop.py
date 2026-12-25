"""Add/drop recommendations, three ways: by position, for a player you want, or to make room.

A move is worth the change in your **projected lineup points** over a planning horizon:
the start/sit optimizer is re-run with the free agent in and the dropped player out, so
an add only counts for the starts he would actually get (a strong player stuck on your
bench adds nothing). Only the nights where either player has a game are re-scored.

Every move also carries a **long-term** comparison: expected points per team game
(skaters: projected FP/G; goalies: start share x projected FP/G), so a good player whose
team barely plays in the window isn't dropped blindly. Moves are also checked for
**roster balance** (about 6 D, enough C / LW / RW, 2-3 healthy goalies); balanced moves
rank first.

League rules respected: every add needs a drop while the active roster (starters +
bench) is full, at most ``MAX_HEALTHY_GOALIES`` healthy goalies, and players in IR+ / NA
are never suggested as drops (dropping them frees no active spot).

Your hold flags (set on Team Profile) are respected too: a "never drop" player is never
suggested, and a "prefer to hold" player only when no unflagged drop would gain anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from typing import TYPE_CHECKING

from src.puck.lineup_optimizer import Candidate, GameValuer, optimal_lineup
from src.puck.roster import BENCH_SPOTS, MAX_HEALTHY_GOALIES, STARTING_SLOTS, RosterPlayer
from src.puck.schedule import opponents_on

if TYPE_CHECKING:
    from src.puck.yahoo_league import YahooPlayer

MAX_WEEKLY_ADDS = 4  # league rule (Yahoo's settings don't report it)

# A free agent who sat out every game his team played in the last 7 days (and at least
# this many) is probably hurt: he is left out of the recommendations.
INJURED_MISSED_GAMES = 2

# How many free agents are evaluated in full, ranked first by a quick stand-alone value.
TOP_SKATERS = 80
TOP_GOALIES = 25
# For each free agent, exact swap values are computed for this many likeliest drops.
DROPS_TO_CHECK = 6

_NO_MOVE = object()  # marker: no legal drop (None already means "use an open roster spot")


@dataclass(frozen=True)
class Period:
    """One stretch of nights to plan, with the valuer and schedule that cover it."""

    valuer: GameValuer
    sched: pd.DataFrame
    days: tuple[date, ...]


def long_term_value(p: RosterPlayer, valuer: GameValuer) -> float:
    """Expected fantasy points per team game against an average opponent."""
    return valuer.base(p)


@dataclass
class NightChange:
    """One night a swap touches: lineup points and starters before and after."""

    night: tuple[int, date]
    before: float
    after: float
    started_before: frozenset[int]
    started_after: frozenset[int]

    @property
    def change(self) -> float:
        return self.after - self.before


class LineupEvaluator:
    """Fast lineup points for a roster with one player swapped.

    Precomputes each player's value for each night once, then re-runs the optimizer only
    on the nights a swap touches.
    """

    def __init__(self, periods: list[Period], players: list[RosterPlayer]) -> None:
        self.players = {p.player_id: p for p in players}
        # (period index, day) -> {player_id: value} for players whose team plays that night
        self.nights: dict[tuple[int, date], dict[int, float]] = {}
        for i, period in enumerate(periods):
            for d in period.days:
                opps = opponents_on(period.sched, d)
                self.nights[(i, d)] = {p.player_id: period.valuer.value(p, opps[p.team][0])
                                       for p in players if p.team in opps}
        self._base: dict[tuple[int, date], float] = {}

    def night_lineup(self, night: tuple[int, date], starters: set[int]) -> tuple[float, frozenset[int]]:
        """Best lineup for one night from the given startable players: (total, who starts)."""
        values = self.nights[night]
        cands = [Candidate(pid, tuple(self.players[pid].positions), v)
                 for pid, v in values.items() if pid in starters]
        lineup = frozenset(optimal_lineup(cands))
        return sum(values[pid] for pid in lineup), lineup

    def night_points(self, night: tuple[int, date], starters: set[int]) -> float:
        """Best lineup total for one night from the given startable players."""
        return self.night_lineup(night, starters)[0]

    def games(self, pid: int) -> list[tuple[int, date]]:
        return [n for n, values in self.nights.items() if pid in values]

    def set_base(self, startable: set[int]) -> float:
        self._base, self._base_lineup = {}, {}
        for n in self.nights:
            self._base[n], self._base_lineup[n] = self.night_lineup(n, startable)
        self._startable = set(startable)
        return sum(self._base.values())

    def starts_now(self, pid: int) -> tuple[int, int]:
        """(nights he's in the current best lineup, his games) over the horizon."""
        games = self.games(pid)
        return sum(pid in self._base_lineup[n] for n in games), len(games)

    def swap_nights(self, add: int | None, drop: int | None) -> list[NightChange]:
        """Every night the swap touches, in date order, with lineups before and after."""
        new = set(self._startable)
        if drop is not None:
            new.discard(drop)
        if add is not None:
            new.add(add)
        touched = set(self.games(add) if add is not None else []) | set(self.games(drop) if drop is not None else [])
        out = []
        for n in sorted(touched):
            pts, lineup = self.night_lineup(n, new)
            out.append(NightChange(n, self._base[n], pts, self._base_lineup[n], lineup))
        return out

    def change(self, add: int | None, drop: int | None) -> float:
        """Change in total lineup points from adding ``add`` and dropping ``drop``."""
        return sum(c.change for c in self.swap_nights(add, drop))

    def swap_summary(self, add: int | None, drop: int | None) -> tuple[float, int]:
        """(gain, nights ``add`` would start after the swap)."""
        nights = self.swap_nights(add, drop)
        return sum(c.change for c in nights), sum(add in c.started_after for c in nights) if add is not None else 0


def likely_injured(row: pd.Series) -> bool:
    """Sat out every team game in the last 7 days (and at least ``INJURED_MISSED_GAMES``)."""
    missed, gp = row.get("L7_missed", 0), row.get("L7_GP", 0)
    return bool(pd.notna(missed) and missed >= INJURED_MISSED_GAMES and (pd.isna(gp) or gp == 0))


MIN_SEASON_GP = 10  # default: skaters with fewer games have too little data to trust


def free_agent_pool(skaters: pd.DataFrame, goalies: pd.DataFrame, owned: set[int], pool: pd.DataFrame,
                    yahoo: dict[int, "YahooPlayer"] | None = None,
                    min_gp: int = MIN_SEASON_GP) -> tuple[list[RosterPlayer], dict[int, str]]:
    """Free agents on a current NHL roster, as RosterPlayers, plus why anyone was left out.

    Args:
        skaters, goalies: Snapshot tables (index = NHL player ID).
        owned: NHL IDs on any team in the league.
        pool: Current NHL rosters (player_id, team, position).
        yahoo: NHL ID -> Yahoo's record for free agents / waiver players it knows about. Gives
            Yahoo's position eligibility and injury status; others use the NHL position.
        min_gp: Skaters with fewer season games are left out (too little data).

    Returns:
        ``(free_agents, skipped)``; ``skipped`` maps NHL ID -> reason.
    """
    from src.puck.roster import default_positions
    from src.puck.yahoo_league import OUT_STATUSES

    yahoo = yahoo or {}
    on_roster = set(pool["player_id"])
    nhl_pos = dict(zip(pool["player_id"], pool["position"]))
    out: list[RosterPlayer] = []
    skipped: dict[int, str] = {}
    for df, is_goalie in ((skaters, False), (goalies, True)):
        for pid, row in df.iterrows():
            if pid in owned or pid not in on_roster or pd.isna(row.get("team")):
                continue
            y = yahoo.get(pid)
            if y is not None and y.injury in OUT_STATUSES:
                skipped[pid] = f"Yahoo lists him as {y.injury}"
                continue
            if not is_goalie:
                if likely_injured(row):
                    skipped[pid] = "missed every game in the last 7 days"
                    continue
                if row.get("season_GP", 0) < min_gp:
                    skipped[pid] = f"fewer than {min_gp} games this season"
                    continue
            if is_goalie:
                positions = ["G"]
            elif y is not None and y.positions:
                positions = list(y.positions)
            else:
                positions = default_positions(nhl_pos.get(pid))
            if positions:
                out.append(RosterPlayer(int(pid), str(row["name"]), str(row["team"]), positions))
    return out, skipped


def _quick_value(p: RosterPlayer, ev: LineupEvaluator) -> float:
    return sum(ev.nights[n][p.player_id] for n in ev.games(p.player_id))


# ---------------------------------------------------------------------- roster balance

# Roster makeup the moves should keep (counts of healthy, active players eligible at each
# position; a C/LW counts for both). Moves that break it are ranked after the ones that don't.
# A rule only flags a move that makes things worse: with 5 D already, adding a forward isn't
# held against you, but dropping a 6th D is.
D_RANGE = (6, 7)          # at least 6 defensemen; more than 7 crowds out forwards
MIN_PER_FORWARD_POS = 3   # 2 starting slots + a backup at each of C, LW, RW
GOALIE_RANGE = (MAX_HEALTHY_GOALIES, MAX_HEALTHY_GOALIES)  # keep 3 healthy goalies (the league max)
# Forward evenness: each step the C / LW / RW coverage gets more uneven (max - min) costs this
# many points in the ranking; each step more even earns it. Shown gains are never adjusted.
SPREAD_WEIGHT = 1.0
TOP_DROPS = 3
MAX_ADDS_SHOWN = 20
# League rule: the championship final runs two weeks. Yahoo's season ends after the first;
# the commissioner scores the second week offline, so rest-of-season plans add it.
OFFLINE_FINAL_WEEKS = 1


def makeup(roster: list[RosterPlayer]) -> dict[str, int]:
    """Healthy (Active) players eligible at each position."""
    healthy = [p for p in roster if p.can_start]
    return {pos: sum(pos in p.positions for p in healthy) for pos in ("C", "LW", "RW", "D", "G")}


def balance_issues(after: dict[str, int], before: dict[str, int] | None = None) -> list[str]:
    """Ways a move breaks the balance targets (empty = fine).

    With ``before``, a target only counts if the move makes it worse (e.g. you already have 5 D:
    adding a forward is fine, dropping a D isn't). Without it, the makeup itself is checked.
    """
    def worse(pos: str, low: bool) -> bool:
        if before is None:
            return True
        return after[pos] < before[pos] if low else after[pos] > before[pos]

    issues = []
    if after["D"] < D_RANGE[0] and worse("D", True):
        issues.append(f"only {after['D']} D")
    elif after["D"] > D_RANGE[1] and worse("D", False):
        issues.append(f"{after['D']} D")
    for pos in ("C", "LW", "RW"):
        if after[pos] < MIN_PER_FORWARD_POS and worse(pos, True):
            issues.append(f"only {after[pos]} {pos}")
    if after["G"] < GOALIE_RANGE[0] and worse("G", True):
        issues.append(f"only {after['G']} healthy G")
    return issues


def forward_spread(counts: dict[str, int]) -> int:
    """How uneven forward coverage is: most-covered minus least-covered of C, LW, RW."""
    f = [counts["C"], counts["LW"], counts["RW"]]
    return max(f) - min(f)


def kind(add_lt: float, drop_lt: float) -> str:
    """'long-term' if the add is at least as good per game as the drop, else 'stream'."""
    return "long-term" if add_lt >= drop_lt else "stream"


def makeup_label(counts: dict[str, int]) -> str:
    return " · ".join(f"{pos} {n}" for pos, n in counts.items())


def _swap(roster: list[RosterPlayer], add: RosterPlayer | None, drop_id: int | None,
          activate_id: int | None = None) -> list[RosterPlayer]:
    """The roster after activating ``activate_id`` (from IR/NA), adding ``add`` and dropping ``drop_id``."""
    out = []
    for p in roster:
        if p.player_id == drop_id:
            continue
        if p.player_id == activate_id:
            p = RosterPlayer(p.player_id, p.name, p.team, list(p.positions), "Active")
        out.append(p)
    if add is not None:
        out.append(add)
    return out


def legal_drops(roster: list[RosterPlayer], add: RosterPlayer | None, holds: dict[int, str],
                activate_id: int | None = None) -> list[RosterPlayer]:
    """Players you could drop: on the active roster, not flagged Never drop, and leaving at most
    ``MAX_HEALTHY_GOALIES`` healthy goalies after the move."""
    out = []
    for d in roster:
        active = d.on_active_roster or d.player_id == activate_id
        if not active or d.player_id == activate_id or holds.get(d.player_id) == "never":
            continue
        after = _swap(roster, add, d.player_id, activate_id)
        if sum(p.is_goalie and p.can_start for p in after) <= MAX_HEALTHY_GOALIES:
            out.append(d)
    return out


def rank_key(score: float, issues: list[str], held: bool) -> tuple:
    """Sort order for drops: balanced moves first; then unflagged drops that gain points, then
    Prefer to hold drops that gain points, then the rest (unflagged before Prefer to hold);
    best score first within each group. ``score`` = gain adjusted for forward evenness."""
    tier = (0 if score > 0 else 2) + int(held)
    return (bool(issues), tier, -score)


def _balance(before: dict[str, int], after_roster: list[RosterPlayer]) -> tuple[list[str], str, int]:
    """(issues, roster-after label, change in forward spread) for one move."""
    after = makeup(after_roster)
    return balance_issues(after, before), makeup_label(after), forward_spread(after) - forward_spread(before)


# ---------------------------------------------------------------------- the three modes

def _evaluator(roster: list[RosterPlayer], extra: list[RosterPlayer], periods: list[Period],
               activate_id: int | None = None) -> tuple[LineupEvaluator, list[RosterPlayer]]:
    """Evaluator over the roster (with ``activate_id`` back from IR) plus ``extra`` players."""
    base = _swap(roster, None, None, activate_id)
    ev = LineupEvaluator(periods, base + extra)
    ev.set_base({p.player_id for p in base if p.can_start})
    return ev, base


def drop_options(roster: list[RosterPlayer], add: RosterPlayer | None, periods: list[Period],
                 holds: dict[int, str] | None = None, activate_id: int | None = None) -> pd.DataFrame:
    """Every legal drop for one move, best first.

    Covers "Add a player" (``add`` given) and "Make room" (``add`` None, optionally with
    ``activate_id`` coming back from IR+ / NA, so he joins the lineup).

    Returns:
        One row per legal drop: drop_id, gain (change in projected lineup points over the
        horizon; negative = points lost), drop_lt (long-term points per team game), kind
        ('long-term' / 'stream' vs. the add; '' without one), add_starts (nights the add would
        start after the swap), drop_starts / drop_games (nights the drop starts in your current
        best lineup, out of his games), issues (balance problems the
        move causes), makeup (position counts after), spread_change (forward evenness: + =
        more uneven), score (gain adjusted for evenness, used for ranking), held, rank.
    """
    holds = holds or {}
    ev, base = _evaluator(roster, [add] if add else [], periods, activate_id)
    valuer0 = periods[0].valuer
    before = makeup(base)
    add_lt = long_term_value(add, valuer0) if add else None
    rows = []
    for d in legal_drops(base, add, holds):
        if d.player_id == activate_id:
            continue  # the player coming back isn't the one to drop
        issues, label, spread = _balance(before, _swap(base, add, d.player_id))
        # a non-starter's drop costs nothing
        gain, add_starts = ev.swap_summary(add.player_id if add else None, d.player_id)
        drop_lt = long_term_value(d, valuer0)
        drop_starts, drop_games = ev.starts_now(d.player_id)
        rows.append({"drop_id": d.player_id, "gain": gain, "drop_lt": drop_lt,
                     "add_starts": add_starts, "drop_starts": drop_starts, "drop_games": drop_games,
                     "kind": kind(add_lt, drop_lt) if add else "", "issues": issues, "makeup": label,
                     "spread_change": spread, "score": gain - SPREAD_WEIGHT * spread,
                     "held": holds.get(d.player_id) == "prefer"})
    df = pd.DataFrame(rows, columns=["drop_id", "gain", "drop_lt", "add_starts", "drop_starts", "drop_games",
                                     "kind", "issues", "makeup", "spread_change", "score", "held"])
    if df.empty:
        return df.assign(rank=[])
    df["_k"] = [rank_key(g, i, h) for g, i, h in zip(df["score"], df["issues"], df["held"])]
    df = df.sort_values("_k", ignore_index=True).drop(columns="_k")
    df["rank"] = range(1, len(df) + 1)
    return df


def night_by_night(roster: list[RosterPlayer], add: RosterPlayer | None, drop_id: int, periods: list[Period],
                   activate_id: int | None = None) -> pd.DataFrame:
    """Each night one swap touches: who starts before and after.

    Returns:
        One row per night, in order: date, add_opp / drop_opp (opponent, '' if no game),
        add_value / drop_value (projected points that night, NaN if no game), add_start
        (would start after the swap), drop_start (starts in the current best lineup),
        benched (other players who'd lose their start), promoted (others who'd gain one),
        empty_slots (lineup slots nobody can fill after the swap), change (lineup points).
    """
    add_id = add.player_id if add else None
    ev, _ = _evaluator(roster, [add] if add else [], periods, activate_id)
    rows = []
    for c in ev.swap_nights(add_id, drop_id):
        i, day = c.night
        values = ev.nights[c.night]
        opps = opponents_on(periods[i].sched, day)

        def opp(pid: int | None) -> str:
            team = ev.players[pid].team if pid is not None else None
            if team not in opps or pid not in values:
                return ""
            other, home = opps[team]
            return f"{'vs' if home else '@'} {other}"

        rows.append({"date": day, "add_opp": opp(add_id), "drop_opp": opp(drop_id),
                     "add_value": values.get(add_id, float("nan")) if add_id is not None else float("nan"),
                     "drop_value": values.get(drop_id, float("nan")),
                     "add_start": add_id in c.started_after, "drop_start": drop_id in c.started_before,
                     "benched": sorted(c.started_before - c.started_after - {drop_id}),
                     "promoted": sorted(c.started_after - c.started_before - {add_id}),
                     "empty_slots": max(0, len(c.started_before) - len(c.started_after)),
                     "change": c.change})
    return pd.DataFrame(rows)


def position_targets(roster: list[RosterPlayer], free_agents: list[RosterPlayer], position: str,
                     periods: list[Period], holds: dict[int, str] | None = None,
                     n_adds: int | None = MAX_ADDS_SHOWN, n_drops: int = TOP_DROPS,
                     shortlist: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """"By position": the best free agents at ``position`` and your best drops to make room.

    The top drops are the players whose departure costs least across the strongest
    pickups at this position (average gain over the 10 best free agents), balanced moves
    first. Each free agent is then scored against each of those drops.

    Returns:
        ``(adds, drops)``. ``n_adds=None`` keeps the whole shortlist. ``adds``: add_id, games,
        add_lt, best_gain, and gain_<drop_id> / starts_<drop_id> (nights he'd start) for each
        top drop. ``drops``: the top drops with drop_id, avg_gain, drop_lt, issues,
        makeup, held.
    """
    holds = holds or {}
    fas = [p for p in free_agents if position in p.positions]
    ev, base = _evaluator(roster, fas, periods)
    fas = sorted((p for p in fas if ev.games(p.player_id)), key=lambda p: _quick_value(p, ev), reverse=True)
    fas = fas[:shortlist]
    if not fas:
        return pd.DataFrame(), pd.DataFrame()
    valuer0 = periods[0].valuer

    # Gain of every (free agent, legal drop) pair.
    gains: dict[int, dict[int, float]] = {}
    starts: dict[int, dict[int, int]] = {}
    balance: dict[int, tuple[list[str], str, int]] = {}
    before = makeup(base)
    sample = RosterPlayer(-1, "", None, [position])  # balance depends only on the added position
    drops = legal_drops(base, sample, holds)
    for d in drops:
        balance[d.player_id] = _balance(before, _swap(base, sample, d.player_id))
    for fa in fas:
        summary = {d.player_id: ev.swap_summary(fa.player_id, d.player_id) for d in drops}
        gains[fa.player_id] = {d: g for d, (g, _) in summary.items()}
        starts[fa.player_id] = {d: n for d, (_, n) in summary.items()}

    best10 = sorted(fas, key=lambda f: max(gains[f.player_id].values(), default=0), reverse=True)[:10]
    drop_rows = []
    for d in drops:
        avg = sum(gains[f.player_id][d.player_id] for f in best10) / len(best10)
        iss, label, spread = balance[d.player_id]
        drop_starts, drop_games = ev.starts_now(d.player_id)
        drop_rows.append({"drop_id": d.player_id, "avg_gain": avg, "drop_lt": long_term_value(d, valuer0),
                          "drop_starts": drop_starts, "drop_games": drop_games,
                          "issues": iss, "makeup": label, "spread_change": spread,
                          "score": avg - SPREAD_WEIGHT * spread, "held": holds.get(d.player_id) == "prefer"})
    drop_df = pd.DataFrame(drop_rows, columns=["drop_id", "avg_gain", "drop_lt", "drop_starts", "drop_games",
                                               "issues", "makeup",
                                               "spread_change", "score", "held"])
    if drop_df.empty:
        return pd.DataFrame(), drop_df
    drop_df["_k"] = [rank_key(g, i, h) for g, i, h in zip(drop_df["score"], drop_df["issues"], drop_df["held"])]
    drop_df = drop_df.sort_values("_k", ignore_index=True).drop(columns="_k").head(n_drops)
    top = list(drop_df["drop_id"])

    add_rows = []
    for fa in fas:
        row = {"add_id": fa.player_id, "games": len(ev.games(fa.player_id)), "add_lt": long_term_value(fa, valuer0)}
        for d in top:
            row[f"gain_{d}"] = gains[fa.player_id][d]
            row[f"starts_{d}"] = starts[fa.player_id][d]
        row["best_gain"] = max(row[f"gain_{d}"] for d in top)
        add_rows.append(row)
    adds = pd.DataFrame(add_rows).sort_values("best_gain", ascending=False, ignore_index=True)
    if n_adds:
        adds = adds.head(n_adds)
    return adds, drop_df


def adds_this_week(transactions: list, team_key: str, week_start: date, week_end: date) -> int:
    """Players the team added (free-agent or waiver adds, incl. add/drops) during the week."""
    from datetime import datetime

    n = 0
    for t in transactions or []:
        t = t.get("transaction", t) if isinstance(t, dict) else t
        ts = getattr(t, "timestamp", None)
        if ts is None or getattr(t, "status", "successful") != "successful":
            continue
        day = datetime.fromtimestamp(int(ts)).date()
        if not (week_start <= day <= week_end):
            continue
        for p in getattr(t, "players", []) or []:
            p = p.get("player", p) if isinstance(p, dict) else p
            data = getattr(p, "transaction_data", None)
            if isinstance(data, list):
                data = data[0] if data else None
            if data is None:
                continue
            if getattr(data, "type", "") == "add" and getattr(data, "destination_team_key", "") == team_key:
                n += 1
    return n

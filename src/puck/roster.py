"""My fantasy roster: league roster rules, local persistence and validation.

The roster is saved to ``data/roster.json`` (git-ignored). With Yahoo connected it is
synced from Yahoo (see src/puck/yahoo_league.py); without Yahoo it is entered by hand
in the app.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROSTER_FILE = PROJECT_ROOT / "data" / "roster.json"
HOLD_FILE = PROJECT_ROOT / "data" / "hold_flags.json"
OVERRIDE_FILE = PROJECT_ROOT / "data" / "roster_overrides.json"

# Drop protection for the Add / Drop page, set on Team Profile. Kept apart from the roster
# so the Yahoo sync never overwrites it.
#   never  - never suggested as a drop
#   prefer - suggested only when no unflagged drop would gain anything
HOLD_LABELS = {"": "—", "prefer": "Prefer to hold", "never": "Never drop"}

# League roster settings.
STARTING_SLOTS: dict[str, int] = {"C": 2, "LW": 2, "RW": 2, "D": 4, "G": 2}
BENCH_SPOTS = 8
IR_SPOTS = 3
NA_SPOTS = 1
MAX_HEALTHY_GOALIES = 3  # league house rule

POSITIONS = ("C", "LW", "RW", "D", "G")

# Roster statuses (from Yahoo, or set by hand without it). Only Active players are
# started, counted in projections, or counted toward the starters + bench limit.
#   Active - healthy, available to start (counts toward starters + bench)
#   DTD    - day-to-day: not started and doesn't count toward the limit until set back to Active
#   IR     - in one of the IR+ spots
#   NA     - in the NA spot (not active in the NHL)
STATUSES = ("Active", "DTD", "IR", "NA")
# Older saved rosters used these names.
LEGACY_STATUSES = {"Out": "DTD", "IR+": "IR"}

NHL_TO_FANTASY_POS = {"C": "C", "L": "LW", "R": "RW", "D": "D", "G": "G"}


@dataclass
class RosterPlayer:
    """One player on my fantasy roster."""

    player_id: int
    name: str
    team: str | None
    positions: list[str] = field(default_factory=list)  # fantasy eligibility, e.g. ["C", "LW"]
    status: str = "Active"

    @property
    def is_goalie(self) -> bool:
        return "G" in self.positions

    @property
    def on_active_roster(self) -> bool:
        """Occupies a starter/bench spot (i.e. not in IR+ or NA)."""
        return self.status in ("Active", "DTD")

    @property
    def can_start(self) -> bool:
        return self.status == "Active"


@dataclass(frozen=True)
class RosterIssue:
    level: str  # "error" (breaks a league rule) or "warning"
    message: str


def default_positions(nhl_position: str | None) -> list[str]:
    """Fantasy eligibility implied by the NHL's listed position (edit for dual eligibility)."""
    pos = NHL_TO_FANTASY_POS.get(nhl_position or "")
    return [pos] if pos else []


def load_roster(path: Path = ROSTER_FILE) -> list[RosterPlayer]:
    """Read the saved roster (empty list if none saved yet)."""
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    players = [RosterPlayer(**p) for p in data.get("players", [])]
    for p in players:
        p.status = LEGACY_STATUSES.get(p.status, p.status)
        if p.status not in STATUSES:
            p.status = "Active"
    return players


def load_holds(path: Path = HOLD_FILE) -> dict[int, str]:
    """Hold flags by NHL player ID ('prefer' or 'never'); unflagged players are absent."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): v for k, v in data.items() if v in HOLD_LABELS and v}


def save_holds(holds: dict[int, str], path: Path = HOLD_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {str(k): v for k, v in sorted(holds.items()) if v in HOLD_LABELS and v}
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------- overrides of Yahoo data
# With Yahoo connected, a status or positions change made in the app is kept as an override
# ({player_id: {"status": ..., "positions": [...]}}) and re-applied after every Yahoo sync.

OVERRIDE_FIELDS = ("status", "positions")


def load_overrides(path: Path = OVERRIDE_FILE) -> dict[int, dict]:
    """Overrides of Yahoo's status / positions by NHL player ID."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): {f: v[f] for f in OVERRIDE_FIELDS if f in v} for k, v in data.items() if v}


def save_overrides(overrides: dict[int, dict], path: Path = OVERRIDE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {str(k): v for k, v in sorted(overrides.items()) if v}
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")


def apply_overrides(players: list[RosterPlayer], overrides: dict[int, dict]) -> list[RosterPlayer]:
    """Copies of ``players`` with any overridden status / positions applied."""
    out = []
    for p in players:
        o = overrides.get(p.player_id, {})
        out.append(RosterPlayer(p.player_id, p.name, p.team, list(o.get("positions", p.positions)),
                                o.get("status", p.status)))
    return out


def prune_overrides(overrides: dict[int, dict], yahoo: list[RosterPlayer]) -> dict[int, dict]:
    """Drop overrides for players no longer on the roster and fields Yahoo now agrees with."""
    by_id = {p.player_id: p for p in yahoo}
    pruned = {}
    for pid, o in overrides.items():
        p = by_id.get(pid)
        if p is None:
            continue
        kept = {f: v for f, v in o.items()
                if (f == "status" and v != p.status) or (f == "positions" and list(v) != list(p.positions))}
        if kept:
            pruned[pid] = kept
    return pruned


def save_roster(players: list[RosterPlayer], path: Path = ROSTER_FILE) -> None:
    """Write the roster to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"players": [asdict(p) for p in players]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def validate_roster(players: list[RosterPlayer]) -> list[RosterIssue]:
    """Check the roster against league limits and the healthy-goalie rule."""
    issues: list[RosterIssue] = []
    active = [p for p in players if p.status == "Active"]
    max_active = sum(STARTING_SLOTS.values()) + BENCH_SPOTS

    if len(active) > max_active:
        issues.append(RosterIssue("error", f"{len(active)} players on the active roster; the limit is "
                                           f"{max_active} ({sum(STARTING_SLOTS.values())} starters + {BENCH_SPOTS} bench)."))
    n_ir = sum(p.status == "IR" for p in players)
    if n_ir > IR_SPOTS:
        issues.append(RosterIssue("error", f"{n_ir} players in IR+; the limit is {IR_SPOTS}."))
    n_na = sum(p.status == "NA" for p in players)
    if n_na > NA_SPOTS:
        issues.append(RosterIssue("error", f"{n_na} players in NA; the limit is {NA_SPOTS}."))

    healthy_goalies = [p for p in players if p.is_goalie and p.status == "Active"]
    if len(healthy_goalies) > MAX_HEALTHY_GOALIES:
        issues.append(RosterIssue("error", f"{len(healthy_goalies)} healthy goalies; league rule allows at most "
                                           f"{MAX_HEALTHY_GOALIES}."))

    for p in players:
        if not p.positions:
            issues.append(RosterIssue("warning", f"{p.name} has no eligible positions, so can't be started."))
    for pos, n in STARTING_SLOTS.items():
        eligible = sum(pos in p.positions for p in players if p.can_start)
        if eligible < n:
            issues.append(RosterIssue("warning", f"Only {eligible} active player(s) eligible at {pos} for {n} slot(s)."))
    return issues

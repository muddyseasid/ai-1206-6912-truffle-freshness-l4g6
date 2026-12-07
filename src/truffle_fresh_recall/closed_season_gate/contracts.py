"""Contracts for closed-season foraging and cold-chain thermal compliance arbitration."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GateDecisionStatus(str, Enum):
    """Priority-ordered compliance arbitration outcomes."""

    CLOSED_SEASON_BAN = "CLOSED_SEASON_BAN"
    SHELF_LIFE_EXPIRED = "SHELF_LIFE_EXPIRED"
    COLD_CHAIN_OVER_TEMP = "COLD_CHAIN_OVER_TEMP"
    SENSOR_TELEMETRY_MISSING = "SENSOR_TELEMETRY_MISSING"
    PASS_DIRECT_FORAGE = "PASS_DIRECT_FORAGE"


RULE_PRIORITY_MAP: dict[GateDecisionStatus, int] = {
    GateDecisionStatus.CLOSED_SEASON_BAN: 100,
    GateDecisionStatus.SHELF_LIFE_EXPIRED: 90,
    GateDecisionStatus.COLD_CHAIN_OVER_TEMP: 80,
    GateDecisionStatus.SENSOR_TELEMETRY_MISSING: 60,
    GateDecisionStatus.PASS_DIRECT_FORAGE: 0,
}


@dataclass(frozen=True)
class ShelfLifeRule:
    """Per-species fresh-holding limit measured from harvest time.

    ``max_shelf_life_hours`` bounds the compliant hold window for a fresh lot. A
    stricter rule supersedes any earlier release verdict the ledger still holds
    for this lot: the expired batch may never be re-divided to a customer.
    """

    species: str
    max_shelf_life_hours: float
    rule_id: str = "SHELF-LIFE-STD"
    authority: str = ""


@dataclass(frozen=True)
class PriorReleaseRecord:
    """A previously issued RELEASE decision that shelf-life policy may now void."""

    lot_id: str
    released_utc: str
    harvest_utc: str
    policy_version: int = 0


@dataclass(frozen=True)
class SeasonBanWindow:
    """Regional species harvest closure interval using half-open [ban_start_utc, ban_end_utc)."""

    rule_id: str
    region: str
    species: str
    ban_start_utc: str
    ban_end_utc: str
    authority: str = ""


@dataclass(frozen=True)
class ColdChainPolicy:
    """Active compliance ruleset bound to a specific policy edition and config_hash."""

    version: int
    config_hash: str
    max_cold_temp_c: float = 4.0
    require_telemetry: bool = True
    season_bans: tuple[SeasonBanWindow, ...] = ()
    shelf_life_rules: tuple[ShelfLifeRule, ...] = ()


@dataclass(frozen=True)
class LotComplianceInput:
    """Single lot telemetry and origin payload evaluated against the active policy."""

    lot_id: str
    species: str
    origin_region: str
    check_utc: str
    transit_temp_c: float | None
    max_allowed_temp_c: float | None = None
    harvest_utc: str = ""
    recorded_harvest_utc: str = ""
    prior_release: PriorReleaseRecord | None = None


@dataclass(frozen=True)
class RuleConflictDetail:
    """Individual rule match retained during deterministic priority arbitration."""

    rule_id: str
    status: GateDecisionStatus
    priority: int
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GateVerdict:
    """Arbitrated compliance decision for a truffle lot."""

    lot_id: str
    allowed: bool
    primary_status: GateDecisionStatus
    primary_priority: int
    reason_code: str
    config_hash: str
    matched_rules: tuple[RuleConflictDetail, ...] = field(default_factory=tuple)
    from_cache: bool = False
    expired_record_voided: bool = False

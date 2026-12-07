"""Contracts for IPS-debiased and batch-invariant truffle lot ranking."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RankCandidate:
    """Single compliant truffle lot candidate prepared for IPS-debiased ranking."""

    lot_id: str
    base_logit: float
    rrf_score: float
    propensity: float
    aroma_readings: tuple[float, ...] = ()
    reading_mask: tuple[bool, ...] = ()
    freshness_hours: float = 12.0
    harvest_utc: str = ""
    recorded_harvest_utc: str = ""
    shelf_life_hours: float | None = None


@dataclass(frozen=True)
class RankingBatchRequest:
    """Batch ranking parameters bound to an active policy config_hash."""

    request_id: str
    config_hash: str
    candidates: tuple[RankCandidate, ...]
    min_propensity: float = 0.05
    cap_weight: float = 10.0
    temperature: float = 1.0
    menu_aroma: tuple[float, ...] = ()
    check_utc: str = ""
    near_expiry_hours: float = 24.0
    near_expiry_ratio: float = 0.25
    freshness_weight: float = 0.6
    aroma_weight: float = 0.4
    aroma_tolerance: float = 0.15


@dataclass(frozen=True)
class RankedTruffleLot:
    """Ranked lot output with IPS weight, batch-invariant utility, and calibrated probability."""

    lot_id: str
    rank_position: int
    ips_weight: float
    raw_utility: float
    ips_weighted_utility: float
    calibrated_prob: float
    masked_aroma_mean: float
    from_cache: bool = False
    remaining_shelf_life_hours: float = -1.0
    freshness_score: float = 0.0
    aroma_fit: float = 0.0
    allocation_score: float = 0.0
    expiry_band: str = "UNKNOWN"
    promoted_for_expiry: bool = False


@dataclass(frozen=True)
class RankingBatchResult:
    """Ranked batch response with LogSumExp partition value and cache metadata."""

    request_id: str
    config_hash: str
    log_partition: float
    ranked_lots: tuple[RankedTruffleLot, ...] = field(default_factory=tuple)
    empty_batch: bool = False
    ordering_policy: str = "FRESHNESS_AROMA_JOINT"
    near_expiry_policy: str = "PROMOTE_NEAR_EXPIRY_THEN_JOINT"
    corrected_harvest_lot_ids: tuple[str, ...] = field(default_factory=tuple)

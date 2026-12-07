"""IPS-debiased ranking with shifted LogSumExp stability and strict batch invariance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, getcontext

from .contracts import (
    RankCandidate,
    RankedTruffleLot,
    RankingBatchRequest,
    RankingBatchResult,
)

EXPIRY_BAND_CRITICAL = "CRITICAL_NEAR_EXPIRY"
EXPIRY_BAND_NEAR = "NEAR_EXPIRY"
EXPIRY_BAND_NORMAL = "NORMAL"
EXPIRY_BAND_UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class _CandidateScore:
    """Batch-invariant per-candidate score bundle."""

    ips_weight: float
    raw_utility: float
    ips_weighted_utility: float
    masked_aroma_mean: float
    freshness_score: float
    aroma_fit: float
    allocation_score: float
    remaining_shelf_life_hours: float | None
    expiry_band: str
    harvest_time_corrected: bool
    from_cache: bool


class AromaIpsRankerService:
    """Computes IPS-debiased, extreme-logit-safe, and batch-invariant scores for truffle lots.

    Division ordering is a joint freshness + aroma score. A separate near-expiry
    band promotes compliant lots that are about to expire so usable supply is
    consumed in time, but promotion only reorders a lot when its aroma still fits
    the chef menu — picking a stale-but-aromatic batch shortens the usable window,
    and always preferring the newest stock misses the flavour the chef asked for.
    """

    # Freshness decays over this horizon; near the shelf-life limit it collapses.
    FRESHNESS_DECAY_HOURS = 48.0

    def __init__(self) -> None:
        self._utility_cache: dict[tuple, _CandidateScore] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Purge cached candidate utility records when upstream policy config_hash changes."""
        cleared = len(self._utility_cache)
        self._utility_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, int | str]:
        """Return ranker cache metrics for invalidation verification."""
        return {
            "active_config_hash": self._active_config_hash,
            "entries": len(self._utility_cache),
            "invalidation_count": self._invalidation_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    @staticmethod
    def compute_ips_weight(propensity: float, min_propensity: float = 0.05, cap_weight: float = 10.0) -> float:
        """Compute bounded Inverse Propensity Scoring weight."""
        safe_floor = max(1e-6, float(min_propensity))
        p = float(propensity) if math.isfinite(propensity) else safe_floor
        bounded_p = max(safe_floor, p)
        return min(float(cap_weight), 1.0 / bounded_p)

    @staticmethod
    def stable_logsumexp(logits: list[float] | tuple[float, ...]) -> float:
        """Compute log(sum(exp(x))) via max-shift to avoid overflow/underflow on +/-500 logits."""
        if not logits:
            return 0.0
        finite_logits = [float(x) if math.isfinite(x) else -1e9 for x in logits]
        max_x = max(finite_logits)
        sum_exp = sum(math.exp(x - max_x) for x in finite_logits)
        return max_x + math.log(sum_exp)

    @staticmethod
    def stable_softmax(logits: list[float] | tuple[float, ...], temperature: float = 1.0) -> list[float]:
        """Compute numerically stable softmax probabilities for arbitrary logit magnitudes."""
        if not logits:
            return []
        temp = max(1e-4, float(temperature))
        scaled = [(float(x) if math.isfinite(x) else -1e9) / temp for x in logits]
        max_x = max(scaled)
        exps = [math.exp(x - max_x) for x in scaled]
        denom = sum(exps)
        if denom <= 0.0 or not math.isfinite(denom):
            return [1.0 / len(logits)] * len(logits)
        return [val / denom for val in exps]

    @staticmethod
    def decimal_logsumexp_oracle(logits: list[float] | tuple[float, ...], precision: int = 80) -> float:
        """High-precision Decimal reference LogSumExp for numerical parity checks."""
        if not logits:
            return 0.0
        getcontext().prec = precision
        dec_vals = [Decimal(str(float(x))) for x in logits]
        max_d = max(dec_vals)
        acc = Decimal(0)
        for val in dec_vals:
            acc += (val - max_d).exp()
        res = max_d + acc.ln()
        return float(res)

    @staticmethod
    def _masked_aroma_mean(readings: tuple[float, ...], mask: tuple[bool, ...]) -> float:
        if not readings:
            return 0.0
        if not mask:
            valid = [float(x) for x in readings if math.isfinite(x)]
            return sum(valid) / len(valid) if valid else 0.0
        limit = min(len(readings), len(mask))
        valid = [float(readings[i]) for i in range(limit) if mask[i] and math.isfinite(readings[i])]
        if not valid:
            return 0.0
        return sum(valid) / len(valid)

    @staticmethod
    def _cosine(a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]) -> float:
        dim = min(len(a), len(b))
        if dim <= 0:
            return 0.0
        dot = sum(a[i] * b[i] for i in range(dim))
        na = math.sqrt(sum(a[i] * a[i] for i in range(dim)))
        nb = math.sqrt(sum(b[i] * b[i] for i in range(dim)))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, dot / (na * nb)))

    @staticmethod
    def _parse_utc(ts_text: str) -> datetime | None:
        if not ts_text:
            return None
        try:
            parsed = datetime.fromisoformat(ts_text.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @classmethod
    def hours_elapsed(cls, from_utc: str, to_utc: str) -> float | None:
        start = cls._parse_utc(from_utc)
        end = cls._parse_utc(to_utc)
        if start is None or end is None:
            return None
        return (end - start).total_seconds() / 3600.0

    @classmethod
    def freshness_score(cls, freshness_hours: float | None, shelf_life_hours: float | None) -> float:
        """Decaying 0..1 freshness score. At/after the shelf-life limit the score is zero."""
        if freshness_hours is None or not math.isfinite(freshness_hours):
            return 0.0
        surplus = 0.0
        if shelf_life_hours is not None and math.isfinite(shelf_life_hours) and shelf_life_hours > 0:
            surplus = shelf_life_hours - freshness_hours
            if surplus <= 0:
                return 0.0
        hours = max(0.0, freshness_hours)
        base = math.exp(-hours / cls.FRESHNESS_DECAY_HOURS)
        if surplus > 0:
            # Fade faster as the batch approaches expiry so near-expiry lots cannot win on aroma alone.
            base = min(base, surplus / max(shelf_life_hours, 1e-6))
        return max(0.0, min(1.0, base))

    @staticmethod
    def expiry_band(remaining_hours: float | None, near_expiry_hours: float) -> str:
        if remaining_hours is None or not math.isfinite(remaining_hours):
            return EXPIRY_BAND_UNKNOWN
        if remaining_hours <= 0:
            return EXPIRY_BAND_CRITICAL
        if remaining_hours <= near_expiry_hours:
            return EXPIRY_BAND_NEAR
        return EXPIRY_BAND_NORMAL

    def _aroma_fit(self, candidate: RankCandidate, request: RankingBatchRequest) -> float:
        """Cosine similarity to the menu aroma when available, else masked mean."""
        if request.menu_aroma and candidate.aroma_readings:
            cosine = self._cosine(request.menu_aroma, candidate.aroma_readings)
            return max(0.0, min(1.0, (cosine + 1.0) / 2.0))
        return self._masked_aroma_mean(candidate.aroma_readings, candidate.reading_mask)

    def _joint_score(self, freshness: float, aroma: float, request: RankingBatchRequest) -> float:
        total = request.freshness_weight + request.aroma_weight
        if total <= 0:
            return 0.0
        return (request.freshness_weight * freshness + request.aroma_weight * aroma) / total

    def _score_single_invariant(
        self,
        candidate: RankCandidate,
        request: RankingBatchRequest,
    ) -> _CandidateScore:
        """Score a candidate using strictly self-contained per-lot features (batch-invariant)."""
        freshness_hours = candidate.freshness_hours
        # Late corrected harvest records recompute freshness from the NEW timestamp.
        if candidate.harvest_utc and request.check_utc:
            rebuilt = self.hours_elapsed(candidate.harvest_utc, request.check_utc)
            if rebuilt is not None:
                freshness_hours = rebuilt
        corrected = bool(
            candidate.recorded_harvest_utc and candidate.recorded_harvest_utc != candidate.harvest_utc
        )

        cache_key = (
            request.config_hash,
            candidate.lot_id,
            round(candidate.base_logit, 8),
            round(candidate.rrf_score, 8),
            round(candidate.propensity, 8),
            tuple(round(v, 6) for v in candidate.aroma_readings),
            tuple(bool(m) for m in candidate.reading_mask),
            round(float(freshness_hours), 8),
            candidate.harvest_utc,
            candidate.recorded_harvest_utc,
            None if candidate.shelf_life_hours is None else round(float(candidate.shelf_life_hours), 8),
            round(float(request.near_expiry_hours), 6),
            round(float(request.freshness_weight), 8),
            round(float(request.aroma_weight), 8),
            tuple(round(float(v), 6) for v in request.menu_aroma),
        )
        cached = self._utility_cache.get(cache_key)
        if cached is not None:
            self._cache_hits += 1
            return _CandidateScore(
                ips_weight=cached.ips_weight,
                raw_utility=cached.raw_utility,
                ips_weighted_utility=cached.ips_weighted_utility,
                masked_aroma_mean=cached.masked_aroma_mean,
                freshness_score=cached.freshness_score,
                aroma_fit=cached.aroma_fit,
                allocation_score=cached.allocation_score,
                remaining_shelf_life_hours=cached.remaining_shelf_life_hours,
                expiry_band=cached.expiry_band,
                harvest_time_corrected=cached.harvest_time_corrected,
                from_cache=True,
            )

        self._cache_misses += 1
        masked_mean = self._masked_aroma_mean(candidate.aroma_readings, candidate.reading_mask)
        fresh = self.freshness_score(freshness_hours, candidate.shelf_life_hours)
        aroma = self._aroma_fit(candidate, request)
        joint = self._joint_score(fresh, aroma, request)
        raw_utility = (
            float(candidate.base_logit)
            + 2.5 * float(candidate.rrf_score)
            + 0.20 * masked_mean
            + 0.30 * joint
        )
        ips_weight = self.compute_ips_weight(candidate.propensity, request.min_propensity, request.cap_weight)
        # Apply bounded IPS multiplier gently around log-utility so extreme logits keep relative separation.
        ips_weighted_utility = raw_utility + math.log(ips_weight)
        remaining = (
            None if candidate.shelf_life_hours is None
            else float(candidate.shelf_life_hours) - freshness_hours
        )
        score = _CandidateScore(
            ips_weight=ips_weight,
            raw_utility=raw_utility,
            ips_weighted_utility=ips_weighted_utility,
            masked_aroma_mean=masked_mean,
            freshness_score=fresh,
            aroma_fit=aroma,
            allocation_score=joint,
            remaining_shelf_life_hours=remaining,
            expiry_band=self.expiry_band(remaining, request.near_expiry_hours),
            harvest_time_corrected=corrected,
            from_cache=False,
        )
        self._utility_cache[cache_key] = score
        return score

    def rank_batch(self, request: RankingBatchRequest) -> RankingBatchResult:
        """Rank compliant truffle lots with IPS debiasing and stable probability calibration."""
        if self._active_config_hash and self._active_config_hash != request.config_hash:
            self.invalidate_cache(request.config_hash, reason="config_hash_mismatch")
        elif not self._active_config_hash:
            self._active_config_hash = request.config_hash

        if not request.candidates:
            return RankingBatchResult(
                request_id=request.request_id,
                config_hash=request.config_hash,
                log_partition=0.0,
                ranked_lots=(),
                empty_batch=True,
            )

        scored: list[tuple[RankCandidate, _CandidateScore]] = [
            (cand, self._score_single_invariant(cand, request)) for cand in request.candidates
        ]
        utilities = [stats.ips_weighted_utility for _, stats in scored]
        log_z = self.stable_logsumexp(utilities)
        probs = self.stable_softmax(utilities, temperature=request.temperature)

        best_aroma = max((stats.aroma_fit for _, stats in scored), default=0.0)
        aroma_floor = best_aroma - max(0.0, request.aroma_tolerance)
        near_expiry_enabled = request.near_expiry_hours > 0

        def band_rank(stats: _CandidateScore) -> int:
            if not near_expiry_enabled:
                return 2
            band = stats.expiry_band
            fits_menu = stats.aroma_fit >= aroma_floor
            if band == EXPIRY_BAND_CRITICAL and fits_menu:
                return 0
            if band == EXPIRY_BAND_NEAR and fits_menu:
                return 1
            return 2

        combined = [
            (cand, stats, prob, band_rank(stats))
            for (cand, stats), prob in zip(scored, probs)
        ]
        # Ordering policy: near-expiry compliant lots first (only if aroma fits), then
        # joint freshness+aroma score, then IPS utility, then lot id for determinism.
        combined.sort(key=lambda row: (row[3], -row[1].allocation_score, -row[1].ips_weighted_utility, row[0].lot_id))

        ranked: list[RankedTruffleLot] = []
        for idx, (cand, stats, prob, br) in enumerate(combined, 1):
            remaining = stats.remaining_shelf_life_hours
            ranked.append(
                RankedTruffleLot(
                    lot_id=cand.lot_id,
                    rank_position=idx,
                    ips_weight=stats.ips_weight,
                    raw_utility=stats.raw_utility,
                    ips_weighted_utility=stats.ips_weighted_utility,
                    calibrated_prob=prob,
                    masked_aroma_mean=stats.masked_aroma_mean,
                    from_cache=stats.from_cache,
                    remaining_shelf_life_hours=-1.0 if remaining is None else remaining,
                    freshness_score=stats.freshness_score,
                    aroma_fit=stats.aroma_fit,
                    allocation_score=stats.allocation_score,
                    expiry_band=stats.expiry_band,
                    promoted_for_expiry=br < 2,
                )
            )

        corrected_ids = tuple(cand.lot_id for cand, stats in scored if stats.harvest_time_corrected)
        return RankingBatchResult(
            request_id=request.request_id,
            config_hash=request.config_hash,
            log_partition=log_z,
            ranked_lots=tuple(ranked),
            empty_batch=False,
            corrected_harvest_lot_ids=corrected_ids,
        )

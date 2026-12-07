"""Priority-arbitrated closed-season and cold-chain thermal gate with config-bound cache."""

from __future__ import annotations

import math
from datetime import datetime, timezone

from .contracts import (
    RULE_PRIORITY_MAP,
    ColdChainPolicy,
    GateDecisionStatus,
    GateVerdict,
    LotComplianceInput,
    RuleConflictDetail,
    SeasonBanWindow,
    ShelfLifeRule,
)


class ClosedSeasonGateService:
    """Evaluates truffle lots under fixed priority: SEASON BAN > SHELF-LIFE EXPIRED > OVER-TEMP > PASS."""

    def __init__(self) -> None:
        self._decision_cache: dict[tuple[str, str, str, str, str, float | None, float, str, str, tuple], GateVerdict] = {}
        self._active_config_hash: str = ""
        self._invalidation_count: int = 0
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    @staticmethod
    def _parse_utc(ts_text: str) -> datetime:
        cleaned = ts_text.strip()
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    @classmethod
    def _safe_parse_utc(cls, ts_text: str) -> datetime | None:
        if not ts_text:
            return None
        try:
            return cls._parse_utc(ts_text)
        except ValueError:
            return None

    @classmethod
    def in_half_open_window(cls, check_utc: str, window: SeasonBanWindow) -> bool:
        """Check strict half-open membership: ban_start_utc <= check_utc < ban_end_utc."""
        ts = cls._parse_utc(check_utc)
        start = cls._parse_utc(window.ban_start_utc)
        end = cls._parse_utc(window.ban_end_utc)
        return start <= ts < end

    def invalidate_cache(self, new_config_hash: str, reason: str = "policy_update") -> int:
        """Clear cached verdicts whenever upstream season/cold-chain policy changes."""
        cleared = len(self._decision_cache)
        self._decision_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, int | str]:
        """Expose cache telemetry for verification and operational diagnostics."""
        return {
            "active_config_hash": self._active_config_hash,
            "entries": len(self._decision_cache),
            "invalidation_count": self._invalidation_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
        }

    @staticmethod
    def shelf_life_rule_for(species: str, policy: ColdChainPolicy) -> ShelfLifeRule | None:
        """Pick the strictest shelf-life rule whose species matches (``*`` is a wildcard)."""
        matches = [
            rule
            for rule in policy.shelf_life_rules
            if rule.species == "*" or rule.species == species
        ]
        if not matches:
            return None
        return min(matches, key=lambda r: (float(r.max_shelf_life_hours), r.rule_id))

    @classmethod
    def elapsed_hours(cls, from_utc: str, to_utc: str) -> float | None:
        """Hours elapsed between two timestamps, or None when either cannot be parsed."""
        start = cls._safe_parse_utc(from_utc)
        end = cls._safe_parse_utc(to_utc)
        if start is None or end is None:
            return None
        return (end - start).total_seconds() / 3600.0

    @classmethod
    def remaining_shelf_life_hours(cls, item: LotComplianceInput, policy: ColdChainPolicy) -> float | None:
        """Hours left before the lot's shelf-life rule expires at check time; None if unknown."""
        rule = cls.shelf_life_rule_for(item.species, policy)
        if rule is None or not item.harvest_utc:
            return None
        elapsed = cls.elapsed_hours(item.harvest_utc, item.check_utc)
        if elapsed is None:
            return None
        return float(rule.max_shelf_life_hours) - elapsed

    def _collect_season_matches(
        self,
        item: LotComplianceInput,
        policy: ColdChainPolicy,
    ) -> list[RuleConflictDetail]:
        """Match season bans against BOTH order time and harvest time (half-open windows)."""
        matches: list[RuleConflictDetail] = []
        for window in policy.season_bans:
            region_match = window.region == "*" or window.region == item.origin_region
            species_match = window.species == "*" or window.species == item.species
            if not (region_match and species_match):
                continue
            triggers: list[dict[str, str]] = []
            if self.in_half_open_window(item.check_utc, window):
                triggers.append({"timestamp": item.check_utc, "kind": "ORDER_TIME"})
            # A batch foraged while closed stays banned even if the order is placed after opening.
            if item.harvest_utc and self.in_half_open_window(item.harvest_utc, window):
                triggers.append({"timestamp": item.harvest_utc, "kind": "HARVEST_TIME"})
            if not triggers:
                continue
            matches.append(
                RuleConflictDetail(
                    rule_id=window.rule_id,
                    status=GateDecisionStatus.CLOSED_SEASON_BAN,
                    priority=RULE_PRIORITY_MAP[GateDecisionStatus.CLOSED_SEASON_BAN],
                    detail=(
                        f"Closed season [{window.ban_start_utc}, {window.ban_end_utc}) matched "
                        f"{'/'.join(t['kind'] for t in triggers)} for {item.origin_region}/{item.species}"
                    ),
                    evidence={
                        "window": {
                            "ban_start_utc": window.ban_start_utc,
                            "ban_end_utc": window.ban_end_utc,
                            "region": window.region,
                            "species": window.species,
                            "authority": window.authority,
                        },
                        "triggers": triggers,
                    },
                )
            )
        return matches

    def _collect_shelf_life_matches(
        self,
        item: LotComplianceInput,
        policy: ColdChainPolicy,
    ) -> list[RuleConflictDetail]:
        """Flag lots that exceed the active per-species fresh-holding limit."""
        rule = self.shelf_life_rule_for(item.species, policy)
        if rule is None or not item.harvest_utc:
            return []
        elapsed = self.elapsed_hours(item.harvest_utc, item.check_utc)
        if elapsed is None:
            return []
        evidence: dict[str, object] = {
            "rule_id": rule.rule_id,
            "species": item.species,
            "max_shelf_life_hours": float(rule.max_shelf_life_hours),
            "harvest_utc": item.harvest_utc,
            "recorded_harvest_utc": item.recorded_harvest_utc,
            "harvest_time_corrected": bool(item.recorded_harvest_utc and item.recorded_harvest_utc != item.harvest_utc),
            "check_utc": item.check_utc,
            "elapsed_hours": round(elapsed, 4),
        }
        if item.prior_release is not None:
            evidence["prior_release"] = {
                "lot_id": item.prior_release.lot_id,
                "released_utc": item.prior_release.released_utc,
                "policy_version": item.prior_release.policy_version,
            }
            evidence["rule_changed_since_release"] = item.prior_release.policy_version != policy.version
        if elapsed <= float(rule.max_shelf_life_hours):
            return []
        return [
            RuleConflictDetail(
                rule_id=rule.rule_id,
                status=GateDecisionStatus.SHELF_LIFE_EXPIRED,
                priority=RULE_PRIORITY_MAP[GateDecisionStatus.SHELF_LIFE_EXPIRED],
                detail=(
                    f"Batch held {elapsed:.2f}h since harvest {item.harvest_utc}, exceeding "
                    f"shelf-life limit {float(rule.max_shelf_life_hours):.2f}h; prior release is void."
                ),
                evidence=evidence,
            )
        ]

    def _collect_matches(
        self,
        item: LotComplianceInput,
        policy: ColdChainPolicy,
    ) -> list[RuleConflictDetail]:
        matches: list[RuleConflictDetail] = []
        effective_temp_limit = (
            min(policy.max_cold_temp_c, item.max_allowed_temp_c)
            if item.max_allowed_temp_c is not None
            else policy.max_cold_temp_c
        )

        # Evaluate all seasonal bans independently of list order, at order AND harvest time.
        matches.extend(self._collect_season_matches(item, policy))
        matches.extend(self._collect_shelf_life_matches(item, policy))

        if item.transit_temp_c is None or not math.isfinite(item.transit_temp_c):
            if policy.require_telemetry:
                matches.append(
                    RuleConflictDetail(
                        rule_id="COLD-SENSOR-TELEMETRY",
                        status=GateDecisionStatus.SENSOR_TELEMETRY_MISSING,
                        priority=RULE_PRIORITY_MAP[GateDecisionStatus.SENSOR_TELEMETRY_MISSING],
                        detail="Cold-chain temperature probe telemetry is missing or non-finite.",
                        evidence={"transit_temp_c": None},
                    )
                )
        elif item.transit_temp_c > effective_temp_limit:
            matches.append(
                RuleConflictDetail(
                    rule_id="COLD-CHAIN-THERMAL-LIMIT",
                    status=GateDecisionStatus.COLD_CHAIN_OVER_TEMP,
                    priority=RULE_PRIORITY_MAP[GateDecisionStatus.COLD_CHAIN_OVER_TEMP],
                    detail=(
                        f"Transit temperature {item.transit_temp_c:.2f}C exceeds cold-chain threshold "
                        f"{effective_temp_limit:.2f}C"
                    ),
                    evidence={
                        "transit_temp_c": float(item.transit_temp_c),
                        "effective_temp_limit_c": float(effective_temp_limit),
                    },
                )
            )

        if not matches:
            matches.append(
                RuleConflictDetail(
                    rule_id="DIRECT-FORAGE-CLEAR",
                    status=GateDecisionStatus.PASS_DIRECT_FORAGE,
                    priority=RULE_PRIORITY_MAP[GateDecisionStatus.PASS_DIRECT_FORAGE],
                    detail=f"In-season and cold-chain compliant (<= {effective_temp_limit:.2f}C).",
                    evidence={"effective_temp_limit_c": float(effective_temp_limit)},
                )
            )

        # Deterministic sorting ensures rule input shuffling never alters arbitration outcome.
        matches.sort(key=lambda m: (-m.priority, m.rule_id))
        return matches

    def evaluate_lot(self, item: LotComplianceInput, policy: ColdChainPolicy) -> GateVerdict:
        """Arbitrate compliance for a single truffle lot with config_hash-bound memoization."""
        if self._active_config_hash and self._active_config_hash != policy.config_hash:
            self.invalidate_cache(policy.config_hash, reason="config_hash_mismatch")
        elif not self._active_config_hash:
            self._active_config_hash = policy.config_hash

        effective_limit = (
            min(policy.max_cold_temp_c, item.max_allowed_temp_c)
            if item.max_allowed_temp_c is not None
            else policy.max_cold_temp_c
        )
        temp_key = None if item.transit_temp_c is None or not math.isfinite(item.transit_temp_c) else round(item.transit_temp_c, 4)
        prior = item.prior_release
        cache_key = (
            policy.config_hash,
            item.lot_id,
            item.species,
            item.origin_region,
            item.check_utc,
            temp_key,
            round(effective_limit, 4),
            item.harvest_utc,
            item.recorded_harvest_utc,
            (prior.lot_id, prior.released_utc, prior.harvest_utc, prior.policy_version) if prior is not None else None,
        )
        cached = self._decision_cache.get(cache_key)
        if cached is not None:
            self._cache_hits += 1
            return GateVerdict(
                lot_id=cached.lot_id,
                allowed=cached.allowed,
                primary_status=cached.primary_status,
                primary_priority=cached.primary_priority,
                reason_code=cached.reason_code,
                config_hash=cached.config_hash,
                matched_rules=cached.matched_rules,
                from_cache=True,
                expired_record_voided=cached.expired_record_voided,
            )

        self._cache_misses += 1
        matches = self._collect_matches(item, policy)
        primary = matches[0]
        allowed = primary.status == GateDecisionStatus.PASS_DIRECT_FORAGE
        # An expired stash voids any prior release; that release record must not be re-issued.
        voided = item.prior_release is not None and primary.status == GateDecisionStatus.SHELF_LIFE_EXPIRED
        verdict = GateVerdict(
            lot_id=item.lot_id,
            allowed=allowed,
            primary_status=primary.status,
            primary_priority=primary.priority,
            reason_code=primary.status.value,
            config_hash=policy.config_hash,
            matched_rules=tuple(matches),
            from_cache=False,
            expired_record_voided=voided,
        )
        self._decision_cache[cache_key] = verdict
        return verdict

    def evaluate_batch(
        self,
        items: list[LotComplianceInput] | tuple[LotComplianceInput, ...],
        policy: ColdChainPolicy,
    ) -> tuple[list[GateVerdict], list[GateVerdict]]:
        """Partition evaluated lots into compliant direct-forage lots and intercepted blocks."""
        compliant: list[GateVerdict] = []
        blocked: list[GateVerdict] = []
        for item in items:
            verdict = self.evaluate_lot(item, policy)
            if verdict.allowed:
                compliant.append(verdict)
            else:
                blocked.append(verdict)
        return compliant, blocked

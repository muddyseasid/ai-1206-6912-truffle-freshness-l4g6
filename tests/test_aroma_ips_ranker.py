"""Unit tests for aroma_ips_ranker IPS debiasing, LogSumExp stability, and batch invariance."""

from __future__ import annotations

import math
import unittest

from truffle_fresh_recall.aroma_ips_ranker import (
    AromaIpsRankerService,
    RankCandidate,
    RankingBatchRequest,
)


class TestAromaIpsRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.ranker = AromaIpsRankerService()

    def test_extreme_logits_shifted_logsumexp_matches_decimal_oracle(self) -> None:
        extreme_logits = [500.0, 498.5, -500.0, 0.0]
        lse = self.ranker.stable_logsumexp(extreme_logits)
        oracle = self.ranker.decimal_logsumexp_oracle(extreme_logits)
        probs = self.ranker.stable_softmax(extreme_logits)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - oracle), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertTrue(all(math.isfinite(p) for p in probs))

    def test_negative_extreme_logits_avoid_zero_division(self) -> None:
        neg_logits = [-500.0, -502.0, -499.0]
        probs = self.ranker.stable_softmax(neg_logits)
        lse = self.ranker.stable_logsumexp(neg_logits)
        oracle = self.ranker.decimal_logsumexp_oracle(neg_logits)

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - oracle), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        self.assertGreater(probs[2], probs[0])

    def test_batch_invariance_single_vs_mixed_batch(self) -> None:
        target = RankCandidate(
            lot_id="LOT-TARGET",
            base_logit=4.0,
            rrf_score=0.048,
            propensity=0.25,
            aroma_readings=(0.9, 0.8, 0.7, 0.0, 0.0, 0.0),
            reading_mask=(True, True, True, False, False, False),
            freshness_hours=6.0,
        )
        distractors = [
            RankCandidate(
                lot_id=f"LOT-PAD-{i}",
                base_logit=float(i * 100 - 200),
                rrf_score=0.02,
                propensity=0.8,
                aroma_readings=(0.5,) * (i + 2),
                reading_mask=(True,) * (i + 2),
                freshness_hours=24.0,
            )
            for i in range(7)
        ]

        single_res = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id="SINGLE",
                config_hash="cfg-inv",
                candidates=(target,),
            )
        )
        self.ranker.invalidate_cache("cfg-inv", reason="fresh_pass")
        mixed_res = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id="MIXED-8",
                config_hash="cfg-inv",
                candidates=tuple([target] + distractors),
            )
        )
        single_item = single_res.ranked_lots[0]
        mixed_item = next(r for r in mixed_res.ranked_lots if r.lot_id == "LOT-TARGET")

        self.assertLess(abs(single_item.raw_utility - mixed_item.raw_utility), 1e-9)
        self.assertLess(abs(single_item.ips_weighted_utility - mixed_item.ips_weighted_utility), 1e-9)
        self.assertLess(abs(single_item.masked_aroma_mean - mixed_item.masked_aroma_mean), 1e-9)

    def test_ips_propensity_clamping_bounds_tail_weights(self) -> None:
        w_zero = self.ranker.compute_ips_weight(0.0, min_propensity=0.05, cap_weight=10.0)
        w_tiny = self.ranker.compute_ips_weight(0.01, min_propensity=0.05, cap_weight=10.0)
        w_high = self.ranker.compute_ips_weight(0.80, min_propensity=0.05, cap_weight=10.0)
        self.assertEqual(w_zero, 10.0)
        self.assertEqual(w_tiny, 10.0)
        self.assertAlmostEqual(w_high, 1.25, places=6)

    def test_ips_debiasing_lifts_underexposed_high_quality_lot(self) -> None:
        popular_mid = RankCandidate(
            lot_id="LOT-POPULAR",
            base_logit=3.5,
            rrf_score=0.04,
            propensity=0.90,
            aroma_readings=(0.8, 0.8),
            reading_mask=(True, True),
        )
        tail_gem = RankCandidate(
            lot_id="LOT-TAIL-GEM",
            base_logit=3.4,
            rrf_score=0.04,
            propensity=0.10,
            aroma_readings=(0.8, 0.8),
            reading_mask=(True, True),
        )
        res = self.ranker.rank_batch(
            RankingBatchRequest(
                request_id="IPS-LIFT",
                config_hash="cfg-ips",
                candidates=(popular_mid, tail_gem),
            )
        )
        self.assertEqual(res.ranked_lots[0].lot_id, "LOT-TAIL-GEM")

    def test_empty_batch_and_cache_invalidation(self) -> None:
        empty_res = self.ranker.rank_batch(
            RankingBatchRequest(request_id="EMPTY", config_hash="cfg-e", candidates=())
        )
        self.assertTrue(empty_res.empty_batch)
        self.assertEqual(empty_res.ranked_lots, ())

        cand = RankCandidate("LOT-1", 2.0, 0.03, 0.5, (0.8,), (True,))
        r1 = self.ranker.rank_batch(RankingBatchRequest("C1", "cfg-1", (cand,)))
        r2 = self.ranker.rank_batch(RankingBatchRequest("C2", "cfg-1", (cand,)))
        self.assertFalse(r1.ranked_lots[0].from_cache)
        self.assertTrue(r2.ranked_lots[0].from_cache)
        cleared = self.ranker.invalidate_cache("cfg-2", reason="policy_change")
        self.assertEqual(cleared, 1)


if __name__ == "__main__":
    unittest.main()


class TestFreshnessAromaOrdering(unittest.TestCase):
    """Joint freshness/aroma ordering plus near-expiry promotion and correction recompute."""

    def setUp(self) -> None:
        self.ranker = AromaIpsRankerService()

    @staticmethod
    def _cand(lot_id, fresh_hours, aroma, shelf, base=3.0, propensity=0.5, harvest="", recorded=""):
        from truffle_fresh_recall.aroma_ips_ranker import RankCandidate as RC

        return RC(
            lot_id=lot_id,
            base_logit=base,
            rrf_score=0.04,
            propensity=propensity,
            aroma_readings=aroma,
            reading_mask=tuple(True for _ in aroma),
            freshness_hours=fresh_hours,
            harvest_utc=harvest,
            recorded_harvest_utc=recorded,
            shelf_life_hours=shelf,
        )

    def _request(self, cands, **kwargs):
        from truffle_fresh_recall.aroma_ips_ranker import RankingBatchRequest as RBR

        base = dict(
            request_id="REQ-FA",
            config_hash="cfg-fa",
            candidates=tuple(cands),
            menu_aroma=(0.95, 0.88, 0.75, 0.60, 0.96, 0.85, 0.95, 0.72),
            check_utc="2026-12-05T10:30:00Z",
            near_expiry_hours=24.0,
        )
        base.update(kwargs)
        return RBR(**base)

    def test_newest_and_aromatic_wins_jointly_without_expiry_band(self) -> None:
        old_aromatic = self._cand("LOT-OLD", fresh_hours=60.0, aroma=(0.99, 0.9, 0.8, 0.6, 0.97, 0.9, 0.99, 0.7), shelf=None)
        fresh_ok = self._cand("LOT-FRESH", fresh_hours=5.0, aroma=(0.9, 0.85, 0.72, 0.58, 0.9, 0.8, 0.91, 0.69), shelf=None)
        res = self.ranker.rank_batch(self._request([old_aromatic, fresh_ok], near_expiry_hours=0.0))
        # With no shelf-life and no near-expiry promotion, fresher batch wins on joint score.
        self.assertEqual(res.ranked_lots[0].lot_id, "LOT-FRESH")
        self.assertEqual(res.ordering_policy, "FRESHNESS_AROMA_JOINT")

    def test_near_expiry_lot_promoted_only_when_aroma_fits_menu(self) -> None:
        # Near-expiry but aromatic: promoted (usable time first).
        near_aromatic = self._cand(
            "LOT-NEAR", fresh_hours=100.0, aroma=(0.94, 0.87, 0.74, 0.6, 0.95, 0.84, 0.94, 0.71), shelf=110.0
        )
        fresh_mid = self._cand(
            "LOT-MID", fresh_hours=6.0, aroma=(0.9, 0.85, 0.72, 0.58, 0.9, 0.8, 0.91, 0.69), shelf=72.0
        )
        res = self.ranker.rank_batch(self._request([near_aromatic, fresh_mid]))
        self.assertEqual(res.ranked_lots[0].lot_id, "LOT-NEAR")
        self.assertEqual(res.ranked_lots[0].expiry_band, "NEAR_EXPIRY")
        self.assertTrue(res.ranked_lots[0].promoted_for_expiry)

    def test_near_expiry_off_menu_not_promoted(self) -> None:
        # Near-expiry with a badly mismatched aroma: not promoted.
        near_offmenu = self._cand(
            "LOT-OFF", fresh_hours=100.0, aroma=(0.01, 0.01, 0.01, 1.0, 0.01, 0.01, 0.01, 1.0), shelf=110.0
        )
        fresh_onmenu = self._cand(
            "LOT-ON", fresh_hours=8.0, aroma=(0.95, 0.88, 0.77, 0.61, 0.96, 0.86, 0.95, 0.72), shelf=72.0
        )
        res = self.ranker.rank_batch(self._request([near_offmenu, fresh_onmenu], aroma_tolerance=0.1))
        self.assertEqual(res.ranked_lots[0].lot_id, "LOT-ON")
        self.assertFalse(res.ranked_lots[0].promoted_for_expiry)

    def test_corrected_harvest_time_recomputes_freshness_and_bypasses_cache(self) -> None:
        # First pass scores with the old (fresh) timestamp and caches it.
        original = self._cand(
            "LOT-LATE", fresh_hours=0.0, aroma=(0.9, 0.85, 0.72, 0.58, 0.9, 0.8, 0.91, 0.69),
            shelf=72.0, harvest="2026-12-05T05:30:00Z",
        )
        first = self.ranker.rank_batch(self._request([original]))
        old_freshness = first.ranked_lots[0].freshness_score
        self.assertGreater(old_freshness, 0.7)

        # Late correction moves the harvest time back four days for the same lot id.
        corrected = self._cand(
            "LOT-LATE", fresh_hours=0.0, aroma=(0.9, 0.85, 0.72, 0.58, 0.9, 0.8, 0.91, 0.69),
            shelf=72.0, harvest="2026-12-01T08:00:00Z",
            recorded="2026-12-05T05:30:00Z",
        )
        res = self.ranker.rank_batch(self._request([corrected]))
        item = res.ranked_lots[0]
        self.assertFalse(item.from_cache)
        self.assertLess(item.freshness_score, old_freshness)
        self.assertLess(item.remaining_shelf_life_hours, 0.0)
        self.assertEqual(res.corrected_harvest_lot_ids, ("LOT-LATE",))


if __name__ == "__main__":
    unittest.main()

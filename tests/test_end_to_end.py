"""End-to-end integration tests across all 8 subpackages, CLI, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from truffle_fresh_recall.cli import main as cli_main
from truffle_fresh_recall.coordinator import TruffleRecallCoordinator
from truffle_fresh_recall.http_service import create_server


class TestEndToEndTrufflePipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e.sqlite3"
        self.export_dir = Path(self.tmpdir.name) / "exports"
        self.coord = TruffleRecallCoordinator(
            db_path=self.db_path,
            export_dir=self.export_dir,
        )

    def tearDown(self) -> None:
        self.coord.ledger.close()
        self.tmpdir.cleanup()

    def test_policy_publish_and_rollback_invalidates_three_modules(self) -> None:
        # Warm caches in closed_season_gate, aroma_ips_ranker, and truffle_dispatch_log
        self.coord.run_procurement_flow(
            {
                "request_id": "REQ-WARM",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 Extra 250g <=4.0℃",
                "order_utc": "2026-12-05T10:00:00Z",
            }
        )
        v1_hash = self.coord.active_policy().config_hash
        self.coord.dispatch_log.summarize(v1_hash)

        self.assertGreater(self.coord.gate.cache_stats()["entries"], 0)
        self.assertGreater(self.coord.ranker.cache_stats()["entries"], 0)
        self.assertGreater(self.coord.dispatch_log.cache_stats()["entries"], 0)

        # Publish stricter thermal policy (v2): caches across all 3 downstream modules must clear
        strict_payload = dict(self.coord.active_policy().payload)
        strict_payload["max_cold_temp_c"] = 2.6
        pub_res = self.coord.publish_policy(
            expected_version=1,
            edition_code="2026-STRICT-COLD",
            payload=strict_payload,
            notes="tighten cold limit",
        )
        self.assertEqual(pub_res["edition"]["version"], 2)
        self.assertGreater(pub_res["cleared_by_module"]["closed_season_gate"], 0)
        self.assertGreater(pub_res["cleared_by_module"]["aroma_ips_ranker"], 0)
        self.assertGreater(pub_res["cleared_by_module"]["truffle_dispatch_log"], 0)
        self.assertEqual(self.coord.gate.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.ranker.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.dispatch_log.cache_stats()["entries"], 0)

        # Re-run procurement under v2, then rollback to v1 and verify invalidation again
        flow_v2 = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-V2",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 Extra 250g",
                "order_utc": "2026-12-05T10:00:00Z",
            }
        )
        # Under 2.6C cap, LOT-PERIGORD-2612-03 (3.1C) is blocked as over-temp
        blocked_ids = {b["lot_id"] for b in flow_v2["blocked_intercepts"]}
        self.assertIn("LOT-PERIGORD-2612-03", blocked_ids)

        rb_res = self.coord.rollback_policy(expected_version=2, target_version=1)
        self.assertEqual(rb_res["edition"]["version"], 3)
        self.assertEqual(self.coord.gate.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.ranker.cache_stats()["entries"], 0)
        self.assertEqual(self.coord.dispatch_log.cache_stats()["entries"], 0)

    def test_demo_suite_processes_dirty_sample_data_with_conservation(self) -> None:
        summary = self.coord.run_demo_suite()
        self.assertEqual(summary["processed_requests"], 4)
        self.assertTrue(summary["first_request_summary"]["conservation_ok"])
        self.assertTrue(summary["chain_verification"]["valid"])
        self.assertTrue(Path(summary["export_receipt"]["output_path"]).is_file())
        self.assertEqual(summary["eval_report"]["empty_relevant_count"], 1)
        self.assertEqual(summary["eval_report"]["empty_predictions_count"], 1)

    def test_degraded_suite_verifies_all_boundary_invariants(self) -> None:
        degraded = self.coord.run_degraded_suite()
        self.assertTrue(degraded["scale_invariance_ok"])
        self.assertEqual(degraded["dual_collision_primary"], "CLOSED_SEASON_BAN")
        self.assertEqual(degraded["dual_collision_matched_count"], 2)
        self.assertLess(degraded["extreme_lse_abs_diff"], 1e-6)
        self.assertTrue(degraded["stale_version_rejected"])
        self.assertEqual(degraded["eval_empty_relevant_count"], 1)

    def test_closed_season_order_blocks_piedmont_alba_in_may(self) -> None:
        flow = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-MAY-BAN",
                "chef_id": "CHEF-MILAN-03",
                "raw_query": "Alba 白松露 300g",
                "order_utc": "2026-05-18T08:00:00Z",
            }
        )
        alba_blocks = [
            b for b in flow["blocked_intercepts"] if b["lot_id"] in {"LOT-ALBA-2612-01", "LOT-ALBA-2612-02"}
        ]
        self.assertEqual(len(alba_blocks), 2)
        for blk in alba_blocks:
            self.assertEqual(blk["primary_status"], "CLOSED_SEASON_BAN")

    def test_http_server_routes_and_stale_policy_conflict(self) -> None:
        server = create_server(host="127.0.0.1", port=0, coordinator=self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["policy_version"], 1)

            req_body = json.dumps({"raw_query": "Alba 白松露 500g", "order_utc": "2026-12-05T10:00:00Z"}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/intent/parse",
                data=req_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(parsed["requested_grams"], 500)

            stale_body = json.dumps(
                {
                    "expected_version": 0,
                    "edition_code": "CONFLICT",
                    "payload": {"max_cold_temp_c": 4.0, "season_bans": []},
                }
            ).encode("utf-8")
            stale_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/policy/publish",
                data=stale_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(stale_req, timeout=3)
            self.assertEqual(http_err.exception.code, 409)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_degraded_subcommands(self) -> None:
        rc_demo = cli_main(
            ["--db-path", str(self.db_path), "--export-dir", str(self.export_dir), "demo"]
        )
        rc_deg = cli_main(
            ["--db-path", str(self.db_path), "--export-dir", str(self.export_dir), "degraded"]
        )
        self.assertEqual(rc_demo, 0)
        self.assertEqual(rc_deg, 0)


if __name__ == "__main__":
    unittest.main()


class TestShelfLifeAndHarvestCorrectionFlow(unittest.TestCase):
    """End-to-end: harvest-time bans, shelf-life voids, late corrections, written basis."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.coord = TruffleRecallCoordinator(
            db_path=Path(self.tmpdir.name) / "flow.sqlite3",
            export_dir=Path(self.tmpdir.name) / "exports",
        )

    def tearDown(self) -> None:
        self.coord.ledger.close()
        self.tmpdir.cleanup()

    def _lots(self):
        return json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "truffle_lots.json").read_text(encoding="utf-8")
        )

    def test_batch_foraged_in_closure_is_blocked_at_open_season_order(self) -> None:
        lots = self._lots()
        lots[0]["harvest_utc"] = "2026-05-18T06:00:00Z"  # foraged mid closed season
        flow = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-OPEN-SEASON",
                "chef_id": "CHEF-MILAN-03",
                "raw_query": "Alba 白松露 300g",
                "order_utc": "2026-12-05T10:00:00Z",
            },
            lots_override=lots,
        )
        blocked = {b["lot_id"]: b for b in flow["blocked_intercepts"]}
        self.assertIn("LOT-ALBA-2612-01", blocked)
        self.assertEqual(blocked["LOT-ALBA-2612-01"]["primary_status"], "CLOSED_SEASON_BAN")
        # The block cites harvest-time evidence, not the (open) order time.
        evidence = blocked["LOT-ALBA-2612-01"]["matched_rules"][0]["evidence"]
        self.assertEqual(evidence["triggers"][0]["kind"], "HARVEST_TIME")

    def test_shelf_life_policy_update_voids_prior_release_and_never_redistributes(self) -> None:
        lots = self._lots()
        # Lot is compliant and released under the default 72h window.
        first = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-FIRST",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 200g <=3.5℃",
                "order_utc": "2026-12-05T10:30:00Z",
            },
            lots_override=lots,
        )
        released = [s for s in first["dispatch_slips"] if s["decision"] == "RELEASE"]
        self.assertTrue(any(s["lot_id"] == "LOT-ALBA-2612-01" for s in released))

        # Publish a shelf-life rule that expires the batch by the time of the retry.
        payload = dict(self.coord.active_policy().payload)
        payload["shelf_life_hours"] = {"tuber_magnatum": 48.0}
        self.coord.publish_policy(expected_version=1, edition_code="2026-TIGHT-SHELF", payload=payload)
        # Retry two days later: 2026-12-05 05:30 harvest -> ~101h, beyond the new 48h limit.
        second = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-RETRY",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 200g <=3.5℃",
                "order_utc": "2026-12-09T11:00:00Z",
            },
            lots_override=lots,
        )
        blocked = {b["lot_id"]: b for b in second["blocked_intercepts"]}
        self.assertIn("LOT-ALBA-2612-01", blocked)
        self.assertEqual(blocked["LOT-ALBA-2612-01"]["primary_status"], "SHELF_LIFE_EXPIRED")
        void_slips = [s for s in second["dispatch_slips"] if s["decision"] == "VOID_PRIOR_RELEASE"]
        self.assertTrue(any(s["lot_id"] == "LOT-ALBA-2612-01" for s in void_slips))
        # The expired batch never enters the compliant pool nor receives grams again.
        self.assertNotIn("LOT-ALBA-2612-01", {c["lot_id"] for c in second["compliant_pool"]})

    def test_late_corrected_harvest_time_recomputes_and_is_written_on_slip(self) -> None:
        lots = self._lots()
        # First request uses the (wrong) fresh harvest time and releases the lot.
        self.coord.run_procurement_flow(
            {
                "request_id": "REQ-BEFORE-CORRECTION",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 200g <=3.5℃",
                "order_utc": "2026-12-05T10:30:00Z",
            },
            lots_override=lots,
        )
        # A late record corrects the harvest time a few hours earlier, still inside the 72h window
        # but after the original run cached a fresher score for the same lot_id.
        lots[0]["recorded_harvest_utc"] = lots[0]["harvest_utc"]
        lots[0]["harvest_utc"] = "2026-12-03T02:30:00Z"
        second = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-AFTER-CORRECTION",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 200g <=3.5℃",
                "order_utc": "2026-12-05T10:30:00Z",
            },
            lots_override=lots,
        )
        self.assertIn("LOT-ALBA-2612-01", second["corrected_harvest_lot_ids"])
        compliant = {c["lot_id"]: c for c in second["compliant_pool"]}
        alba = compliant["LOT-ALBA-2612-01"]
        # 56h at the corrected timestamp (2d8h), not 5h before the correction. Freshness is
        # capped by the remaining-shelf-life ratio: (72 - 56) / 72 = 0.2222.
        self.assertAlmostEqual(alba["freshness_score"], 0.2222, places=3)
        self.assertAlmostEqual(alba["remaining_shelf_life_hours"], 16.0, places=3)
        basis = next(b for b in second["allocation_basis"] if b["lot_id"] == "LOT-ALBA-2612-01")
        self.assertTrue(basis["harvest_time_corrected"])
        self.assertEqual(basis["harvest_utc"], "2026-12-03T02:30:00Z")

    def test_release_slip_states_ordering_and_life_basis(self) -> None:
        flow = self.coord.run_procurement_flow(
            {
                "request_id": "REQ-BASIS",
                "chef_id": "CHEF-PARIS-09",
                "raw_query": "Alba 白松露 200g <=3.5℃",
                "order_utc": "2026-12-05T10:30:00Z",
            }
        )
        self.assertEqual(flow["ordering_policy"], "FRESHNESS_AROMA_JOINT")
        release = next(s for s in flow["dispatch_slips"] if s["decision"] == "RELEASE")
        payload = release["payload"]
        self.assertEqual(payload["basis"], "RANK_ORDERING")
        for key in (
            "freshness_score",
            "aroma_fit",
            "allocation_score",
            "harvest_utc",
            "shelf_life_hours",
            "remaining_shelf_life_hours",
            "ordering_policy",
        ):
            self.assertIn(key, payload)
        basis_row = next(b for b in flow["allocation_basis"] if b["lot_id"] == release["lot_id"])
        self.assertIn("expiry_band", basis_row)


if __name__ == "__main__":
    unittest.main()

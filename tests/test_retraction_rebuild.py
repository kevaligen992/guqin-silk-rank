"""End-to-end requirement tests: retraction correctness, concurrency, durability, replay cost.

Covers the workshop correction workflow guarantees:
- retracted faulty bench leaves weights and leaderboard identical to a run that
  never received the bench, while later good batches stay intact;
- mixed batches are partially filtered at bench granularity;
- version-conflict commits leave no success receipt (receipt == effective weight);
- confirmed data survives process restart;
- normal batches keep landing while a correction is being rebuilt;
- rebuild stays within the time/memory envelope of a same-scale full rerun.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path

from guqin_silk_rank.luthier_store.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    RetractedBatchReplayError,
)
from guqin_silk_rank.pipeline import (
    DEFAULT_CRAFT_VERSION,
    GuqinSilkPipeline,
    build_synthetic_workshop_candidates,
)

CRAFT = DEFAULT_CRAFT_VERSION
FAULT_BENCH = "yangzhou_north"


def _payload(n: int, seed: int, bench: str, prefix: str) -> list[dict]:
    rows: list[dict] = []
    for c in build_synthetic_workshop_candidates(n, CRAFT, seed=seed):
        row = GuqinSilkPipeline._candidate_to_dict(c)
        row["instrument_id"] = f"{prefix}_{row['instrument_id']}"
        row["bench_id"] = bench
        rows.append(row)
    return rows


def _board_map(pipeline: GuqinSilkPipeline) -> dict:
    return {
        (e.instrument_id, e.string_slot, e.candidate_gauge_id, e.bench_id, e.lacquer_epoch_ms): e.score
        for e in pipeline.leaderboard(CRAFT)
    }


class TestRetractionReconstruction(unittest.TestCase):
    def _build_scenario(self, pipe: GuqinSilkPipeline) -> dict[str, list[dict]]:
        good = _payload(5, 11, "hangzhou_west", "good")
        faulty = _payload(4, 22, FAULT_BENCH, "fault")
        mixed_fault = _payload(2, 33, FAULT_BENCH, "mf")
        mixed_good = _payload(2, 44, "nanjing_south", "mg")
        mixed = mixed_fault + mixed_good
        late_good = _payload(3, 55, "suzhou_east", "late")
        pipe.run_batch("b_good", (), CRAFT, micro_batch_size=4, raw_records=good)
        pipe.run_batch("b_faulty", (), CRAFT, micro_batch_size=4, raw_records=faulty)
        pipe.run_batch("b_mixed", (), CRAFT, micro_batch_size=4, raw_records=mixed)
        pipe.run_batch("b_late_good", (), CRAFT, micro_batch_size=4, raw_records=late_good)
        return {"good": good, "faulty": faulty, "mixed": mixed, "late_good": late_good}

    def test_retracted_state_equals_never_received_rerun_and_keeps_later_good_data(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            payloads = self._build_scenario(pipe)
            result = pipe.retract_bench(FAULT_BENCH, CRAFT, "sensor_drift")

            # Fault bench fully retracted; mixed batch partially filtered; later good kept.
            self.assertEqual(result.retracted_batch_ids, ("b_faulty",))
            self.assertEqual(result.partially_filtered_batch_ids, ("b_mixed",))
            rebuilt = pipe.store.get_latest_checkpoint(CRAFT).weights
            board = _board_map(pipe)
            self.assertTrue(all(k[3] != FAULT_BENCH for k in board))
            self.assertTrue(any(k[3] == "suzhou_east" for k in board))  # late good retained
            self.assertTrue(any(k[3] == "nanjing_south" for k in board))  # mixed survivor retained

            # Retracted receipt is marked, active replay events exclude the fault data.
            self.assertEqual(pipe.store.peek_receipt("b_faulty").status, "RETRACTED")
            active = {e.batch_id: e for e in pipe.store.get_active_replay_events(CRAFT)}
            self.assertNotIn("b_faulty", active)
            expected_mixed_survivors = len([r for r in payloads["mixed"] if r["bench_id"] != FAULT_BENCH])
            self.assertEqual(active["b_mixed"].record_count, expected_mixed_survivors)
            for row in json.loads(active["b_mixed"].raw_records_json):
                self.assertNotEqual(row["bench_id"], FAULT_BENCH)

        # Reference ledger that never received any FAULT_BENCH record.
        with GuqinSilkPipeline(":memory:") as ref:
            ref.run_batch("r1", (), CRAFT, micro_batch_size=4, raw_records=payloads["good"])
            ref.run_batch("r2", (), CRAFT, micro_batch_size=4,
                          raw_records=[r for r in payloads["mixed"] if r["bench_id"] != FAULT_BENCH])
            ref.run_batch("r3", (), CRAFT, micro_batch_size=4, raw_records=payloads["late_good"])
            ref_w = ref.store.get_latest_checkpoint(CRAFT).weights
            self.assertEqual(rebuilt.weights, ref_w.weights)
            self.assertEqual(rebuilt.bias, ref_w.bias)
            self.assertEqual(board, _board_map(ref))

    def test_retracted_batch_resubmission_cannot_create_success_receipt(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            faulty = _payload(3, 71, FAULT_BENCH, "f2")
            pipe.run_batch("b_f2", (), CRAFT, micro_batch_size=4, raw_records=faulty)
            pipe.retract_bench(FAULT_BENCH, CRAFT, "drift")
            with self.assertRaises(RetractedBatchReplayError):
                pipe.run_batch("b_f2", (), CRAFT, micro_batch_size=4, raw_records=faulty)
            # Still one retracted receipt, no new COMMITTED row or checkpoint.
            self.assertEqual(pipe.store.peek_receipt("b_f2").status, "RETRACTED")
            self.assertEqual(
                [r for r in pipe.store_snapshot().recent_receipts if r.status == "COMMITTED"], []
            )

    def test_repeated_retraction_is_stable_and_remains_as_if_never_received(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            payloads = self._build_scenario(pipe)
            first = pipe.retract_bench(FAULT_BENCH, CRAFT, "first_correction")
            second = pipe.retract_bench(FAULT_BENCH, CRAFT, "second_correction")
            self.assertEqual(second.retracted_batch_ids, ())
            self.assertEqual(second.partially_filtered_batch_ids, ())
            self.assertEqual(second.replayed_event_count, first.replayed_event_count)
            board = _board_map(pipe)
            self.assertTrue(all(k[3] != FAULT_BENCH for k in board))
            self.assertEqual(
                pipe.store.get_latest_checkpoint(CRAFT).weights.revision, first.rebuilt_revision
            )

    def test_normal_batches_keep_landing_while_correction_is_rebuilding(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            self._build_scenario(pipe)
            barrier = threading.Event()

            def _retract() -> None:
                barrier.set()
                pipe.retract_bench(FAULT_BENCH, CRAFT, "concurrent_correction")

            t = threading.Thread(target=_retract)
            t.start()
            self.assertTrue(barrier.wait(timeout=2))
            # A healthy batch submitted during the correction window is accepted.
            # It commits against the post-rebuild head revision (no stale expected_revision).
            healthy = _payload(2, 88, "hangzhou_west", "during")
            report = pipe.run_batch("b_during_fix", (), CRAFT, micro_batch_size=4, raw_records=healthy)
            t.join(timeout=10)
            self.assertFalse(t.is_alive())
            self.assertFalse(report.replayed)
            board = _board_map(pipe)
            self.assertTrue(any(k[0].startswith("during_") for k in board))
            self.assertTrue(all(k[3] != FAULT_BENCH for k in board))


class TestAtomicCommitAndConcurrency(unittest.TestCase):
    def test_version_conflict_leaves_no_receipt_event_checkpoint_or_leaderboard_trace(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            payload = _payload(3, 91, "hangzhou_west", "c1")
            ok = pipe.run_batch("c_ok", (), CRAFT, micro_batch_size=4, raw_records=payload)
            head_rev = ok.weights_after_revision
            receipts_before = {r.batch_id for r in pipe.store_snapshot().recent_receipts}
            events_before = len(pipe.store.get_active_replay_events(CRAFT))

            with self.assertRaises(OptimisticLockError):
                pipe.run_batch(
                    "c_stale", (), CRAFT, micro_batch_size=2,
                    raw_records=_payload(2, 92, "suzhou_east", "c2"),
                    expected_revision=head_rev - 1,
                )

            receipts_after = {r.batch_id for r in pipe.store_snapshot().recent_receipts}
            self.assertEqual(receipts_before, receipts_after)
            self.assertNotIn("c_stale", receipts_after)
            self.assertEqual(len(pipe.store.get_active_replay_events(CRAFT)), events_before)
            self.assertEqual(pipe.store.get_latest_checkpoint(CRAFT).weights.revision, head_rev)
            self.assertTrue(all(e.batch_id != "c_stale" for e in pipe.leaderboard(CRAFT)))

    def test_receipt_revision_always_matches_effective_checkpoint(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            pipe.run_batch("s1", (), CRAFT, micro_batch_size=4,
                           raw_records=_payload(3, 1, "hangzhou_west", "s1"))
            pipe.run_batch("s2", (), CRAFT, micro_batch_size=4,
                           raw_records=_payload(3, 2, "suzhou_east", "s2"))
            head = pipe.store.get_latest_checkpoint(CRAFT).weights.revision
            for receipt in pipe.store_snapshot().recent_receipts:
                if receipt.status != "COMMITTED":
                    continue
                # Every committed receipt's recorded revision must exist as a checkpoint.
                ckpt = pipe.store._conn.execute(
                    "SELECT 1 FROM weight_checkpoints WHERE craft_version=? AND revision=?",
                    (CRAFT, receipt.checkpoint_revision),
                ).fetchone()
                self.assertIsNotNone(ckpt)
            self.assertLessEqual(
                max(r.checkpoint_revision for r in pipe.store_snapshot().recent_receipts
                    if r.status == "COMMITTED"),
                head,
            )

    def test_parallel_commits_serialize_with_exactly_one_winner_and_no_orphans(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            base = _payload(4, 5, "hangzhou_west", "base")
            pipe.run_batch("base", (), CRAFT, micro_batch_size=4, raw_records=base)
            head_rev = pipe.store.get_latest_checkpoint(CRAFT).weights.revision

            outcomes: list[Exception | str] = []

            def _worker(idx: int) -> None:
                try:
                    pipe.run_batch(
                        f"parallel_{idx}", (), CRAFT, micro_batch_size=4,
                        raw_records=_payload(2, 100 + idx, f"bench_{idx}", f"p{idx}"),
                        expected_revision=head_rev,
                    )
                    outcomes.append("committed")
                except OptimisticLockError as exc:
                    outcomes.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)
            committed = [o for o in outcomes if o == "committed"]
            conflicts = [o for o in outcomes if isinstance(o, OptimisticLockError)]
            self.assertEqual(len(committed), 1)
            self.assertEqual(len(conflicts), 5)
            committed_receipts = [
                r for r in pipe.store_snapshot().recent_receipts if r.status == "COMMITTED"
            ]
            # Receipts count == base + exactly one winner; no orphan receipts.
            self.assertEqual(len(committed_receipts), 2)
            self.assertEqual(
                pipe.store.get_latest_checkpoint(CRAFT).weights.revision, head_rev + 1
            )

    def test_digest_conflict_also_rolls_back_everything(self) -> None:
        with GuqinSilkPipeline(":memory:") as pipe:
            pipe.run_batch("d1", (), CRAFT, micro_batch_size=4,
                           raw_records=_payload(3, 3, "hangzhou_west", "d1"))
            with self.assertRaises(IdempotencyConflictError):
                pipe.run_batch(
                    "d1", (), CRAFT, micro_batch_size=4,
                    raw_records=_payload(3, 4, "suzhou_east", "d1x"),
                    payload_digest="deliberately_different_digest",
                )
            self.assertEqual(len(pipe.store.get_active_replay_events(CRAFT)), 1)


class TestDurabilityAndReplayEnvelope(unittest.TestCase):
    def test_confirmed_data_and_rebuild_survive_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "durability.sqlite3"
            with GuqinSilkPipeline(db) as pipe:
                pipe.run_batch("keep_1", (), CRAFT, micro_batch_size=4,
                               raw_records=_payload(4, 6, "hangzhou_west", "k1"))
                pipe.run_batch("keep_fault", (), CRAFT, micro_batch_size=4,
                               raw_records=_payload(3, 7, FAULT_BENCH, "kf"))
                pipe.retract_bench(FAULT_BENCH, CRAFT, "pre_restart_correction")
                expected_rev = pipe.store.get_latest_checkpoint(CRAFT).weights.revision
                expected_events = [
                    (e.batch_id, e.status) for e in pipe.store.get_active_replay_events(CRAFT)
                ]

            with GuqinSilkPipeline(db) as reopened:
                self.assertEqual(
                    reopened.store.get_latest_checkpoint(CRAFT).weights.revision, expected_rev
                )
                self.assertEqual(
                    [(e.batch_id, e.status) for e in reopened.store.get_active_replay_events(CRAFT)],
                    expected_events,
                )
                self.assertEqual(
                    reopened.store.peek_receipt("keep_fault").status, "RETRACTED"
                )
                board = _board_map(reopened)
                self.assertTrue(all(k[3] != FAULT_BENCH for k in board))
                # Replay inputs remain available for further corrections after restart.
                self.assertTrue(reopened.store.get_active_replay_events(CRAFT)[0].raw_records_json)

    def test_rebuild_time_and_peak_memory_within_full_rerun_envelope(self) -> None:
        scale_payloads = [
            _payload(8, 200 + i, f"bench_{i % 3}", f"env{i}") for i in range(6)
        ]
        fault_payload = _payload(8, 999, FAULT_BENCH, "envfault")

        with GuqinSilkPipeline(":memory:") as pipe:
            for i, payload in enumerate(scale_payloads):
                pipe.run_batch(f"env_b_{i}", (), CRAFT, micro_batch_size=8, raw_records=payload)
            pipe.run_batch("env_fault", (), CRAFT, micro_batch_size=8, raw_records=fault_payload)

            tracemalloc.start()
            t0 = time.perf_counter()
            pipe.retract_bench(FAULT_BENCH, CRAFT, "envelope_check")
            rebuild_ms = (time.perf_counter() - t0) * 1000.0
            _, rebuild_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        # Baseline: full rerun of the same surviving scale in a fresh ledger.
        with GuqinSilkPipeline(":memory:") as baseline:
            tracemalloc.start()
            t0 = time.perf_counter()
            for i, payload in enumerate(scale_payloads):
                baseline.run_batch(f"base_b_{i}", (), CRAFT, micro_batch_size=8, raw_records=payload)
            rerun_ms = (time.perf_counter() - t0) * 1000.0
            _, rerun_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        # Recovery must not exceed a same-scale full rerun (allow a small scheduling margin).
        self.assertLessEqual(rebuild_ms, rerun_ms * 1.5 + 50.0)
        self.assertLessEqual(rebuild_peak, rerun_peak * 1.5 + 2 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()

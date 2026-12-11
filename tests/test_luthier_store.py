"""Unit tests for the event-sourced SQLite WAL ledger, atomic commits, and rebuild-on-retraction."""

from __future__ import annotations

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from guqin_silk_rank.luthier_store import (
    IdempotencyConflictError,
    LuthierLedgerStore,
    OptimisticLockError,
    ReplayBatchInput,
    ReplayBatchOutcome,
    RetractedBatchReplayError,
)
from guqin_silk_rank.timbre_rank import RankerWeights

CRAFT = "tang_v2026_04"


def _w(revision: int, bias: str = "0.50") -> RankerWeights:
    base = RankerWeights.initial(CRAFT)
    return RankerWeights(CRAFT, revision, base.weights, Decimal(bias))


def _ranked_rows(prefix: str, bench: str) -> list[tuple]:
    return [(f"qin_{prefix}", 1, "tai_gu_1", bench, 1760000001000, Decimal("0.9"), 1)]


class TestLuthierStore(unittest.TestCase):
    def test_sqlite_wal_mode_enabled_on_file_backed_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "workshop_ledger.sqlite3"
            with LuthierLedgerStore(db_file) as store:
                self.assertEqual(store.journal_mode, "wal")
                rule = store.register_craft_rule(CRAFT, "Tang rule", "cavity_2026_r2")
                self.assertEqual(rule.craft_version, CRAFT)

    def test_atomic_commit_persists_receipt_event_checkpoint_and_leaderboard_together(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            w1 = _w(1, "0.51")
            result = store.commit_batch_atomically(
                batch_id="batch_100", craft_version=CRAFT, bench_id="suzhou_east",
                payload_digest="sha256_aaa", record_count=12, active_weight=Decimal("10.5"),
                fold_digest="fold_xyz", expected_revision=0, weights_after=w1,
                micro_batch_size=4, window_json=None, raw_records_json="[]",
                ranked_rows=_ranked_rows("a", "suzhou_east"),
            )
            self.assertFalse(result.replayed)
            self.assertEqual(result.receipt.checkpoint_revision, 1)
            latest = store.get_latest_checkpoint(CRAFT)
            assert latest is not None
            self.assertEqual(latest.weights.revision, 1)
            self.assertEqual(len(store.get_active_replay_events(CRAFT)), 1)
            self.assertEqual(len(store.get_leaderboard(CRAFT)), 1)

    def test_idempotent_replay_returns_stored_receipt_without_duplicate_writes(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            w1 = _w(1)
            kwargs = dict(
                craft_version=CRAFT, bench_id="suzhou_east", payload_digest="sha256_aaa",
                record_count=12, active_weight=Decimal("10.5"), fold_digest="fold_xyz",
                expected_revision=0, weights_after=w1, micro_batch_size=4, window_json=None,
                raw_records_json="[]", ranked_rows=_ranked_rows("a", "suzhou_east"),
            )
            first = store.commit_batch_atomically(batch_id="batch_100", **kwargs)
            self.assertFalse(first.replayed)
            replay = store.commit_batch_atomically(batch_id="batch_100", **kwargs)
            self.assertTrue(replay.replayed)
            self.assertEqual(len(store.get_active_replay_events(CRAFT)), 1)
            self.assertEqual(len(store.get_leaderboard(CRAFT)), 1)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch_atomically(
                    batch_id="batch_100", craft_version=CRAFT, bench_id="suzhou_east",
                    payload_digest="sha256_tampered", record_count=12, active_weight=Decimal("10.5"),
                    fold_digest="fold_xyz", expected_revision=0, weights_after=None,
                    micro_batch_size=4, window_json=None, raw_records_json="[]", ranked_rows=[],
                )
            # Digest conflict must not have inserted anything extra.
            self.assertEqual(len(store.get_active_replay_events(CRAFT)), 1)

    def test_optimistic_lock_conflict_rolls_back_receipt_event_and_checkpoint(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.save_checkpoint(_w(1, "0.51"), expected_revision=0, fold_digest="fold_1")
            with self.assertRaises(OptimisticLockError):
                store.commit_batch_atomically(
                    batch_id="stale_batch", craft_version=CRAFT, bench_id="suzhou_east",
                    payload_digest="d_stale", record_count=4, active_weight=Decimal("4"),
                    fold_digest="fold_stale", expected_revision=0, weights_after=_w(2),
                    micro_batch_size=2, window_json=None, raw_records_json="[]", ranked_rows=[],
                )
            self.assertIsNone(store.peek_receipt("stale_batch"))
            self.assertEqual(store.get_active_replay_events(CRAFT), [])
            self.assertEqual(store.get_leaderboard(CRAFT), ())
            latest = store.get_latest_checkpoint(CRAFT)
            assert latest is not None
            self.assertEqual(latest.weights.revision, 1)

    def test_optimistic_lock_prevents_stale_checkpoint_overwrite(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.save_checkpoint(_w(1, "0.51"), expected_revision=0, fold_digest="fold_1")
            with self.assertRaises(OptimisticLockError):
                store.save_checkpoint(_w(2, "0.52"), expected_revision=0, fold_digest="fold_stale")
            saved = store.save_checkpoint(_w(2, "0.53"), expected_revision=1, fold_digest="fold_2")
            self.assertEqual(saved.weights.revision, 2)

    @staticmethod
    def _fake_replay(inputs):
        """Deterministic stand-in rebuild callback advancing one revision per event."""
        outcomes = []
        w = RankerWeights.initial(inputs[0].craft_version) if inputs else None
        for inp in inputs:
            assert isinstance(inp, ReplayBatchInput)
            w = RankerWeights(inp.craft_version, w.revision + 1, w.weights, w.bias + Decimal("0.01"))
            outcomes.append(
                ReplayBatchOutcome(
                    seq=inp.seq, batch_id=inp.batch_id, fold_digest=f"fold_{inp.seq}",
                    active_weight=Decimal("8"), checkpoint_revision=w.revision, weights=w,
                    advanced_revision=True,
                    ranked_rows=[("qin", 1, "g", inp.batch_id and "bench_x", 1, Decimal("0.5"), 1)],
                )
            )
        return outcomes

    def test_retraction_rebuilds_from_surviving_events_and_drops_faulty_bench_rows(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.commit_batch_atomically(
                batch_id="b_ok", craft_version=CRAFT, bench_id="suzhou_east", payload_digest="d1",
                record_count=8, active_weight=Decimal("8"), fold_digest="f1", expected_revision=0,
                weights_after=_w(1), micro_batch_size=4, window_json=None,
                raw_records_json='[{"bench_id":"suzhou_east"}]',
                ranked_rows=_ranked_rows("ok", "suzhou_east"),
            )
            store.commit_batch_atomically(
                batch_id="b_bad", craft_version=CRAFT, bench_id="yangzhou_north", payload_digest="d2",
                record_count=8, active_weight=Decimal("8"), fold_digest="f2", expected_revision=1,
                weights_after=_w(2), micro_batch_size=4, window_json=None,
                raw_records_json='[{"bench_id":"yangzhou_north"}]',
                ranked_rows=_ranked_rows("bad", "yangzhou_north"),
            )

            res = store.retract_bench_shard(
                bench_id="yangzhou_north", craft_version=CRAFT,
                reason="pickup_calibration_drift", replay_callback=self._fake_replay,
            )
            self.assertEqual(res.retracted_batch_ids, ("b_bad",))
            self.assertEqual(res.replayed_event_count, 1)
            bad_receipt = store.peek_receipt("b_bad")
            assert bad_receipt is not None
            self.assertEqual(bad_receipt.status, "RETRACTED")
            ok_receipt = store.peek_receipt("b_ok")
            assert ok_receipt is not None
            self.assertEqual(ok_receipt.status, "COMMITTED")
            board = store.get_leaderboard(CRAFT)
            self.assertTrue(all(e.bench_id != "yangzhou_north" for e in board))
            events = store.get_active_replay_events(CRAFT)
            self.assertEqual([e.batch_id for e in events], ["b_ok"])

            # Resubmitting a retracted batch_id must be rejected, not silently replayed.
            with self.assertRaises(RetractedBatchReplayError):
                store.commit_batch_atomically(
                    batch_id="b_bad", craft_version=CRAFT, bench_id="yangzhou_north",
                    payload_digest="d2", record_count=8, active_weight=Decimal("8"),
                    fold_digest="f2", expected_revision=1, weights_after=None,
                    micro_batch_size=4, window_json=None,
                    raw_records_json='[{"bench_id":"yangzhou_north"}]', ranked_rows=[],
                )

    def test_mixed_batch_is_partially_filtered_not_fully_retracted(self) -> None:
        mixed_payload = '[{"bench_id":"yangzhou_north"},{"bench_id":"suzhou_east"}]'
        with LuthierLedgerStore(":memory:") as store:
            store.commit_batch_atomically(
                batch_id="b_mix", craft_version=CRAFT, bench_id="suzhou_east,yangzhou_north",
                payload_digest="dm", record_count=2, active_weight=Decimal("2"), fold_digest="fm",
                expected_revision=0, weights_after=_w(1), micro_batch_size=2, window_json=None,
                raw_records_json=mixed_payload, ranked_rows=[],
            )
            res = store.retract_bench_shard(
                "yangzhou_north", CRAFT, "drift", replay_callback=self._fake_replay,
            )
            self.assertEqual(res.retracted_batch_ids, ())
            self.assertEqual(res.partially_filtered_batch_ids, ("b_mix",))
            events = store.get_active_replay_events(CRAFT)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].record_count, 1)
            import json as _json

            self.assertEqual(_json.loads(events[0].raw_records_json), [{"bench_id": "suzhou_east"}])

    def test_snapshot_reports_rules_receipts_and_latest_checkpoints(self) -> None:
        with LuthierLedgerStore(":memory:") as store:
            store.register_craft_rule(CRAFT, "Tang", "cavity_2026_r2")
            store.register_craft_rule("song_v2026_05", "Song", "cavity_2026_r2")
            store.commit_batch_atomically(
                batch_id="b1", craft_version=CRAFT, bench_id="suzhou_east", payload_digest="dg1",
                record_count=4, active_weight=Decimal("4"), fold_digest="fd_1", expected_revision=0,
                weights_after=_w(1, "0.49"), micro_batch_size=4, window_json=None,
                raw_records_json="[]", ranked_rows=[],
            )
            snap = store.snapshot()
            self.assertEqual(len(snap.rules), 2)
            self.assertEqual(len(snap.recent_receipts), 1)
            self.assertIn(CRAFT, snap.latest_checkpoints)

    def test_checkpoint_and_events_persist_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "persist.sqlite3"
            precise_bias = Decimal("0.123456789012345678901234")
            w0 = RankerWeights.initial(CRAFT)
            w1 = RankerWeights(CRAFT, 1, w0.weights, precise_bias, Decimal("12.25"), Decimal("0.42"), True)
            with LuthierLedgerStore(db_file) as store:
                store.commit_batch_atomically(
                    batch_id="b_persist", craft_version=CRAFT, bench_id="suzhou_east",
                    payload_digest="dig", record_count=2, active_weight=Decimal("2"),
                    fold_digest="fd_persist", expected_revision=0, weights_after=w1,
                    micro_batch_size=2, window_json=None,
                    raw_records_json='[{"bench_id":"suzhou_east","x":1}]', ranked_rows=[],
                )
            with LuthierLedgerStore(db_file) as reopened:
                loaded = reopened.get_latest_checkpoint(CRAFT)
                assert loaded is not None
                self.assertEqual(loaded.weights.bias, precise_bias)
                self.assertTrue(loaded.weights.clipped)
                events = reopened.get_active_replay_events(CRAFT)
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0].batch_id, "b_persist")
                import json as _json

                self.assertEqual(_json.loads(events[0].raw_records_json)[0]["x"], 1)


if __name__ == "__main__":
    unittest.main()

"""Command-line interface for guqin silk-string ranking demo, benchmarks, fault replay, and server."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from typing import Sequence

from guqin_silk_rank.acoustic_diff.service import AcousticReconciler
from guqin_silk_rank.luthier_store.contracts import IdempotencyConflictError, OptimisticLockError
from guqin_silk_rank.overtone_fold.service import merge_feature_moments, reduce_shifted_series
from guqin_silk_rank.paulownia_in.service import PaulowniaIngestService
from guqin_silk_rank.tension_norm.service import TensionFeatureScaler
from guqin_silk_rank.timbre_rank.contracts import CraftVersionConflictError, RankerWeights
from guqin_silk_rank.timbre_rank.service import TimbreRankerService
from guqin_silk_rank.warp_shield.service import SoundboardWarpShield

from .http_api import create_http_server, serialize_run_report
from .pipeline import DEFAULT_CRAFT_VERSION, GuqinSilkPipeline, build_synthetic_workshop_candidates


def run_demo_command() -> dict[str, object]:
    """Run an end-to-end demonstration including five-state batch-invariance audit."""
    candidates = build_synthetic_workshop_candidates(12, DEFAULT_CRAFT_VERSION, seed=1420, include_edge_cases=True)
    with GuqinSilkPipeline(db_path=":memory:") as pipe:
        report = pipe.run_batch("demo_batch_001", candidates, DEFAULT_CRAFT_VERSION, micro_batch_size=4)
        parity = pipe.run_five_state_audit(candidates, DEFAULT_CRAFT_VERSION, micro_batch_size=4)
        return {
            "mode": "demo",
            "batch_summary": serialize_run_report(report),
            "five_state_parity": {
                "all_passed": parity.all_passed,
                "reference_digest": parity.reference_digest,
                "max_weight_residual": str(parity.max_weight_residual_overall),
                "max_score_residual": str(parity.max_score_residual_overall),
                "modes": [
                    {
                        "mode": m.mode_name,
                        "digest_match": m.fold_digest == parity.reference_digest,
                        "exact_rank_match": m.exact_rank_match,
                        "max_weight_residual": str(m.max_weight_residual),
                        "max_score_residual": str(m.max_score_residual),
                    }
                    for m in parity.modes
                ],
            },
        }


def run_bench_command(instruments: int, batch_size: int) -> dict[str, object]:
    """Run O(N) scaling benchmark reporting throughput, P95 latency, and tracemalloc peak KB."""
    ingest, scaler, shield = PaulowniaIngestService(), TensionFeatureScaler(), SoundboardWarpShield()
    half = max(20, instruments // 2)
    scales = (half, max(half + 10, instruments))

    def _build(n_inst: int):
        ing = ingest.ingest(build_synthetic_workshop_candidates(n_inst, DEFAULT_CRAFT_VERSION, 1420), expected_craft_version=DEFAULT_CRAFT_VERSION)
        prof = scaler.fit(ing.active_records, DEFAULT_CRAFT_VERSION)
        return shield.adjudicate(scaler.transform(ing.active_records, prof)).items

    bench = AcousticReconciler().run_scaling_benchmark(_build, scales, DEFAULT_CRAFT_VERSION, batch_size)
    primary = bench.points[-1]
    return {
        "mode": "bench",
        "instruments": primary.instruments,
        "candidates": primary.candidates,
        "batch_size": primary.batch_size,
        "elapsed_ms": primary.elapsed_ms,
        "throughput_cps": primary.throughput_cps,
        "p95_ms": primary.p95_ms,
        "peak_kb": primary.peak_kb,
        "linear_scaling_ratio": bench.linear_scaling_ratio,
        "within_linear_envelope": bench.within_linear_envelope,
        "probes": [
            {"instruments": p.instruments, "candidates": p.candidates, "elapsed_ms": p.elapsed_ms, "throughput_cps": p.throughput_cps, "p95_ms": p.p95_ms, "peak_kb": p.peak_kb}
            for p in bench.points
        ],
    }


def _build_bench_payloads(seed: int) -> dict[str, list[dict]]:
    """Build disjoint good / faulty / mixed / late-good batches sharing a fault bench.

    Instrument ids are namespaced per batch so canonical keys never collide
    across batches even when reusing the same synthetic seed space. Only the
    faulty single-bench batch and the fault-bench slice of the mixed batch use
    the fault bench ``yangzhou_north``.
    """
    from .pipeline import GuqinSilkPipeline

    def _rows(n: int, sub_seed: int, prefix: str, bench: str) -> list[dict]:
        out: list[dict] = []
        for c in build_synthetic_workshop_candidates(n, "tang_v2026_04", seed=sub_seed):
            row = GuqinSilkPipeline._candidate_to_dict(c)
            row["instrument_id"] = f"{prefix}_{row['instrument_id']}"
            row["bench_id"] = bench
            out.append(row)
        return out

    payloads: dict[str, list[dict]] = {
        # Mixed batch: one slice from the fault bench, one healthy slice.
        "mixed": (
            _rows(2, seed, "mixfault", "yangzhou_north")
            + _rows(2, seed + 1, "mixgood", "hangzhou_west")
        ),
        "faulty": _rows(4, seed + 100, "fault", "yangzhou_north"),
        "good": _rows(5, seed + 300, "good", "hangzhou_west"),
        "late_good": _rows(3, seed + 200, "late", "nanjing_south"),
    }
    return payloads


def run_fault_replay_command() -> dict[str, object]:
    """Replay workshop failure drills: offsets, version switch, idempotency, lock, retraction."""
    base = Decimal("1000000000")
    series = [(base + Decimal(str(i)) * Decimal("0.001"), Decimal("1")) for i in range(1, 21)]
    full_m = reduce_shifted_series("offset_tension", series)
    merged_m = merge_feature_moments(reduce_shifted_series("offset_tension", series[:7]), reduce_shifted_series("offset_tension", series[7:]))
    offset_err = abs(full_m.variance() - merged_m.variance())

    cands = build_synthetic_workshop_candidates(4, "tang_v2026_04", seed=7)
    ing = PaulowniaIngestService().ingest(cands, expected_craft_version="tang_v2026_04")
    scaler = TensionFeatureScaler()
    sh = SoundboardWarpShield().adjudicate(scaler.transform(ing.active_records, scaler.fit(ing.active_records, "tang_v2026_04")))

    ranker = TimbreRankerService("tang_v2026_04")
    ranker.accumulate_micro_batch(sh.items[:4], RankerWeights.initial("tang_v2026_04"))
    conflict_blocked = False
    try:
        ranker.accumulate_micro_batch(sh.items[:2], RankerWeights.initial("song_v2026_05"))
    except CraftVersionConflictError:
        conflict_blocked = True
    discarded = ranker.switch_craft_version("song_v2026_05")
    zeroed = ranker.accumulator_snapshot().accumulated_weight == Decimal("0")

    with GuqinSilkPipeline(db_path=":memory:") as pipe:
        r1 = pipe.run_batch("fault_batch_a", cands, "tang_v2026_04", micro_batch_size=4)
        r1_retry = pipe.run_batch("fault_batch_a", cands, "tang_v2026_04", micro_batch_size=4)
        idemp_blocked = lock_blocked = orphan_blocked = False
        try:
            pipe.run_batch("fault_batch_a", cands[:4], "tang_v2026_04", micro_batch_size=2, payload_digest="tampered")
        except IdempotencyConflictError:
            idemp_blocked = True
        try:
            pipe.store.save_checkpoint(RankerWeights.initial("tang_v2026_04"), expected_revision=0, fold_digest="stale")
        except OptimisticLockError:
            lock_blocked = True

        # Version-conflict commit must leave neither receipt nor checkpoint behind.
        before_receipts = len(pipe.store_snapshot().recent_receipts)
        before_rev = pipe.store.get_latest_checkpoint("tang_v2026_04").weights.revision
        try:
            pipe.run_batch(
                "fault_stale_rev", cands[:4], "tang_v2026_04", micro_batch_size=2,
                expected_revision=before_rev - 1,
            )
        except OptimisticLockError:
            orphan_blocked = True
        after_receipts = len(pipe.store_snapshot().recent_receipts)
        after_rev = pipe.store.get_latest_checkpoint("tang_v2026_04").weights.revision
        no_orphan_receipt = orphan_blocked and before_receipts == after_receipts and before_rev == after_rev

        # Retraction drill in a clean ledger so only the four drill batches exist.
        payloads = _build_bench_payloads(seed=21)
        with GuqinSilkPipeline(db_path=":memory:") as drill:
            drill.run_batch("fr_good", (), "tang_v2026_04", micro_batch_size=4,
                            raw_records=payloads["good"])
            drill.run_batch("fr_faulty", (), "tang_v2026_04", micro_batch_size=4,
                            raw_records=payloads["faulty"])
            drill.run_batch("fr_mixed", (), "tang_v2026_04", micro_batch_size=4,
                            raw_records=payloads["mixed"])
            drill.run_batch("fr_late_good", (), "tang_v2026_04", micro_batch_size=4,
                            raw_records=payloads["late_good"])

            retract = drill.retract_bench("yangzhou_north", "tang_v2026_04", "sensor_drift_correction")
            post_board = {(e.instrument_id, e.string_slot, e.candidate_gauge_id, e.bench_id): e.score
                          for e in drill.leaderboard("tang_v2026_04")}

            # Reference: fresh pipeline that never received any yangzhou_north record,
            # replaying the surviving batches in the exact same commit order.
            mixed_survivors = [r for r in payloads["mixed"] if r["bench_id"] != "yangzhou_north"]
            with GuqinSilkPipeline(db_path=":memory:") as ref:
                ref.run_batch("r1", (), "tang_v2026_04", micro_batch_size=4, raw_records=payloads["good"])
                ref.run_batch("r2", (), "tang_v2026_04", micro_batch_size=4, raw_records=mixed_survivors)
                ref.run_batch("r3", (), "tang_v2026_04", micro_batch_size=4,
                              raw_records=payloads["late_good"])
                ref_weights = ref.store.get_latest_checkpoint("tang_v2026_04").weights
                ref_board = {(e.instrument_id, e.string_slot, e.candidate_gauge_id, e.bench_id): e.score
                             for e in ref.leaderboard("tang_v2026_04")}

            rebuilt = drill.store.get_latest_checkpoint("tang_v2026_04").weights
            as_if_match = (
                rebuilt.weights == ref_weights.weights
                and rebuilt.bias == ref_weights.bias
                and post_board == ref_board
            )
            no_fault_rows = all(key[3] != "yangzhou_north" for key in post_board)
            late_good_kept = any(key[3] == "nanjing_south" for key in post_board)

            # A retracted batch_id cannot create a new success receipt on resubmission.
            replay_blocked = False
            try:
                drill.run_batch("fr_faulty", (), "tang_v2026_04", micro_batch_size=4,
                                raw_records=payloads["faulty"])
            except RuntimeError:
                replay_blocked = True

    passed = all([
        offset_err <= Decimal("1e-24"), conflict_blocked, discarded == 1 and zeroed,
        r1_retry.replayed, idemp_blocked, lock_blocked, no_orphan_receipt,
        retract.retracted_batch_ids == ("fr_faulty",),
        retract.partially_filtered_batch_ids == ("fr_mixed",),
        as_if_match, no_fault_rows, late_good_kept, replay_blocked,
    ])
    return {
        "mode": "fault-replay",
        "all_drills_passed": passed,
        "drills": {
            "large_offset_variance_residual": str(offset_err),
            "craft_version_conflict_blocked": conflict_blocked,
            "craft_switch_discarded_micro_batches": discarded,
            "craft_switch_buffer_zeroed": zeroed,
            "idempotent_replay_detected": r1_retry.replayed,
            "idempotency_digest_conflict_blocked": idemp_blocked,
            "optimistic_lock_conflict_blocked": lock_blocked,
            "version_conflict_leaves_no_orphan_receipt": no_orphan_receipt,
            "retracted_batch_ids": list(retract.retracted_batch_ids),
            "partially_filtered_batch_ids": list(retract.partially_filtered_batch_ids),
            "rebuilt_revision": retract.rebuilt_revision,
            "replayed_event_count": retract.replayed_event_count,
            "rebuilt_weights_match_never_received_rerun": as_if_match,
            "leaderboard_purged_of_faulty_bench": no_fault_rows,
            "later_good_data_retained": late_good_kept,
            "retracted_batch_resubmit_blocked": replay_blocked,
        },
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for guqin_silk_rank."""
    parser = argparse.ArgumentParser(prog="python3 -m guqin_silk_rank", description="Guqin silk-string tension ranker CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run end-to-end silk-string ranking and five-state parity demo")
    bp = sub.add_parser("bench", help="Run O(N) throughput, P95, and tracemalloc benchmark")
    bp.add_argument("--instruments", type=int, default=400, help="Target instrument count")
    bp.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")
    sub.add_parser("fault-replay", help="Replay numerical, version-switch, and ledger fault drills")
    sp = sub.add_parser("serve", help="Start pure-stdlib ThreadingHTTPServer API")
    sp.add_argument("--host", default="127.0.0.1", help="Bind host")
    sp.add_argument("--port", type=int, default=8080, help="Bind port")
    sp.add_argument("--db", default=":memory:", help="SQLite WAL ledger file path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.command == "demo":
        print(json.dumps(run_demo_command(), indent=2, ensure_ascii=False))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench_command(args.instruments, args.batch_size), indent=2, ensure_ascii=False))
        return 0
    if args.command == "fault-replay":
        res = run_fault_replay_command()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["all_drills_passed"] else 1
    if args.command == "serve":
        srv = create_http_server(args.host, args.port, args.db)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
            srv.pipeline.close()
        return 0
    return 1

"""End-to-end orchestration pipeline connecting all seven guqin silk-string subsystems."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from guqin_silk_rank.acoustic_diff.contracts import FiveStateParityReport, RankingDiffReport
from guqin_silk_rank.acoustic_diff.service import AcousticReconciler
from guqin_silk_rank.luthier_store.contracts import (
    CraftRuleRecord,
    LedgerSnapshot,
    OptimisticLockError,
    ReplayBatchInput,
    ReplayBatchOutcome,
    RetractionResult,
)
from guqin_silk_rank.luthier_store.service import LuthierLedgerStore
from guqin_silk_rank.overtone_fold.service import OvertoneFolderService
from guqin_silk_rank.paulownia_in.contracts import LacquerWindowSpec, SoundboardCandidate
from guqin_silk_rank.paulownia_in.service import PaulowniaIngestService, load_gauge_catalog, parse_candidate_record
from guqin_silk_rank.tension_norm.service import TensionFeatureScaler
from guqin_silk_rank.timbre_rank.contracts import RankedSilkCandidate, RankerHyperParams, RankerWeights
from guqin_silk_rank.timbre_rank.service import TimbreRankerService
from guqin_silk_rank.warp_shield.contracts import CavityPhysicalBounds
from guqin_silk_rank.warp_shield.service import SoundboardWarpShield, load_cavity_bounds

DEFAULT_CRAFT_VERSION = "tang_v2026_04"


def default_config_dir() -> Path:
    """Resolve repository config directory relative to the package installation."""
    return Path(__file__).resolve().parents[2] / "config"


def compute_payload_digest(raw_records: Sequence[dict[str, Any]], craft_version: str) -> str:
    """Compute order-insensitive SHA-256 digest for idempotent batch deduplication."""
    canonical = sorted(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for r in raw_records)
    body = json.dumps({"craft_version": craft_version, "records": canonical}, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def build_synthetic_workshop_candidates(
    num_instruments: int,
    craft_version: str = DEFAULT_CRAFT_VERSION,
    seed: int = 1420,
    include_edge_cases: bool = False,
) -> list[SoundboardCandidate]:
    """Generate deterministic guqin soundboard and silk-string candidate telemetry."""
    rng = random.Random(seed)
    benches = ("suzhou_east", "yangzhou_north", "hangzhou_west", "nanjing_south")
    gauges = (
        ("tai_gu_1", 1, 108, 142.0, 36.4),
        ("zhong_he_1", 1, 120, 148.5, 39.2),
        ("qing_shang_2", 2, 96, 155.0, 34.1),
        ("jin_hui_3", 3, 84, 164.0, 32.0),
    )
    base_ms = 1_760_000_000_000
    records: list[SoundboardCandidate] = []
    for idx in range(num_instruments):
        inst_id, bench_id = f"qin_{idx:04d}", benches[idx % len(benches)]
        heritage = include_edge_cases and (idx % 11 == 0)
        thickness = round(11.5 + rng.uniform(-2.0, 3.8), 3)
        camber = round(8.2 + rng.uniform(-2.2, 2.5), 3)
        cavity_cc = round(2650.0 + rng.uniform(-350.0, 480.0), 2)
        humidity = round(50.0 + rng.uniform(-12.0, 14.0), 2)
        for g_idx, (gid, slot, strands, twist, nom_t) in enumerate(gauges):
            tension = round(nom_t + rng.uniform(-2.5, 2.5), 3)
            q_val = round(235.0 + rng.uniform(0.0, 55.0), 2) if heritage else round(82.0 + rng.uniform(-18.0, 34.0), 2)
            sustain = round(11.8 + rng.uniform(0.0, 2.2), 2) if heritage else round(5.4 + rng.uniform(-1.1, 2.1), 2)
            rel = round(0.45 + 0.002 * q_val + 0.03 * sustain - 0.004 * abs(tension - nom_t) - 0.002 * abs(humidity - 52.0), 4)
            records.append(
                SoundboardCandidate(
                    inst_id, bench_id, craft_version, slot, gid, base_ms + (idx * 10 + g_idx) * 1000,
                    thickness, camber, cavity_cc, float(strands), twist, tension, humidity, q_val, sustain,
                    round(rng.uniform(0.4, 3.8), 3),
                    "century_cedar" if heritage else "standard_paulownia",
                    115 if heritage else 14, False, False, rel,
                )
            )
    if include_edge_cases and num_instruments >= 2:
        records.append(
            SoundboardCandidate(
                "", "suzhou_east", craft_version, 0, "", base_ms + 500,
                -999.0, -999.0, None, None, None, -999.0, -999.0, -999.0, -999.0, is_padding=True,
            )
        )
        records.append(
            SoundboardCandidate(
                "qin_crack_01", "yangzhou_north", craft_version, 1, "tai_gu_1", base_ms + 600,
                12.0, 8.0, 2600.0, 108.0, 142.0, 36.0, 52.0, 95.0, 5.5,
                pickup_accel_g=88.5, panel_crack_flag=True, target_relevance=0.1,
            )
        )
    return records


@dataclass(frozen=True)
class PipelineRunReport:
    """Complete structured output from a guqin silk-string ranking batch execution."""

    batch_id: str
    craft_version: str
    replayed: bool
    fold_digest: str
    active_count: int
    masked_count: int
    quarantined_count: int
    heritage_preserved_count: int
    weights_before_revision: int
    weights_after_revision: int
    ranked: tuple[RankedSilkCandidate, ...]
    reconciliation: RankingDiffReport
    weights: RankerWeights


@dataclass(frozen=True)
class _BatchComputation:
    """Pure, side-effect-free result of processing one logical batch."""

    craft_version: str
    primary_bench: str
    record_count: int
    active_count: int
    quarantined_count: int
    heritage_preserved_count: int
    fold_digest: str
    active_weight: Any
    weights_before: RankerWeights
    weights_after: RankerWeights
    advanced: bool
    ranked: tuple[RankedSilkCandidate, ...]
    reconciliation: RankingDiffReport
    window_json: str | None
    raw_records_json: str


class GuqinSilkPipeline:
    """Coordinates ingestion, scaling, shielding, folding, ranking, ledger, and reconciliation."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_dir: str | Path | None = None,
        hyperparams: RankerHyperParams | None = None,
    ) -> None:
        cfg_root = Path(config_dir) if config_dir is not None else default_config_dir()
        gauges_file, bounds_file = cfg_root / "string_gauges.json", cfg_root / "cavity_bounds.json"
        self._gauge_catalog = load_gauge_catalog(gauges_file) if gauges_file.is_file() else {}
        self._bounds = load_cavity_bounds(bounds_file) if bounds_file.is_file() else CavityPhysicalBounds.default()
        self._ingest = PaulowniaIngestService(self._gauge_catalog)
        self._scaler = TensionFeatureScaler()
        self._shield = SoundboardWarpShield(self._bounds)
        self._folder = OvertoneFolderService()
        self._reconciler = AcousticReconciler()
        self._hyperparams = hyperparams or RankerHyperParams()
        self._store = LuthierLedgerStore(db_path)
        self._store.register_craft_rule(DEFAULT_CRAFT_VERSION, "Tang-style paulownia silk baseline", self._bounds.bounds_version, True)

    def close(self) -> None:
        self._store.close()

    def __enter__(self) -> "GuqinSilkPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def store(self) -> LuthierLedgerStore:
        return self._store

    def register_rule(self, craft_version: str, description: str, bounds_version: str | None = None, active: bool = True) -> CraftRuleRecord:
        return self._store.register_craft_rule(craft_version, description, bounds_version or self._bounds.bounds_version, active)

    def store_snapshot(self, limit: int = 25) -> LedgerSnapshot:
        return self._store.snapshot(limit=limit)

    def leaderboard(self, craft_version: str, limit: int | None = None):
        return self._store.get_leaderboard(craft_version, limit)

    # ------------------------------------------------------------- pure compute
    def _process_batch(
        self,
        raw_records: Sequence[dict[str, Any]],
        craft_version: str,
        micro_batch_size: int,
        window: LacquerWindowSpec | None,
        weights_before: RankerWeights,
        window_json: str | None,
    ) -> _BatchComputation:
        """Run stages 1..6 deterministically against explicit starting weights. No I/O."""
        parsed = [parse_candidate_record(item) for item in raw_records]
        ingested = self._ingest.ingest(parsed, window=window, expected_craft_version=craft_version)
        profile = self._scaler.fit(ingested.active_records, craft_version=craft_version)
        shielded = self._shield.adjudicate(self._scaler.transform(ingested.active_records, profile))
        folded = self._folder.fold_micro_batches(shielded.items, max(1, micro_batch_size), craft_version)

        mb_sz = max(1, micro_batch_size)
        ranker = TimbreRankerService(craft_version, hyperparams=self._hyperparams)
        for i in range(0, len(shielded.items), mb_sz):
            ranker.accumulate_micro_batch(shielded.items[i : i + mb_sz], weights_before)
        step = ranker.apply_accumulated_step(weights_before, folded_state=folded)

        ref_ranker = TimbreRankerService(craft_version, hyperparams=self._hyperparams)
        ref_ranker.accumulate_micro_batch(shielded.items, weights_before)
        ref_step = ref_ranker.apply_accumulated_step(weights_before, folded_state=folded)
        ranked_mb = ranker.score_and_rank(shielded.items, step.weights_after)
        diff = self._reconciler.reconcile_rankings(
            ref_ranker.score_and_rank(shielded.items, ref_step.weights_after), ranked_mb
        )

        benches = sorted(ingested.stats.bench_counts)
        primary_bench = benches[0] if len(benches) == 1 else (",".join(benches) if benches else "none")
        advanced = step.weights_after.revision > weights_before.revision
        return _BatchComputation(
            craft_version, primary_bench, ingested.stats.total_received,
            ingested.stats.active_count, shielded.summary.quarantined_count,
            shielded.summary.heritage_preserved_count, folded.digest_sha256,
            folded.total_weight, weights_before, step.weights_after, advanced,
            ranked_mb, diff, window_json,
            json.dumps(list(raw_records), ensure_ascii=False),
        )

    @staticmethod
    def _ranked_to_rows(ranked: Sequence[RankedSilkCandidate]) -> tuple[tuple, ...]:
        return tuple(
            (r.instrument_id, r.string_slot, r.candidate_gauge_id, r.bench_id,
             r.lacquer_epoch_ms, r.score, r.rank)
            for r in ranked
        )

    # ------------------------------------------------------------------- commit
    def run_batch(
        self,
        batch_id: str,
        candidates: Sequence[SoundboardCandidate],
        craft_version: str = DEFAULT_CRAFT_VERSION,
        micro_batch_size: int = 4,
        window: LacquerWindowSpec | None = None,
        payload_digest: str | None = None,
        expected_revision: int | None = None,
        raw_records: Sequence[dict[str, Any]] | None = None,
    ) -> PipelineRunReport:
        """Execute the seven-stage workflow and commit receipt/event/checkpoint atomically."""
        if raw_records is None:
            raw_records = [self._candidate_to_dict(c) for c in candidates]
        digest = payload_digest or hashlib.sha256(
            f"{batch_id}|{craft_version}|{len(raw_records)}".encode()
        ).hexdigest()
        window_json = None if window is None else json.dumps(
            {"start_ms": window.start_ms, "end_ms": window.end_ms}, separators=(",", ":")
        )

        # Replay path: identical batch_id + digest returns the stored result untouched;
        # a retracted batch_id can never produce another success receipt.
        existing = self._store.peek_receipt(batch_id)
        if existing is not None:
            if existing.status == "RETRACTED":
                from guqin_silk_rank.luthier_store.contracts import RetractedBatchReplayError

                raise RetractedBatchReplayError(
                    f"Batch '{batch_id}' was retracted; resubmit corrected data under a new batch_id"
                )
            if existing.payload_digest != digest:
                from guqin_silk_rank.luthier_store.contracts import IdempotencyConflictError

                raise IdempotencyConflictError(
                    f"Batch '{batch_id}' digest conflict: '{existing.payload_digest}' != '{digest}'"
                )
            latest = self._store.get_latest_checkpoint(craft_version)
            final_w = latest.weights if latest is not None else RankerWeights.initial(craft_version)
            return PipelineRunReport(
                batch_id, craft_version, True, existing.fold_digest,
                existing.record_count, 0, 0, 0,
                final_w.revision, final_w.revision, (),
                _empty_reconciliation(), final_w,
            )

        ckpt = self._store.get_latest_checkpoint(craft_version)
        curr_w = ckpt.weights if ckpt is not None else RankerWeights.initial(craft_version)
        exp_rev = curr_w.revision if expected_revision is None else expected_revision

        # A concurrent bench retraction rebuilds checkpoints and may move the head
        # revision while this request waited on the write lock. Re-read the head and
        # re-process against the new baseline so healthy batches still land during a
        # correction; an explicit caller-supplied expected_revision is never retried.
        for attempt in range(4):
            comp = self._process_batch(raw_records, craft_version, micro_batch_size, window, curr_w, window_json)
            try:
                commit = self._store.commit_batch_atomically(
                    batch_id=batch_id,
                    craft_version=craft_version,
                    bench_id=comp.primary_bench,
                    payload_digest=digest,
                    record_count=comp.record_count,
                    active_weight=comp.active_weight,
                    fold_digest=comp.fold_digest,
                    expected_revision=exp_rev,
                    weights_after=comp.weights_after if comp.advanced else None,
                    micro_batch_size=max(1, micro_batch_size),
                    window_json=window_json,
                    raw_records_json=comp.raw_records_json,
                    ranked_rows=self._ranked_to_rows(comp.ranked),
                )
                break
            except OptimisticLockError:
                if expected_revision is not None or attempt == 3:
                    raise
                refreshed = self._store.get_latest_checkpoint(craft_version)
                curr_w = refreshed.weights if refreshed is not None else RankerWeights.initial(craft_version)
                exp_rev = curr_w.revision

        final_rev = commit.receipt.checkpoint_revision
        latest = self._store.get_latest_checkpoint(craft_version)
        final_w = latest.weights if latest is not None else curr_w
        assert final_w.revision == final_rev or not comp.advanced
        return PipelineRunReport(
            batch_id, craft_version, commit.replayed, comp.fold_digest,
            comp.active_count, comp.record_count - comp.active_count,
            comp.quarantined_count, comp.heritage_preserved_count,
            curr_w.revision, final_w.revision, comp.ranked, comp.reconciliation, final_w,
        )

    @staticmethod
    def _candidate_to_dict(c: SoundboardCandidate) -> dict[str, Any]:
        return {
            "instrument_id": c.instrument_id,
            "bench_id": c.bench_id,
            "craft_version": c.craft_version,
            "string_slot": c.string_slot,
            "candidate_gauge_id": c.candidate_gauge_id,
            "lacquer_epoch_ms": c.lacquer_epoch_ms,
            "panel_thickness_mm": c.panel_thickness_mm,
            "arch_camber_mm": c.arch_camber_mm,
            "cavity_volume_cc": c.cavity_volume_cc,
            "silk_strands": c.silk_strands,
            "twist_turns_per_m": c.twist_turns_per_m,
            "silk_tension_n": c.silk_tension_n,
            "humidity_rh_pct": c.humidity_rh_pct,
            "overtone_q_factor": c.overtone_q_factor,
            "sustain_sec": c.sustain_sec,
            "pickup_accel_g": c.pickup_accel_g,
            "wood_grade": c.wood_grade,
            "wood_age_years": c.wood_age_years,
            "panel_crack_flag": c.panel_crack_flag,
            "is_padding": c.is_padding,
            "target_relevance": c.target_relevance,
            "metadata": dict(c.metadata),
        }

    # ------------------------------------------------------------- replay rebuild
    def replay_events(self, inputs: Sequence[ReplayBatchInput]) -> list[ReplayBatchOutcome]:
        """Deterministically re-process surviving stored events in commit order.

        Used as the rebuild callback after bench retraction. Holds only one
        batch's data plus the running weights, so peak memory is bounded by a
        single full-rerun of the same surviving scale.
        """
        outcomes: list[ReplayBatchOutcome] = []
        current: RankerWeights | None = None
        for inp in inputs:
            if current is None or current.craft_version != inp.craft_version:
                current = RankerWeights.initial(inp.craft_version)
            window = None
            if inp.window_json is not None:
                win_raw = json.loads(inp.window_json)
                window = LacquerWindowSpec(int(win_raw["start_ms"]), int(win_raw["end_ms"]))
            comp = self._process_batch(
                inp.raw_records, inp.craft_version, inp.micro_batch_size, window, current, inp.window_json
            )
            next_w = comp.weights_after if comp.advanced else current
            outcomes.append(
                ReplayBatchOutcome(
                    seq=inp.seq,
                    batch_id=inp.batch_id,
                    fold_digest=comp.fold_digest,
                    active_weight=comp.active_weight,
                    checkpoint_revision=next_w.revision,
                    weights=next_w,
                    advanced_revision=comp.advanced,
                    ranked_rows=self._ranked_to_rows(comp.ranked),
                )
            )
            current = next_w
        return outcomes

    def retract_bench(self, bench_id: str, craft_version: str, reason: str) -> RetractionResult:
        """Retract a faulty bench and rebuild weights/leaderboard as if it never arrived."""
        return self._store.retract_bench_shard(
            bench_id, craft_version, reason, replay_callback=self.replay_events
        )

    def run_five_state_audit(
        self, candidates: Sequence[SoundboardCandidate], craft_version: str = DEFAULT_CRAFT_VERSION, micro_batch_size: int = 3
    ) -> FiveStateParityReport:
        """Prepare shielded candidates and run five-state invariance parity check."""
        ing = self._ingest.ingest(candidates, expected_craft_version=craft_version)
        prof = self._scaler.fit(ing.active_records, craft_version)
        shielded = self._shield.adjudicate(self._scaler.transform(ing.active_records, prof))
        return self._reconciler.verify_five_state_parity(
            shielded.items, RankerWeights.initial(craft_version), micro_batch_size, hyperparams=self._hyperparams
        )

    def run_raw_payload(self, payload: dict[str, Any]) -> PipelineRunReport:
        """Parse an HTTP/JSON batch request and execute the ranking pipeline."""
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("Missing required field 'batch_id'")
        craft_version = str(payload.get("craft_version", DEFAULT_CRAFT_VERSION)).strip() or DEFAULT_CRAFT_VERSION
        raw_records = payload.get("candidates")
        if not isinstance(raw_records, list) or not raw_records:
            raise ValueError("Field 'candidates' must be a non-empty JSON list")
        mb_size = int(payload.get("micro_batch_size", 4))
        if mb_size <= 0:
            raise ValueError("Field 'micro_batch_size' must be positive")
        win_raw = payload.get("window")
        window = None
        if win_raw is not None:
            if not isinstance(win_raw, dict):
                raise ValueError("Field 'window' must be a JSON object")
            window = LacquerWindowSpec(int(win_raw["start_ms"]), int(win_raw["end_ms"]))
        exp_rev = None if payload.get("expected_revision") is None else int(payload["expected_revision"])
        return self.run_batch(
            batch_id, (), craft_version, mb_size, window,
            compute_payload_digest(raw_records, craft_version), exp_rev, raw_records=raw_records,
        )


def _empty_reconciliation() -> RankingDiffReport:
    from decimal import Decimal

    return RankingDiffReport(True, 0, 0, 1.0, 1.0, Decimal("0"), (), Decimal("1e-12"))

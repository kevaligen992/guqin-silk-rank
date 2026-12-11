"""Data contracts for SQLite WAL workshop ledger persistence and concurrency safety."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from guqin_silk_rank.timbre_rank.contracts import RankerWeights


class IdempotencyConflictError(RuntimeError):
    """Raised when the same batch_id is retried with a different payload digest."""


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write targets a stale craft revision."""


class RetractedBatchReplayError(RuntimeError):
    """Raised when a batch_id whose event was retracted is submitted again."""


@dataclass(frozen=True)
class CraftRuleRecord:
    """Registered silk-string selection craft rule version."""

    craft_version: str
    description: str
    bounds_version: str
    active: bool
    created_at_ms: int


@dataclass(frozen=True)
class BatchReceiptRecord:
    """Idempotent execution receipt for an ingested and scored workshop batch."""

    batch_id: str
    craft_version: str
    bench_id: str
    payload_digest: str
    status: str
    record_count: int
    active_weight: Decimal
    fold_digest: str
    checkpoint_revision: int
    created_at_ms: int
    retracted_at_ms: int | None
    seq: int = -1
    affected_bench_id: str | None = None


@dataclass(frozen=True)
class BatchCommitResult:
    """Outcome of attempting to commit a batch receipt idempotently."""

    receipt: BatchReceiptRecord
    replayed: bool


@dataclass(frozen=True)
class WeightCheckpointRecord:
    """Persisted ranking weight snapshot stored in the workshop ledger."""

    weights: RankerWeights
    fold_digest: str
    created_at_ms: int


@dataclass(frozen=True)
class StoredBatchEvent:
    """Replayable event-sourcing record for one committed logical batch.

    ``raw_records_json`` preserves the exact original candidate payload so the
    batch can be deterministically re-processed after bench retraction without
    any external input.
    """

    seq: int
    batch_id: str
    craft_version: str
    bench_id: str
    payload_digest: str
    status: str
    micro_batch_size: int
    window_json: str | None
    raw_records_json: str
    record_count: int
    created_at_ms: int
    retracted_at_ms: int | None
    affected_bench_id: str | None


@dataclass(frozen=True)
class LeaderboardEntry:
    """One scored candidate row participating in the workshop leaderboard."""

    instrument_id: str
    string_slot: int
    candidate_gauge_id: str
    bench_id: str
    lacquer_epoch_ms: int
    score: Decimal
    batch_id: str
    rank_in_group: int


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of retracting a faulty workshop bench shard and rebuilding state."""

    bench_id: str
    craft_version: str
    retracted_batch_ids: tuple[str, ...]
    partially_filtered_batch_ids: tuple[str, ...]
    rebuilt_revision: int
    replayed_event_count: int
    reason: str


@dataclass(frozen=True)
class ReplayBatchInput:
    """Materialized replay input reconstructed from a stored batch event."""

    seq: int
    batch_id: str
    craft_version: str
    micro_batch_size: int
    window_json: str | None
    raw_records: tuple[dict, ...]
    payload_digest: str


@dataclass(frozen=True)
class ReplayBatchOutcome:
    """Deterministic re-processing output for one replayed batch event."""

    seq: int
    batch_id: str
    fold_digest: str
    active_weight: Decimal
    checkpoint_revision: int
    weights: RankerWeights
    advanced_revision: bool
    ranked_rows: tuple[tuple, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class LedgerSnapshot:
    """Summary view of the SQLite WAL ledger state for inspection endpoints."""

    journal_mode: str
    rules: tuple[CraftRuleRecord, ...]
    recent_receipts: tuple[BatchReceiptRecord, ...]
    latest_checkpoints: dict[str, WeightCheckpointRecord]

"""SQLite WAL ledger with event-sourced batches, atomic commits, and rebuild-on-retraction.

Design invariants backing the workshop correction workflow:

1. **Atomic commit** — receipt, replayable event, weight checkpoint and
   leaderboard rows are written inside one ``BEGIN IMMEDIATE`` transaction. An
   optimistic-lock or idempotency conflict aborts before any row is inserted, so
   a failed version-conflict commit can never leave a success receipt behind.
2. **Event sourcing** — every accepted batch stores its exact raw payload,
   window and micro-batch size. After a faulty bench is retracted, surviving
   events are replayed in original commit order, deterministically rebuilding
   weights and the leaderboard to the *as-if-never-received* state without ever
   touching later good batches' data.
3. **Durability** — SQLite WAL with ``synchronous=NORMAL``; all confirmed data
   lives on disk and survives process restart.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Callable, Sequence

from guqin_silk_rank.timbre_rank.contracts import RankerWeights

from .contracts import (
    BatchCommitResult,
    BatchReceiptRecord,
    CraftRuleRecord,
    IdempotencyConflictError,
    LeaderboardEntry,
    LedgerSnapshot,
    OptimisticLockError,
    ReplayBatchInput,
    ReplayBatchOutcome,
    RetractedBatchReplayError,
    RetractionResult,
    StoredBatchEvent,
    WeightCheckpointRecord,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS craft_rules (
    craft_version TEXT PRIMARY KEY, description TEXT NOT NULL,
    bounds_version TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_receipts (
    batch_id TEXT PRIMARY KEY, craft_version TEXT NOT NULL, bench_id TEXT NOT NULL,
    payload_digest TEXT NOT NULL, status TEXT NOT NULL, record_count INTEGER NOT NULL,
    active_weight TEXT NOT NULL, fold_digest TEXT NOT NULL, checkpoint_revision INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER,
    seq INTEGER NOT NULL DEFAULT -1, affected_bench_id TEXT
);
CREATE TABLE IF NOT EXISTS batch_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL UNIQUE, craft_version TEXT NOT NULL, bench_id TEXT NOT NULL,
    payload_digest TEXT NOT NULL, status TEXT NOT NULL, micro_batch_size INTEGER NOT NULL,
    window_json TEXT, raw_records_json TEXT NOT NULL, record_count INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL, retracted_at_ms INTEGER, affected_bench_id TEXT,
    filtered_bench_ids TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS weight_checkpoints (
    craft_version TEXT NOT NULL, revision INTEGER NOT NULL, weights_json TEXT NOT NULL,
    bias_str TEXT NOT NULL, updated_from_weight TEXT NOT NULL, gradient_norm TEXT NOT NULL,
    clipped INTEGER NOT NULL, fold_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL,
    PRIMARY KEY (craft_version, revision)
);
CREATE TABLE IF NOT EXISTS leaderboard_rows (
    craft_version TEXT NOT NULL, event_seq INTEGER NOT NULL, instrument_id TEXT NOT NULL,
    string_slot INTEGER NOT NULL, candidate_gauge_id TEXT NOT NULL, bench_id TEXT NOT NULL,
    lacquer_epoch_ms INTEGER NOT NULL, score TEXT NOT NULL, batch_id TEXT NOT NULL,
    rank_in_group INTEGER NOT NULL,
    PRIMARY KEY (craft_version, event_seq, instrument_id, string_slot,
                 candidate_gauge_id, bench_id, lacquer_epoch_ms)
);
CREATE TABLE IF NOT EXISTS shard_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id TEXT NOT NULL, bench_id TEXT NOT NULL, craft_version TEXT NOT NULL,
    action TEXT NOT NULL, reason TEXT NOT NULL, event_ts_ms INTEGER NOT NULL
);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


# A replay callback receives the surviving batch events for one craft version
# in commit order and returns the deterministic per-batch replay outcomes.
ReplayCallback = Callable[[Sequence[ReplayBatchInput]], Sequence[ReplayBatchOutcome]]


class LuthierLedgerStore:
    """Thread-safe SQLite WAL ledger with event-sourced retraction/rebuild support."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        # Serializes writers sharing this connection; SQLite WAL + BEGIN IMMEDIATE
        # additionally serializes writers across processes.
        self._write_lock = threading.RLock()
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        mode_row = cur.execute("PRAGMA journal_mode = WAL;").fetchone()
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("PRAGMA busy_timeout = 30000;")
        cur.executescript(_SCHEMA_SQL)
        self._conn.commit()
        self._journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    @property
    def write_lock(self) -> threading.RLock:
        """Re-entrant lock used by the pipeline to serialize retraction vs. commit."""
        return self._write_lock

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "LuthierLedgerStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ rules
    def register_craft_rule(
        self, craft_version: str, description: str, bounds_version: str, active: bool = True
    ) -> CraftRuleRecord:
        """Create or update a craft rule version record in the ledger."""
        ts = _now_ms()
        with self._write_lock:
            with self._conn:
                self._conn.execute(
                    "INSERT INTO craft_rules VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(craft_version) DO UPDATE SET description=excluded.description, "
                    "bounds_version=excluded.bounds_version, active=excluded.active",
                    (craft_version, description, bounds_version, int(active), ts),
                )
            row = self._conn.execute(
                "SELECT * FROM craft_rules WHERE craft_version = ?", (craft_version,)
            ).fetchone()
        return CraftRuleRecord(
            row["craft_version"], row["description"], row["bounds_version"],
            bool(row["active"]), int(row["created_at_ms"]),
        )

    # ------------------------------------------------------------- checkpoints
    def _row_to_ckpt(self, row: sqlite3.Row) -> WeightCheckpointRecord:
        weights = RankerWeights(
            row["craft_version"],
            int(row["revision"]),
            tuple(Decimal(v) for v in json.loads(row["weights_json"])),
            Decimal(row["bias_str"]),
            Decimal(row["updated_from_weight"]),
            Decimal(row["gradient_norm"]),
            bool(row["clipped"]),
        )
        return WeightCheckpointRecord(weights, row["fold_digest"], int(row["created_at_ms"]))

    def _row_to_receipt(self, row: sqlite3.Row) -> BatchReceiptRecord:
        return BatchReceiptRecord(
            row["batch_id"], row["craft_version"], row["bench_id"], row["payload_digest"],
            row["status"], int(row["record_count"]), Decimal(row["active_weight"]),
            row["fold_digest"], int(row["checkpoint_revision"]), int(row["created_at_ms"]),
            None if row["retracted_at_ms"] is None else int(row["retracted_at_ms"]),
            int(row["seq"]),
            None if row["affected_bench_id"] is None else row["affected_bench_id"],
        )

    def get_latest_checkpoint(self, craft_version: str) -> WeightCheckpointRecord | None:
        """Fetch highest-revision weight checkpoint for the specified craft version."""
        row = self._conn.execute(
            "SELECT * FROM weight_checkpoints WHERE craft_version = ? ORDER BY revision DESC LIMIT 1",
            (craft_version,),
        ).fetchone()
        return None if row is None else self._row_to_ckpt(row)

    def save_checkpoint(self, weights: RankerWeights, expected_revision: int, fold_digest: str) -> WeightCheckpointRecord:
        """Persist a ranking checkpoint with optimistic-lock verification on revision."""
        ts = _now_ms()
        with self._write_lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT COALESCE(MAX(revision), -1) AS max_rev FROM weight_checkpoints WHERE craft_version = ?",
                    (weights.craft_version,),
                ).fetchone()
                cur_rev = int(row["max_rev"])
                effective = 0 if cur_rev == -1 else cur_rev
                if effective != expected_revision:
                    raise OptimisticLockError(
                        f"Optimistic lock conflict for '{weights.craft_version}': "
                        f"expected rev {expected_revision}, got {effective}"
                    )
                if weights.revision <= cur_rev:
                    raise OptimisticLockError(f"New revision {weights.revision} must exceed {cur_rev}")
                self._conn.execute(
                    "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        weights.craft_version, weights.revision,
                        json.dumps([str(v) for v in weights.weights]),
                        str(weights.bias), str(weights.updated_from_weight),
                        str(weights.gradient_norm), int(weights.clipped), fold_digest, ts,
                    ),
                )
        return WeightCheckpointRecord(weights, fold_digest, ts)

    def _max_revision(self, conn: sqlite3.Connection, craft_version: str) -> int:
        row = conn.execute(
            "SELECT COALESCE(MAX(revision), -1) AS max_rev FROM weight_checkpoints WHERE craft_version = ?",
            (craft_version,),
        ).fetchone()
        cur_rev = int(row["max_rev"])
        return 0 if cur_rev == -1 else cur_rev

    # --------------------------------------------------------------- receipts
    def peek_receipt(self, batch_id: str) -> BatchReceiptRecord | None:
        """Return the current receipt for a batch_id without creating or mutating anything."""
        row = self._conn.execute(
            "SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        return None if row is None else self._row_to_receipt(row)

    def commit_batch_atomically(
        self,
        *,
        batch_id: str,
        craft_version: str,
        bench_id: str,
        payload_digest: str,
        record_count: int,
        active_weight: Decimal,
        fold_digest: str,
        expected_revision: int,
        weights_after: RankerWeights | None,
        micro_batch_size: int,
        window_json: str | None,
        raw_records_json: str,
        ranked_rows: Sequence[tuple],
    ) -> BatchCommitResult:
        """Idempotently commit a batch with receipt + event + checkpoint in one transaction.

        Conflict checks run before any write. On idempotency or optimistic-lock
        conflict the transaction is rolled back and zero rows are inserted, so
        receipts and effective weights can never diverge.
        """
        ts = _now_ms()
        with self._write_lock:
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                existing = conn.execute(
                    "SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)
                ).fetchone()
                if existing is not None:
                    if existing["payload_digest"] != payload_digest:
                        raise IdempotencyConflictError(
                            f"Batch '{batch_id}' digest conflict: "
                            f"'{existing['payload_digest']}' != '{payload_digest}'"
                        )
                    if existing["status"] == "RETRACTED":
                        raise RetractedBatchReplayError(
                            f"Batch '{batch_id}' was retracted; resubmit corrected data under a new batch_id"
                        )
                    conn.execute("COMMIT")
                    return BatchCommitResult(self._row_to_receipt(existing), replayed=True)

                cur_rev = self._max_revision(conn, craft_version)
                if cur_rev != expected_revision:
                    raise OptimisticLockError(
                        f"Optimistic lock conflict for '{craft_version}': "
                        f"expected rev {expected_revision}, got {cur_rev}"
                    )

                advanced = weights_after is not None and weights_after.revision > cur_rev
                effective_rev = weights_after.revision if advanced else cur_rev
                cur = conn.execute(
                    "INSERT INTO batch_events (batch_id, craft_version, bench_id, payload_digest, status, "
                    "micro_batch_size, window_json, raw_records_json, record_count, created_at_ms) "
                    "VALUES (?, ?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?)",
                    (
                        batch_id, craft_version, bench_id, payload_digest, micro_batch_size,
                        window_json, raw_records_json, record_count, ts,
                    ),
                )
                event_seq = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO batch_receipts VALUES (?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, NULL, ?, NULL)",
                    (
                        batch_id, craft_version, bench_id, payload_digest, record_count,
                        str(active_weight), fold_digest, effective_rev, ts, event_seq,
                    ),
                )
                conn.execute(
                    "INSERT INTO shard_events (batch_id, bench_id, craft_version, action, reason, event_ts_ms) "
                    "VALUES (?, ?, ?, 'COMMIT', 'batch_accepted', ?)",
                    (batch_id, bench_id, craft_version, ts),
                )
                if advanced:
                    assert weights_after is not None
                    conn.execute(
                        "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            craft_version, weights_after.revision,
                            json.dumps([str(v) for v in weights_after.weights]),
                            str(weights_after.bias), str(weights_after.updated_from_weight),
                            str(weights_after.gradient_norm), int(weights_after.clipped),
                            fold_digest, ts,
                        ),
                    )
                conn.executemany(
                    "INSERT INTO leaderboard_rows (craft_version, event_seq, instrument_id, string_slot, "
                    "candidate_gauge_id, bench_id, lacquer_epoch_ms, score, batch_id, rank_in_group) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (craft_version, event_seq, r[0], int(r[1]), r[2], r[3], int(r[4]),
                         str(r[5]), batch_id, int(r[6]))
                        for r in ranked_rows
                    ],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        row = self._conn.execute(
            "SELECT * FROM batch_receipts WHERE batch_id = ?", (batch_id,)
        ).fetchone()
        return BatchCommitResult(self._row_to_receipt(row), replayed=False)

    # ---------------------------------------------------------- event sourcing
    def _row_to_event(self, row: sqlite3.Row) -> StoredBatchEvent:
        return StoredBatchEvent(
            int(row["seq"]), row["batch_id"], row["craft_version"], row["bench_id"],
            row["payload_digest"], row["status"], int(row["micro_batch_size"]),
            row["window_json"], row["raw_records_json"], int(row["record_count"]),
            int(row["created_at_ms"]),
            None if row["retracted_at_ms"] is None else int(row["retracted_at_ms"]),
            None if row["affected_bench_id"] is None else row["affected_bench_id"],
        )

    def get_active_replay_events(self, craft_version: str) -> list[StoredBatchEvent]:
        """Return all active (non-retracted) batch events in original commit order."""
        rows = self._conn.execute(
            "SELECT * FROM batch_events WHERE craft_version = ? AND status = 'ACTIVE' ORDER BY seq ASC",
            (craft_version,),
        ).fetchall()
        return [self._row_to_event(r) for r in rows]

    @staticmethod
    def event_to_replay_input(event: StoredBatchEvent) -> ReplayBatchInput:
        """Deserialize a stored event into replay-ready raw input."""
        return ReplayBatchInput(
            event.seq, event.batch_id, event.craft_version, event.micro_batch_size,
            event.window_json, tuple(json.loads(event.raw_records_json)), event.payload_digest,
        )

    # -------------------------------------------------------------- retraction
    def retract_bench_shard(
        self,
        bench_id: str,
        craft_version: str,
        reason: str,
        replay_callback: ReplayCallback,
    ) -> RetractionResult:
        """Retract a faulty bench and rebuild weights/leaderboard from surviving events.

        Runs as one long ``BEGIN IMMEDIATE`` transaction: either the correction
        and the deterministic rebuild both become visible together, or nothing
        changes. Mixed batches are partially filtered (only the faulty bench's
        records are removed); single-bench batches are fully retracted.
        """
        ts = _now_ms()
        fully_retracted: list[str] = []
        partially_filtered: list[str] = []
        with self._write_lock:
            conn = self._conn
            try:
                conn.execute("BEGIN IMMEDIATE")
                events = conn.execute(
                    "SELECT * FROM batch_events WHERE craft_version = ? AND status = 'ACTIVE' ORDER BY seq ASC",
                    (craft_version,),
                ).fetchall()
                for row in events:
                    raw_records = json.loads(row["raw_records_json"])
                    matching = [r for r in raw_records if str(r.get("bench_id", "")).strip() == bench_id]
                    if not matching:
                        continue
                    if len(matching) == len(raw_records):
                        conn.execute(
                            "UPDATE batch_events SET status='RETRACTED', retracted_at_ms=?, "
                            "affected_bench_id=? WHERE seq=?",
                            (ts, bench_id, row["seq"]),
                        )
                        conn.execute(
                            "UPDATE batch_receipts SET status='RETRACTED', retracted_at_ms=?, "
                            "affected_bench_id=? WHERE batch_id=?",
                            (ts, bench_id, row["batch_id"]),
                        )
                        conn.execute(
                            "INSERT INTO shard_events (batch_id, bench_id, craft_version, action, reason, event_ts_ms) "
                            "VALUES (?, ?, ?, 'RETRACT', ?, ?)",
                            (row["batch_id"], bench_id, craft_version, reason, ts),
                        )
                        fully_retracted.append(row["batch_id"])
                    else:
                        survivors = [r for r in raw_records if str(r.get("bench_id", "")).strip() != bench_id]
                        prior_filtered = json.loads(row["filtered_bench_ids"])
                        prior_filtered.append(bench_id)
                        conn.execute(
                            "UPDATE batch_events SET raw_records_json=?, record_count=?, filtered_bench_ids=? WHERE seq=?",
                            (json.dumps(survivors, ensure_ascii=False), len(survivors),
                             json.dumps(prior_filtered), row["seq"]),
                        )
                        conn.execute(
                            "UPDATE batch_receipts SET record_count=? WHERE batch_id=?",
                            (len(survivors), row["batch_id"]),
                        )
                        conn.execute(
                            "INSERT INTO shard_events (batch_id, bench_id, craft_version, action, reason, event_ts_ms) "
                            "VALUES (?, ?, ?, 'FILTER_BENCH', ?, ?)",
                            (row["batch_id"], bench_id, craft_version, reason, ts),
                        )
                        partially_filtered.append(row["batch_id"])

                # Tear down derived state for this craft; it is rebuilt below.
                conn.execute("DELETE FROM weight_checkpoints WHERE craft_version=?", (craft_version,))
                conn.execute("DELETE FROM leaderboard_rows WHERE craft_version=?", (craft_version,))

                surviving_rows = conn.execute(
                    "SELECT * FROM batch_events WHERE craft_version = ? AND status = 'ACTIVE' ORDER BY seq ASC",
                    (craft_version,),
                ).fetchall()
                replay_inputs = [self.event_to_replay_input(self._row_to_event(r)) for r in surviving_rows]

                # Pure deterministic re-processing; the callback must not touch this connection.
                outcomes = list(replay_callback(replay_inputs))
                if {o.seq for o in outcomes} != {ev.seq for ev in replay_inputs}:
                    raise RuntimeError("Replay callback must return exactly one outcome per surviving event")

                rebuilt_rev = 0
                for outcome in outcomes:
                    if outcome.advanced_revision:
                        w = outcome.weights
                        conn.execute(
                            "INSERT INTO weight_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                craft_version, w.revision,
                                json.dumps([str(v) for v in w.weights]), str(w.bias),
                                str(w.updated_from_weight), str(w.gradient_norm),
                                int(w.clipped), outcome.fold_digest, ts,
                            ),
                        )
                        rebuilt_rev = w.revision
                    conn.execute(
                        "UPDATE batch_receipts SET checkpoint_revision=?, fold_digest=?, active_weight=? "
                        "WHERE batch_id=?",
                        (outcome.checkpoint_revision, outcome.fold_digest,
                         str(outcome.active_weight), outcome.batch_id),
                    )
                    conn.executemany(
                        "INSERT INTO leaderboard_rows (craft_version, event_seq, instrument_id, string_slot, "
                        "candidate_gauge_id, bench_id, lacquer_epoch_ms, score, batch_id, rank_in_group) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [
                            (craft_version, outcome.seq, r[0], int(r[1]), r[2], r[3], int(r[4]),
                             str(r[5]), outcome.batch_id, int(r[6]))
                            for r in outcome.ranked_rows
                        ],
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return RetractionResult(
            bench_id, craft_version, tuple(fully_retracted), tuple(partially_filtered),
            rebuilt_rev, len(replay_inputs), reason,
        )

    # -------------------------------------------------------------- leaderboard
    def get_leaderboard(self, craft_version: str, limit: int | None = None) -> tuple[LeaderboardEntry, ...]:
        """Return scored leaderboard rows in commit order (group rank inside each batch)."""
        sql = (
            "SELECT * FROM leaderboard_rows WHERE craft_version = ? "
            "ORDER BY event_seq ASC, instrument_id ASC, string_slot ASC, rank_in_group ASC"
        )
        params: tuple = (craft_version,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (craft_version, int(limit))
        rows = self._conn.execute(sql, params).fetchall()
        return tuple(
            LeaderboardEntry(
                r["instrument_id"], int(r["string_slot"]), r["candidate_gauge_id"], r["bench_id"],
                int(r["lacquer_epoch_ms"]), Decimal(r["score"]), r["batch_id"], int(r["rank_in_group"]),
            )
            for r in rows
        )

    # ----------------------------------------------------------------- snapshot
    def snapshot(self, limit: int = 25) -> LedgerSnapshot:
        """Return structured ledger view of rules, recent receipts, and latest checkpoints."""
        rules = tuple(
            CraftRuleRecord(r["craft_version"], r["description"], r["bounds_version"],
                            bool(r["active"]), int(r["created_at_ms"]))
            for r in self._conn.execute("SELECT * FROM craft_rules ORDER BY craft_version ASC").fetchall()
        )
        receipts = tuple(
            self._row_to_receipt(r)
            for r in self._conn.execute(
                "SELECT * FROM batch_receipts ORDER BY created_at_ms DESC, batch_id ASC LIMIT ?", (limit,)
            ).fetchall()
        )
        ckpts: dict[str, WeightCheckpointRecord] = {}
        for row in self._conn.execute(
            "SELECT DISTINCT craft_version FROM weight_checkpoints ORDER BY craft_version ASC"
        ).fetchall():
            ckpt = self.get_latest_checkpoint(row["craft_version"])
            if ckpt is not None:
                ckpts[row["craft_version"]] = ckpt
        return LedgerSnapshot(self._journal_mode, rules, receipts, ckpts)

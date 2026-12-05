"""Recoverable journal-first transactions for mem0 memory mutations.

This module is the durable integration of the journal-first / outbox contract
proposed in mem0ai/mem0 issue #7982 (cross-store atomicity between the vector
index and the SQLite history DB), extended for the session-write contract:

* **One recoverable transaction** covers the planned mutation set — extraction
  and conflict merging happen before the journal row is written; the plan
  (stable memory ids, payloads and embeddings) is persisted, so recovery
  never re-runs the LLM.
* **Search sees only committed versions**: vector rows are written only during
  commit, and ``Memory.search``/``get_all`` additionally filter memory ids
  whose journal transaction has not reached APPLIED (the crash window).
* **Idempotent retries by memory id**: every planned item keeps its memory id;
  the commit is reconcile-first (``vector_store.get``) and per-item flags +
  deterministic history ids make replay double-apply safe. A client
  ``idempotency_key`` makes repeated submissions return the prior outcome.
* **Distinguishable outcomes**: :class:`MemoryTransactionResult` reports
  ``committed`` / ``duplicate`` / ``cancelled`` / ``pending`` / ``failed`` with
  an ``ok``/``success`` predicate callers can branch on directly.
* **Backward compatible**: when the journal backing is a test double (or the
  caller opted out), the coordinator performs the classic direct write
  sequence; pre-upgrade history rows and vector records without journal rows
  are untouched and remain visible.

The state machine and recovery hardening mirror
:mod:`mem0.memory.journal_first` (ported from the reference implementation
published with issue #7982).
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

from mem0.exceptions import MemoryTransactionError
from mem0.memory.journal_first import ScopeLocks
from mem0.memory.storage import SQLiteManager

logger = logging.getLogger(__name__)

# Journal states (kept as plain strings to match the journal_first contract).
JOURNAL_PENDING = "PENDING"
JOURNAL_COMMITTING = "COMMITTING"
JOURNAL_APPLIED = "APPLIED"
JOURNAL_CANCELLED = "CANCELLED"
JOURNAL_FAILED = "FAILED"

_TERMINAL_STATES = {JOURNAL_APPLIED, JOURNAL_CANCELLED, JOURNAL_FAILED}


class TransactionOutcome(str, Enum):
    """Caller-facing, distinguishable results of a transaction submission."""

    COMMITTED = "committed"  # This call (or its recovery) reached APPLIED.
    DUPLICATE = "duplicate"  # Same idempotency key was already committed.
    CANCELLED = "cancelled"  # Explicitly cancelled before any vector apply.
    PENDING = "pending"  # Journaled; commit incomplete, recoverable via retry/sweep.
    FAILED = "failed"  # Parked after exhausting recovery attempts; explicit retry works.


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _deterministic_history_id(txn_id: str, memory_id: str, op: str) -> str:
    """Stable primary key for a history row so replays never duplicate it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"mem0-txn:{txn_id}:{memory_id}:{op}"))


class PlannedItem(BaseModel):
    """One planned mutation inside a transaction."""

    memory_id: str
    op: str = "ADD"  # ADD | UPDATE | DELETE
    event: str = "ADD"
    new_memory: Optional[str] = None
    old_memory: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    # Extra kwargs forwarded to the history record (timestamps/actor/role/delete flag).
    history_kwargs: Dict[str, Any] = Field(default_factory=dict)


class TransactionPlan(BaseModel):
    """The durable result of extraction + conflict merging for one write call."""

    txn_kind: str = "add"  # "add" (batch extraction) | "mutation" (single site)
    scope_key: str = "default"
    scope: Dict[str, Any] = Field(default_factory=dict)
    idempotency_key: Optional[str] = None
    items: List[PlannedItem] = Field(default_factory=list)
    request: Dict[str, Any] = Field(default_factory=dict)


class MemoryTransactionResult(BaseModel):
    """Direct, step-free verdict for a transaction operation.

    ``ok``/``success`` is True exactly when the transaction reached the
    APPLIED journal state (including a duplicate replay of an applied one).
    """

    transaction_id: str
    outcome: TransactionOutcome
    journal_status: str = JOURNAL_PENDING
    idempotency_key: Optional[str] = None
    results: List[Dict[str, Any]] = Field(default_factory=list)
    memory_ids: List[str] = Field(default_factory=list)
    pending_memory_ids: List[str] = Field(default_factory=list)
    recoverable: bool = False
    duplicate: bool = False
    cancelled: bool = False
    replayed: bool = False
    attempts: int = 0
    item_count: int = 0
    applied_count: int = 0
    error: Optional[str] = None
    reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    scope: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None
    committed_at: Optional[str] = None

    @property
    def status(self) -> str:
        """String status suitable for logging / non-Pydantic callers."""
        if self.outcome == TransactionOutcome.COMMITTED:
            return "committed"
        if self.outcome == TransactionOutcome.DUPLICATE:
            return "duplicate"
        if self.outcome == TransactionOutcome.CANCELLED:
            return "cancelled"
        if self.outcome == TransactionOutcome.FAILED:
            return "failed"
        return "pending"

    @property
    def ok(self) -> bool:
        return self.journal_status == JOURNAL_APPLIED and self.outcome in (
            TransactionOutcome.COMMITTED,
            TransactionOutcome.DUPLICATE,
        )

    @property
    def success(self) -> bool:
        return self.ok

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")

    # Mapping-style access so callers written against a plain dict result work too.
    def __getitem__(self, key: str) -> Any:
        data = self.to_dict()
        if key in data:
            return data[key]
        if key in ("ok", "success"):
            return self.ok
        if key == "status":
            return self.status
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        return key in self.to_dict() or key in ("ok", "success", "status")


class MemoryTransactionHandle:
    """A prepared transaction awaiting explicit ``commit()`` or ``cancel()``.

    Returned by :meth:`Memory.begin_transaction`. The plan is already durable
    in the journal (PENDING); nothing has been written to the vector store.
    Supports the context-manager protocol: leaving the block with an active
    exception cancels the transaction unless it was committed.
    """

    def __init__(
        self,
        coordinator: "TransactionCoordinator",
        result: MemoryTransactionResult,
        plan: TransactionPlan,
        on_commit: Optional[Callable[[MemoryTransactionResult, TransactionPlan], None]] = None,
        on_cancel: Optional[Callable[[MemoryTransactionResult, TransactionPlan], None]] = None,
    ) -> None:
        self._coordinator = coordinator
        self.result = result
        self.plan = plan
        self._on_commit = on_commit
        self._on_cancel = on_cancel
        self._terminal = False

    @property
    def transaction_id(self) -> str:
        return self.result.transaction_id

    @property
    def status(self) -> str:
        return self.result.journal_status

    @property
    def ok(self) -> bool:
        return self.result.ok

    def commit(self) -> MemoryTransactionResult:
        if self._terminal:
            return self.result
        self.result = self._coordinator.commit_txn(self.transaction_id)
        if self.result.ok and self._on_commit is not None:
            try:
                self._on_commit(self.result, self.plan)
            except Exception as e:  # auxiliary post-commit steps must not undo the verdict
                logger.warning(f"Post-commit side effect failed for {self.transaction_id}: {e}")
                self.result.warnings.append(f"post_commit: {e}")
        self._terminal = True
        return self.result

    def cancel(self, reason: Optional[str] = None) -> MemoryTransactionResult:
        if self._terminal:
            return self.result
        self.result = self._coordinator.cancel_txn(self.transaction_id, reason=reason)
        if self._on_cancel is not None:
            try:
                self._on_cancel(self.result, self.plan)
            except Exception as e:
                logger.debug(f"Cancel callback failed for {self.transaction_id}: {e}")
        self._terminal = True
        return self.result

    def __enter__(self) -> "MemoryTransactionHandle":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None and not self._terminal:
            self.cancel(reason=f"transaction block exited with {exc_type.__name__}")
        return False


class TransactionCoordinator:
    """Journal-first commit/recovery engine shared by sync and async Memory.

    The coordinator is synchronous: SQLite and vector-store calls are blocking
    and the async ``Memory`` runs them via ``asyncio.to_thread``. Per-scope
    :class:`~mem0.memory.journal_first.ScopeLocks` are thread locks, so they
    also serialize worker threads used by the async path.
    """

    def __init__(
        self,
        db: Any,
        vector_store: Any,
        *,
        clock: Callable[[], float] = None,
        max_retries: int = 3,
    ) -> None:
        self.db = db
        self.vector_store = vector_store
        self.clock = clock or _time_time
        self.max_retries = max_retries
        self.locks = ScopeLocks()

    def bind(self, db: Any, vector_store: Any = None) -> None:
        """Rebind backing stores after ``Memory.reset()`` replaces them."""
        self.db = db
        if vector_store is not None:
            self.vector_store = vector_store

    @property
    def durable(self) -> bool:
        """True when the SQLite journal is the real manager (not a test double)."""
        return isinstance(self.db, SQLiteManager) and getattr(self.db, "connection", None) is not None

    # ------------------------------------------------------------------ plans

    def prepare_plan(self, plan: TransactionPlan) -> MemoryTransactionResult:
        """Persist a PENDING journal row without applying any vector mutation."""
        if not self.durable:
            # Without a real journal there is nothing durable to hold; run the
            # classic sequence immediately so callers (and mocked test setups)
            # keep the historical behavior.
            return self._submit_plan_legacy(plan)

        with self.locks.lock_for(plan.scope_key or "default"):
            return self._prepare_locked(plan)

    def submit_plan(self, plan: TransactionPlan) -> MemoryTransactionResult:
        """Journal the plan and immediately run the commit protocol."""
        if not self.durable:
            return self._submit_plan_legacy(plan)

        with self.locks.lock_for(plan.scope_key or "default"):
            prepared = self._prepare_locked(plan)
            # _prepare_locked returns a PENDING result only for a freshly inserted
            # row; anything else is an idempotent replay already resolved.
            if prepared.journal_status == JOURNAL_PENDING and prepared.outcome == TransactionOutcome.PENDING:
                return self._commit_locked(prepared.transaction_id)
            return prepared

    def _prepare_locked(self, plan: TransactionPlan) -> MemoryTransactionResult:
        """Insert the journal row for a plan; caller holds the scope lock."""
        if plan.idempotency_key:
            existing = self.db.get_transaction_by_idempotency_key(plan.idempotency_key)
            if existing is not None:
                return self._replay_existing(existing)

        txn_id = str(uuid.uuid4())
        txn_row = {
            "txn_id": txn_id,
            "idempotency_key": plan.idempotency_key,
            "scope_key": plan.scope_key or "default",
            "scope": plan.scope or {},
            "kind": plan.txn_kind,
            "status": JOURNAL_PENDING,
            "request": plan.request or {},
            "result": None,
            "error": None,
            "attempts": 0,
            "seq_ts": self.clock(),
            "created_at": _iso_now(),
            "updated_at": _iso_now(),
            "committed_at": None,
        }
        items_rows = [self._item_row(idx, item) for idx, item in enumerate(plan.items)]
        try:
            self.db.create_transaction(txn_row, items_rows)
        except sqlite3.IntegrityError:
            # Concurrent submission with the same key (possibly another scope):
            # the unique key won; answer from the existing journal row.
            existing = (
                self.db.get_transaction_by_idempotency_key(plan.idempotency_key) if plan.idempotency_key else None
            )
            if existing is None:
                raise
            return self._replay_existing(existing)
        return self._result_from_row(self.db.get_transaction(txn_id))

    def submit_mutation(
        self,
        *,
        op: str,
        memory_id: str,
        new_memory: Optional[str] = None,
        old_memory: Optional[str] = None,
        event: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None,
        history_kwargs: Optional[Dict[str, Any]] = None,
        scope_key: str = "default",
        scope: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        request: Optional[Dict[str, Any]] = None,
    ) -> MemoryTransactionResult:
        """Convenience wrapper for the single-mutation write sites."""
        item = PlannedItem(
            memory_id=memory_id,
            op=op,
            event=event or op,
            new_memory=new_memory,
            old_memory=old_memory,
            payload=payload or {},
            embedding=embedding,
            history_kwargs=history_kwargs or {},
        )
        plan = TransactionPlan(
            txn_kind="mutation",
            scope_key=scope_key,
            scope=scope or (payload or {}),
            idempotency_key=idempotency_key,
            items=[item],
            request=request or {"op": op, "memory_id": memory_id},
        )
        return self.submit_plan(plan)

    # ------------------------------------------------------------- commit/recover

    def commit_txn(self, txn_id: str) -> MemoryTransactionResult:
        """Apply a prepared transaction once; idempotent on replay."""
        row = self.db.get_transaction(txn_id) if self.durable else None
        if row is None:
            raise MemoryTransactionError(
                f"Unknown transaction id: {txn_id}",
                details={"transaction_id": txn_id},
            )
        with self.locks.lock_for(row.get("scope_key") or "default"):
            return self._commit_locked(txn_id)

    def recover_txn(self, txn_id: str, max_retries: Optional[int] = None) -> MemoryTransactionResult:
        """Replay one PENDING/COMMITTING transaction idempotently.

        Rows that keep failing are parked as FAILED after ``max_retries``
        sweep attempts. CANCELLED/APPLIED rows are returned as-is.
        """
        if not self.durable:
            raise MemoryTransactionError("Transaction journal is not backed by a real SQLite manager")
        row = self.db.get_transaction(txn_id)
        if row is None:
            raise MemoryTransactionError(f"Unknown transaction id: {txn_id}", details={"transaction_id": txn_id})
        max_retries = self.max_retries if max_retries is None else max_retries
        with self.locks.lock_for(row.get("scope_key") or "default"):
            row = self.db.get_transaction(txn_id)
            if row["status"] in (JOURNAL_CANCELLED, JOURNAL_APPLIED):
                return self._result_from_row(row)
            result = self._commit_locked(txn_id, recovery=True)
            if not result.ok and result.outcome == TransactionOutcome.PENDING:
                attempts = int(row.get("attempts") or 0) + 1
                self.db.update_transaction(txn_id, attempts=attempts)
                if attempts >= max_retries:
                    self.db.update_transaction(
                        txn_id,
                        status=JOURNAL_FAILED,
                        error=result.error or f"recovery exhausted after {attempts} attempts",
                    )
                    result = self.get_result(txn_id)
            return result

    def recover_pending(
        self,
        *,
        pending_timeout: float = 0.0,
        max_retries: Optional[int] = None,
    ) -> Dict[str, str]:
        """Sweep mature PENDING/COMMITTING rows (startup recovery / explicit sweep).

        Returns ``{txn_id: outcome_value}`` for every row the sweep processed.
        Per-row isolation means a poison transaction never aborts the sweep.
        """
        if not self.durable:
            return {}
        max_retries = self.max_retries if max_retries is None else max_retries
        now = self.clock()
        outcomes: Dict[str, str] = {}
        for row in self.db.list_recoverable_transactions():
            txn_id = row["txn_id"]
            try:
                ts = row.get("seq_ts")
                if ts is not None:
                    age = now - float(ts)
                    # Future timestamp (clock rollback): the row was old when
                    # written; treat it as mature instead of freezing forever.
                    if age >= 0 and age < pending_timeout:
                        continue  # too young; an in-flight write may still land
                result = self.recover_txn(txn_id, max_retries=max_retries)
                outcomes[txn_id] = result.outcome.value
            except Exception as e:  # poison row isolation
                logger.error(f"Recovery sweep failed for transaction {txn_id}: {e}")
                outcomes[txn_id] = TransactionOutcome.FAILED.value
        return outcomes

    def cancel_txn(self, txn_id: str, reason: Optional[str] = None) -> MemoryTransactionResult:
        """Cancel a PENDING transaction that has not applied any vector mutation.

        Committed transactions cannot be cancelled here (use delete/update to
        reverse them); partial commits are returned as PENDING with
        ``recoverable=True`` so recovery can finish the commit.
        """
        if not self.durable:
            raise MemoryTransactionError("Transaction journal is not backed by a real SQLite manager")
        row = self.db.get_transaction(txn_id)
        if row is None:
            raise MemoryTransactionError(f"Unknown transaction id: {txn_id}", details={"transaction_id": txn_id})
        with self.locks.lock_for(row.get("scope_key") or "default"):
            row = self.db.get_transaction(txn_id)
            status = row["status"]
            if status == JOURNAL_APPLIED:
                return self._result_from_row(row, duplicate=True)
            if status == JOURNAL_CANCELLED:
                return self._result_from_row(row)
            if any(item.get("vector_done") for item in row.get("items", [])):
                # Commit has already reached the vector store; aborting would
                # leave orphans. Let recovery reconcile/finish instead.
                return self._result_from_row(row)
            changed = self.db.cancel_transaction(txn_id, reason=reason or "cancelled by caller")
            if not changed:
                row = self.db.get_transaction(txn_id)
                return self._result_from_row(row)
            return self.get_result(txn_id)

    def get_result(self, txn_id: str) -> MemoryTransactionResult:
        if not self.durable:
            raise MemoryTransactionError("Transaction journal is not backed by a real SQLite manager")
        row = self.db.get_transaction(txn_id)
        if row is None:
            raise MemoryTransactionError(f"Unknown transaction id: {txn_id}", details={"transaction_id": txn_id})
        return self._result_from_row(row)

    def list_transactions(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        if not self.durable:
            return []
        return self.db.list_transactions(status=status, limit=limit)

    # ------------------------------------------------------------- internals

    def _commit_locked(self, txn_id: str, *, recovery: bool = False) -> MemoryTransactionResult:
        """Run the apply + SQLite-finalize protocol. Caller holds the scope lock."""
        row = self.db.get_transaction(txn_id)
        if row is None:
            raise MemoryTransactionError(f"Unknown transaction id: {txn_id}", details={"transaction_id": txn_id})
        status = row["status"]
        if status == JOURNAL_CANCELLED:
            return self._result_from_row(row)
        if status == JOURNAL_APPLIED:
            return self._result_from_row(row, duplicate=True)
        if status == JOURNAL_FAILED and not recovery:
            return self._result_from_row(row)

        if status == JOURNAL_PENDING:
            self.db.update_transaction(txn_id, status=JOURNAL_COMMITTING)

        row = self.db.get_transaction(txn_id)
        errors: List[str] = []
        pending_items = [item for item in row["items"] if not item["vector_done"]]
        self._apply_pending_vector_items(txn_id, pending_items, errors, recovery=recovery)

        row = self.db.get_transaction(txn_id)
        history_rows: List[Dict[str, Any]] = []
        results: List[Dict[str, Any]] = []
        for item in row["items"]:
            if not item["vector_done"]:
                continue
            results.append(self._result_entry(item))
            if not item["history_done"]:
                history_rows.append(self._history_row(txn_id, item))

        all_committed = all(item["vector_done"] for item in row["items"])
        pending_ids = [item["memory_id"] for item in row["items"] if not item["vector_done"]]
        result_payload = {
            "outcome": TransactionOutcome.COMMITTED.value if all_committed else TransactionOutcome.PENDING.value,
            "results": results,
            "pending_memory_ids": pending_ids,
            "error": "; ".join(errors) if errors else None,
        }
        self.db.finalize_transaction(
            txn_id,
            history_rows=history_rows,
            result=result_payload,
            all_committed=all_committed,
            committed_at=_iso_now() if all_committed else None,
        )
        row = self.db.get_transaction(txn_id)
        return self._result_from_row(row)

    def _apply_pending_vector_items(
        self,
        txn_id: str,
        items: List[Dict[str, Any]],
        errors: List[str],
        *,
        recovery: bool,
    ) -> None:
        """Apply all not-yet-vector-done items, persisting per-item flags.

        Initial commit uses one batched ``insert`` for ADD items (matching the
        legacy pipeline's throughput) with a per-item fallback; UPDATE/DELETE
        are per-id store operations. Recovery replays reconcile-first so a
        mutation that already landed is never applied twice.
        """
        add_items = [it for it in items if it["op"] == "ADD"]
        other_items = [it for it in items if it["op"] != "ADD"]

        if add_items:
            if recovery:
                for item in add_items:
                    self._apply_one_with_tracking(txn_id, item, errors, reconcile=True)
            else:
                try:
                    self.vector_store.insert(
                        vectors=[item.get("embedding") for item in add_items],
                        ids=[item["memory_id"] for item in add_items],
                        payloads=[item.get("payload") or {} for item in add_items],
                    )
                    for item in add_items:
                        self.db.mark_txn_item_vector_done(txn_id, item["memory_id"], item["op"])
                except Exception as batch_error:
                    logger.warning(
                        f"Transaction {txn_id}: batch vector insert failed ({batch_error}); "
                        "falling back to per-item inserts"
                    )
                    for item in add_items:
                        self._apply_one_with_tracking(txn_id, item, errors, reconcile=False)

        for item in other_items:
            self._apply_one_with_tracking(txn_id, item, errors, reconcile=recovery)

    def _apply_one_with_tracking(
        self,
        txn_id: str,
        item: Dict[str, Any],
        errors: List[str],
        *,
        reconcile: bool,
    ) -> None:
        try:
            if reconcile and self._reconcile_applied(item):
                self.db.mark_txn_item_vector_done(txn_id, item["memory_id"], item["op"])
                return
            self._apply_item_vector(item, reconcile=False)
            self.db.mark_txn_item_vector_done(txn_id, item["memory_id"], item["op"])
        except Exception as e:
            logger.warning(f"Transaction {txn_id}: vector apply failed for {item['memory_id']} ({item['op']}): {e}")
            self.db.record_txn_item_failure(txn_id, item["memory_id"], f"{type(e).__name__}: {e}", item["op"])
            errors.append(f"{item['memory_id']}: {e}")

    def _apply_item_vector(self, item: Dict[str, Any], *, reconcile: bool = True) -> None:
        """Apply one item to the vector store; optionally reconcile-first for replay safety."""
        if reconcile and self._reconcile_applied(item):
            return
        store = self.vector_store
        op = item["op"]
        memory_id = item["memory_id"]
        if op == "DELETE":
            store.delete(vector_id=memory_id)
        elif op == "UPDATE":
            updated = store.update(
                vector_id=memory_id,
                vector=item.get("embedding"),
                payload=item.get("payload") or {},
            )
            if updated is False:
                raise ValueError(f"Memory with id {memory_id} not found. Please provide a valid 'memory_id'")
        else:  # ADD (and any unknown op treated as insert)
            store.insert(
                vectors=[item["embedding"]] if item.get("embedding") is not None else [],
                ids=[memory_id],
                payloads=[item.get("payload") or {}],
            )

    def _reconcile_applied(self, item: Dict[str, Any]) -> bool:
        """Return True when the vector side effect is already durable (crash recovery)."""
        try:
            existing = self.vector_store.get(vector_id=item["memory_id"])
        except Exception:
            return False
        if item["op"] == "DELETE":
            return existing is None
        if existing is None:
            return False
        payload = getattr(existing, "payload", None)
        if not isinstance(payload, dict):
            return True  # record exists but payload unreadable; do not blindly re-insert
        if item.get("new_memory") is not None and payload.get("data") is not None:
            if payload.get("data") == item["new_memory"]:
                return True
            expected_hash = (item.get("payload") or {}).get("hash")
            if expected_hash and payload.get("hash") == expected_hash:
                return True
            return False
        return True

    # ------------------------------------------------------------- legacy mode

    def _submit_plan_legacy(self, plan: TransactionPlan) -> MemoryTransactionResult:
        """Classic direct sequence for non-journaling backings (mocked SQLite in tests).

        Preserves the exact call shapes the historical write sites used:
        ADD goes through ``vector_store.insert`` (one batched call for a plan),
        UPDATE through ``vector_store.update`` (False -> ValueError), DELETE
        through ``vector_store.delete``; history is recorded with the same
        ``db.add_history`` kwargs as before.
        """
        txn_id = f"legacy-{uuid.uuid4().hex}"
        if not plan.items:
            return MemoryTransactionResult(
                transaction_id=txn_id,
                outcome=TransactionOutcome.COMMITTED,
                journal_status=JOURNAL_APPLIED,
                idempotency_key=plan.idempotency_key,
                results=[],
                item_count=0,
                applied_count=0,
                scope=plan.scope,
            )

        add_items = [item for item in plan.items if item.op == "ADD"]
        if add_items:
            self.vector_store.insert(
                vectors=[item.embedding for item in add_items],
                ids=[item.memory_id for item in add_items],
                payloads=[item.payload for item in add_items],
            )

        for item in plan.items:
            if item.op == "UPDATE":
                updated = self.vector_store.update(
                    vector_id=item.memory_id,
                    vector=item.embedding,
                    payload=item.payload,
                )
                if updated is False:
                    raise ValueError(f"Memory with id {item.memory_id} not found. Please provide a valid 'memory_id'")
            elif item.op == "DELETE":
                self.vector_store.delete(vector_id=item.memory_id)

        for item in plan.items:
            kwargs = dict(item.history_kwargs or {})
            self.db.add_history(
                item.memory_id,
                item.old_memory,
                item.new_memory,
                item.event,
                **kwargs,
            )

        results = [self._result_entry_from_dict(item) for item in plan.items]
        return MemoryTransactionResult(
            transaction_id=txn_id,
            outcome=TransactionOutcome.COMMITTED,
            journal_status=JOURNAL_APPLIED,
            idempotency_key=plan.idempotency_key,
            results=results,
            memory_ids=[item.memory_id for item in plan.items],
            item_count=len(plan.items),
            applied_count=len(plan.items),
            scope=plan.scope,
            committed_at=_iso_now(),
        )

    # ------------------------------------------------------------- row mapping

    def _item_row(self, seq: int, item: PlannedItem) -> Dict[str, Any]:
        return {
            "seq": seq,
            "memory_id": item.memory_id,
            "op": item.op,
            "event": item.event,
            "old_memory": item.old_memory,
            "new_memory": item.new_memory,
            "payload": item.payload,
            "embedding": item.embedding,
            "history_kwargs": item.history_kwargs,
        }

    @staticmethod
    def _history_record_dict(item: Dict[str, Any]) -> Dict[str, Any]:
        kwargs = item.get("history_kwargs") or {}
        return {
            "memory_id": item["memory_id"],
            "old_memory": item.get("old_memory"),
            "new_memory": item.get("new_memory"),
            "event": item.get("event") or item["op"],
            "op": item["op"],
            "created_at": kwargs.get("created_at") or (item.get("payload") or {}).get("created_at"),
            "updated_at": kwargs.get("updated_at") or (item.get("payload") or {}).get("updated_at"),
            "is_deleted": kwargs.get("is_deleted", 1 if item["op"] == "DELETE" else 0),
            "actor_id": kwargs.get("actor_id") or (item.get("payload") or {}).get("actor_id"),
            "role": kwargs.get("role") or (item.get("payload") or {}).get("role"),
        }

    def _history_row(self, txn_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
        record = self._history_record_dict(item)
        record["id"] = _deterministic_history_id(txn_id, item["memory_id"], item["op"])
        return record

    @staticmethod
    def _result_entry(item: Dict[str, Any]) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "id": item["memory_id"],
            "memory": item.get("new_memory"),
            "event": item.get("event") or item["op"],
        }
        kwargs = item.get("history_kwargs") or {}
        actor_id = kwargs.get("actor_id") or (item.get("payload") or {}).get("actor_id")
        role = kwargs.get("role") or (item.get("payload") or {}).get("role")
        if actor_id is not None:
            entry["actor_id"] = actor_id
        if role is not None:
            entry["role"] = role
        return entry

    @staticmethod
    def _result_entry_from_dict(item: PlannedItem) -> Dict[str, Any]:
        entry: Dict[str, Any] = {"id": item.memory_id, "memory": item.new_memory, "event": item.event}
        if item.history_kwargs.get("actor_id") is not None:
            entry["actor_id"] = item.history_kwargs["actor_id"]
        if item.history_kwargs.get("role") is not None:
            entry["role"] = item.history_kwargs["role"]
        return entry

    def _result_from_row(self, row: Dict[str, Any], *, duplicate: bool = False) -> MemoryTransactionResult:
        status = row.get("status", JOURNAL_PENDING)
        stored = row.get("result") or {}
        stored_results = stored.get("results", []) if isinstance(stored, dict) else []
        items = row.get("items") or []
        memory_ids = [it["memory_id"] for it in items]
        pending_ids = [it["memory_id"] for it in items if not it.get("vector_done")]
        applied_count = sum(1 for it in items if it.get("vector_done"))

        if status == JOURNAL_APPLIED:
            outcome = TransactionOutcome.DUPLICATE if duplicate else TransactionOutcome.COMMITTED
        elif status == JOURNAL_CANCELLED:
            outcome = TransactionOutcome.CANCELLED
        elif status == JOURNAL_FAILED:
            outcome = TransactionOutcome.FAILED
        else:
            outcome = TransactionOutcome.PENDING

        error = row.get("error")
        if not error and isinstance(stored, dict) and stored.get("error"):
            error = stored.get("error")
        reason = None
        if isinstance(stored, dict):
            reason = stored.get("reason")

        return MemoryTransactionResult(
            transaction_id=row["txn_id"],
            outcome=outcome,
            journal_status=status,
            idempotency_key=row.get("idempotency_key"),
            results=stored_results,
            memory_ids=memory_ids,
            pending_memory_ids=pending_ids,
            recoverable=status in (JOURNAL_PENDING, JOURNAL_COMMITTING, JOURNAL_FAILED),
            duplicate=duplicate or (outcome == TransactionOutcome.DUPLICATE),
            cancelled=status == JOURNAL_CANCELLED,
            replayed=duplicate,
            attempts=int(row.get("attempts") or 0),
            item_count=len(items),
            applied_count=applied_count,
            error=error,
            reason=reason,
            scope=row.get("scope") or {},
            created_at=row.get("created_at"),
            committed_at=row.get("committed_at"),
        )

    def _replay_existing(self, row: Dict[str, Any]) -> MemoryTransactionResult:
        """Idempotent answer for a repeated idempotency key."""
        status = row.get("status")
        if status == JOURNAL_APPLIED:
            return self._result_from_row(row, duplicate=True)
        if status == JOURNAL_CANCELLED:
            return self._result_from_row(row)
        if status == JOURNAL_FAILED:
            return self._result_from_row(row, duplicate=True)
        # PENDING/COMMITTING from a previous (possibly crashed) attempt: replay.
        return self._commit_locked(row["txn_id"], recovery=True)


def _time_time() -> float:
    import time

    return time.time()

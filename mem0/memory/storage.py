import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _json_dumps(value: Any) -> str:
    """JSON-serialize journal payloads; ``default=str`` keeps odd metadata durably storable."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteManager:
    def __init__(self, db_path: str = ":memory:"):
        self.db_path = db_path
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self._lock = threading.Lock()
        self._migrate_history_table()
        self._create_history_table()
        self._create_messages_table()
        self._create_transaction_tables()

    def _migrate_history_table(self) -> None:
        """
        If a pre-existing history table had the old group-chat columns,
        rename it, create the new schema, copy the intersecting data, then
        drop the old table.
        """
        with self._lock:
            try:
                # Start a transaction
                self.connection.execute("BEGIN")
                cur = self.connection.cursor()

                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='history'")
                if cur.fetchone() is None:
                    self.connection.execute("COMMIT")
                    return  # nothing to migrate

                cur.execute("PRAGMA table_info(history)")
                old_cols = {row[1] for row in cur.fetchall()}

                expected_cols = {
                    "id",
                    "memory_id",
                    "old_memory",
                    "new_memory",
                    "event",
                    "created_at",
                    "updated_at",
                    "is_deleted",
                    "actor_id",
                    "role",
                }

                if old_cols == expected_cols:
                    self.connection.execute("COMMIT")
                    return

                logger.info("Migrating history table to new schema (no convo columns).")

                # Clean up any existing history_old table from previous failed migration
                cur.execute("DROP TABLE IF EXISTS history_old")

                # Rename the current history table
                cur.execute("ALTER TABLE history RENAME TO history_old")

                # Create the new history table with updated schema
                cur.execute(
                    """
                    CREATE TABLE history (
                        id           TEXT PRIMARY KEY,
                        memory_id    TEXT,
                        old_memory   TEXT,
                        new_memory   TEXT,
                        event        TEXT,
                        created_at   DATETIME,
                        updated_at   DATETIME,
                        is_deleted   INTEGER,
                        actor_id     TEXT,
                        role         TEXT
                    )
                """
                )

                # Copy data from old table to new table
                intersecting = list(expected_cols & old_cols)
                if intersecting:
                    cols_csv = ", ".join(intersecting)
                    cur.execute(f"INSERT INTO history ({cols_csv}) SELECT {cols_csv} FROM history_old")

                # Drop the old table
                cur.execute("DROP TABLE history_old")

                # Commit the transaction
                self.connection.execute("COMMIT")
                logger.info("History table migration completed successfully.")

            except Exception as e:
                # Rollback the transaction on any error
                self.connection.execute("ROLLBACK")
                logger.error(f"History table migration failed: {e}")
                raise

    def _create_history_table(self) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS history (
                        id           TEXT PRIMARY KEY,
                        memory_id    TEXT,
                        old_memory   TEXT,
                        new_memory   TEXT,
                        event        TEXT,
                        created_at   DATETIME,
                        updated_at   DATETIME,
                        is_deleted   INTEGER,
                        actor_id     TEXT,
                        role         TEXT
                    )
                """
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to create history table: {e}")
                raise

    def _create_messages_table(self) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS messages (
                        id TEXT PRIMARY KEY,
                        session_scope TEXT,
                        role TEXT,
                        content TEXT,
                        name TEXT,
                        created_at DATETIME
                    )
                """
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to create messages table: {e}")
                raise

    def add_history(
        self,
        memory_id: str,
        old_memory: Optional[str],
        new_memory: Optional[str],
        event: str,
        *,
        created_at: Optional[str] = None,
        updated_at: Optional[str] = None,
        is_deleted: int = 0,
        actor_id: Optional[str] = None,
        role: Optional[str] = None,
    ) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute(
                    """
                    INSERT INTO history (
                        id, memory_id, old_memory, new_memory, event,
                        created_at, updated_at, is_deleted, actor_id, role
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        str(uuid.uuid4()),
                        memory_id,
                        old_memory,
                        new_memory,
                        event,
                        created_at,
                        updated_at,
                        is_deleted,
                        actor_id,
                        role,
                    ),
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to add history record: {e}")
                raise

    def batch_add_history(self, records: List[Dict[str, Any]]) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.executemany(
                    """
                    INSERT INTO history (
                        id, memory_id, old_memory, new_memory, event,
                        created_at, updated_at, is_deleted, actor_id, role
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    [
                        (
                            str(uuid.uuid4()),
                            record.get("memory_id"),
                            record.get("old_memory"),
                            record.get("new_memory"),
                            record.get("event"),
                            record.get("created_at"),
                            record.get("updated_at"),
                            record.get("is_deleted", 0),
                            record.get("actor_id"),
                            record.get("role"),
                        )
                        for record in records
                    ],
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to batch add history records: {e}")
                raise

    def get_history(self, memory_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self.connection.execute(
                """
                SELECT id, memory_id, old_memory, new_memory, event,
                       created_at, updated_at, is_deleted, actor_id, role
                FROM history
                WHERE memory_id = ?
                ORDER BY created_at ASC, DATETIME(updated_at) ASC
            """,
                (memory_id,),
            )
            rows = cur.fetchall()

        return [
            {
                "id": r[0],
                "memory_id": r[1],
                "old_memory": r[2],
                "new_memory": r[3],
                "event": r[4],
                "created_at": r[5],
                "updated_at": r[6],
                "is_deleted": bool(r[7]),
                "actor_id": r[8],
                "role": r[9],
            }
            for r in rows
        ]

    def save_messages(self, messages: List[Dict[str, Any]], session_scope: str) -> None:
        if not messages:
            return
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                now = datetime.now(timezone.utc).isoformat()
                for message in messages:
                    self.connection.execute(
                        """
                        INSERT INTO messages (id, session_scope, role, content, name, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                    """,
                        (
                            str(uuid.uuid4()),
                            session_scope,
                            message.get("role"),
                            message.get("content"),
                            message.get("name"),
                            now,
                        ),
                    )
                # Evict old messages beyond the most recent 10 for this scope.
                # Wrapped in a derived table to force SQLite to materialize the
                # ORDER BY before the outer NOT IN evaluates it.
                self.connection.execute(
                    """
                    DELETE FROM messages WHERE session_scope = ? AND id NOT IN (
                        SELECT id FROM (
                            SELECT id FROM messages WHERE session_scope = ? ORDER BY created_at DESC LIMIT 10
                        )
                    )
                """,
                    (session_scope, session_scope),
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to save messages: {e}")
                raise

    def get_last_messages(self, session_scope: str, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            # Subquery picks the latest N rows (DESC + LIMIT), outer query
            # re-sorts them chronologically (ASC) for the caller.
            cur = self.connection.execute(
                """
                SELECT role, content, name, created_at FROM (
                    SELECT role, content, name, created_at
                    FROM messages
                    WHERE session_scope = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                ) ORDER BY created_at ASC
            """,
                (session_scope, limit),
            )
            rows = cur.fetchall()

        return [
            {
                "role": r[0],
                "content": r[1],
                "name": r[2],
                "created_at": r[3],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Recoverable transaction journal (journal-first outbox, mem0 #7982)
    #
    # ``memory_txns`` is the write-ahead log of one logical write (a single
    # ADD/UPDATE/DELETE or a batched ``add`` extraction). ``memory_txn_items``
    # holds the planned mutations with stable memory ids, the exact vector
    # payload/embedding and per-side completion flags. The tables are additive:
    # pre-upgrade ``history`` rows and vector records without journal rows keep
    # working unchanged during the upgrade window.
    # ------------------------------------------------------------------

    def _create_transaction_tables(self) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_txns (
                        txn_id          TEXT PRIMARY KEY,
                        idempotency_key TEXT UNIQUE,
                        scope_key        TEXT,
                        scope_json       TEXT,
                        kind             TEXT,
                        status           TEXT NOT NULL,
                        request_json     TEXT,
                        result_json      TEXT,
                        error            TEXT,
                        attempts         INTEGER NOT NULL DEFAULT 0,
                        seq_ts           REAL,
                        created_at       TEXT NOT NULL,
                        updated_at       TEXT NOT NULL,
                        committed_at     TEXT
                    )
                    """
                )
                self.connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_txn_items (
                        id             TEXT PRIMARY KEY,
                        txn_id         TEXT NOT NULL,
                        seq            INTEGER NOT NULL,
                        memory_id      TEXT NOT NULL,
                        op             TEXT NOT NULL,
                        event          TEXT,
                        old_memory     TEXT,
                        new_memory     TEXT,
                        payload_json   TEXT,
                        embedding_json TEXT,
                        vector_done    INTEGER NOT NULL DEFAULT 0,
                        history_done   INTEGER NOT NULL DEFAULT 0,
                        attempts       INTEGER NOT NULL DEFAULT 0,
                        error          TEXT,
                        created_at     TEXT NOT NULL,
                        updated_at     TEXT NOT NULL,
                        UNIQUE (txn_id, memory_id, op)
                    )
                    """
                )
                self.connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memory_txns_status ON memory_txns(status, created_at)"
                )
                self.connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memory_txn_items_txn ON memory_txn_items(txn_id)"
                )
                self.connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memory_txn_items_memory ON memory_txn_items(memory_id)"
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to create transaction journal tables: {e}")
                raise

    @staticmethod
    def _txn_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "txn_id": row[0],
            "idempotency_key": row[1],
            "scope_key": row[2],
            "scope": json.loads(row[3]) if row[3] else {},
            "kind": row[4],
            "status": row[5],
            "request": json.loads(row[6]) if row[6] else {},
            "result": json.loads(row[7]) if row[7] else None,
            "error": row[8],
            "attempts": row[9],
            "seq_ts": row[10],
            "created_at": row[11],
            "updated_at": row[12],
            "committed_at": row[13],
        }

    @staticmethod
    def _item_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row[0],
            "txn_id": row[1],
            "seq": row[2],
            "memory_id": row[3],
            "op": row[4],
            "event": row[5],
            "old_memory": row[6],
            "new_memory": row[7],
            "payload": json.loads(row[8]) if row[8] else {},
            "embedding": json.loads(row[9]) if row[9] else None,
            "vector_done": bool(row[10]),
            "history_done": bool(row[11]),
            "attempts": row[12],
            "error": row[13],
            "created_at": row[14],
            "updated_at": row[15],
        }

    _TXN_SELECT = (
        "SELECT txn_id, idempotency_key, scope_json, kind, status, request_json, result_json, "
        "error, attempts, seq_ts, created_at, updated_at, committed_at "
        "FROM memory_txns"
    )
    _ITEM_SELECT = (
        "SELECT id, txn_id, seq, memory_id, op, event, old_memory, new_memory, payload_json, "
        "embedding_json, vector_done, history_done, attempts, error, created_at, updated_at "
        "FROM memory_txn_items"
    )

    def create_transaction(self, txn: Dict[str, Any], items: List[Dict[str, Any]]) -> None:
        """Atomically persist a PENDING journal row plus its planned items.

        A duplicate ``idempotency_key`` raises ``sqlite3.IntegrityError``; the
        coordinator catches it and loads the existing transaction instead.
        """
        now = txn.get("created_at") or _iso_now()
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute(
                    """
                    INSERT INTO memory_txns (
                        txn_id, idempotency_key, scope_key, scope_json, kind, status,
                        request_json, result_json, error, attempts, seq_ts,
                        created_at, updated_at, committed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        txn["txn_id"],
                        txn.get("idempotency_key"),
                        txn.get("scope_key"),
                        _json_dumps(txn.get("scope") or {}),
                        txn.get("kind"),
                        txn.get("status", "PENDING"),
                        _json_dumps(txn.get("request") or {}),
                        _json_dumps(txn["result"]) if txn.get("result") is not None else None,
                        txn.get("error"),
                        txn.get("attempts", 0),
                        txn.get("seq_ts"),
                        now,
                        txn.get("updated_at") or now,
                        txn.get("committed_at"),
                    ),
                )
                for item in items:
                    item_now = item.get("created_at") or now
                    self.connection.execute(
                        """
                        INSERT INTO memory_txn_items (
                            id, txn_id, seq, memory_id, op, event, old_memory, new_memory,
                            payload_json, embedding_json, vector_done, history_done, attempts,
                            error, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            item.get("id") or str(uuid.uuid4()),
                            txn["txn_id"],
                            item.get("seq", 0),
                            item["memory_id"],
                            item["op"],
                            item.get("event"),
                            item.get("old_memory"),
                            item.get("new_memory"),
                            _json_dumps(item.get("payload") or {}),
                            _json_dumps(item["embedding"]) if item.get("embedding") is not None else None,
                            1 if item.get("vector_done") else 0,
                            1 if item.get("history_done") else 0,
                            item.get("attempts", 0),
                            item.get("error"),
                            item_now,
                            item.get("updated_at") or item_now,
                        ),
                    )
                self.connection.execute("COMMIT")
            except Exception:
                self.connection.execute("ROLLBACK")
                raise

    def get_transaction(self, txn_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            cur = self.connection.execute(
                "SELECT txn_id, idempotency_key, scope_key, scope_json, kind, status, request_json, "
                "result_json, error, attempts, seq_ts, created_at, updated_at, committed_at "
                "FROM memory_txns WHERE txn_id = ?",
                (txn_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            txn = self._txn_row_to_dict(row)
            cur = self.connection.execute(
                f"{self._ITEM_SELECT} WHERE txn_id = ? ORDER BY seq ASC, rowid ASC", (txn_id,)
            )
            txn["items"] = [self._item_row_to_dict(r) for r in cur.fetchall()]
        return txn

    def get_transaction_by_idempotency_key(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        if not idempotency_key:
            return None
        with self._lock:
            cur = self.connection.execute(
                "SELECT txn_id, idempotency_key, scope_key, scope_json, kind, status, request_json, "
                "result_json, error, attempts, seq_ts, created_at, updated_at, committed_at "
                "FROM memory_txns WHERE idempotency_key = ?",
                (idempotency_key,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            txn = self._txn_row_to_dict(row)
            cur = self.connection.execute(
                f"{self._ITEM_SELECT} WHERE txn_id = ? ORDER BY seq ASC, rowid ASC", (txn["txn_id"],)
            )
            txn["items"] = [self._item_row_to_dict(r) for r in cur.fetchall()]
        return txn

    def list_transactions(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            if status:
                cur = self.connection.execute(
                    "SELECT txn_id, idempotency_key, scope_key, scope_json, kind, status, request_json, "
                    "result_json, error, attempts, seq_ts, created_at, updated_at, committed_at "
                    "FROM memory_txns WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                )
            else:
                cur = self.connection.execute(
                    "SELECT txn_id, idempotency_key, scope_key, scope_json, kind, status, request_json, "
                    "result_json, error, attempts, seq_ts, created_at, updated_at, committed_at "
                    "FROM memory_txns ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
            return [self._txn_row_to_dict(r) for r in cur.fetchall()]

    def list_recoverable_transactions(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self.connection.execute(
                "SELECT txn_id, idempotency_key, scope_key, scope_json, kind, status, request_json, "
                "result_json, error, attempts, seq_ts, created_at, updated_at, committed_at "
                "FROM memory_txns WHERE status IN ('PENDING', 'COMMITTING') "
                "ORDER BY created_at ASC LIMIT ?",
                (limit,),
            )
            rows = [self._txn_row_to_dict(r) for r in cur.fetchall()]
            for txn in rows:
                item_cur = self.connection.execute(
                    f"{self._ITEM_SELECT} WHERE txn_id = ? ORDER BY seq ASC, rowid ASC", (txn["txn_id"],)
                )
                txn["items"] = [self._item_row_to_dict(r) for r in item_cur.fetchall()]
        return rows

    def update_transaction(self, txn_id: str, **fields: Any) -> None:
        allowed = {"status", "error", "attempts", "result", "committed_at"}
        sets: List[str] = []
        params: List[Any] = []
        for key, value in fields.items():
            if key not in allowed:
                continue
            column = "result_json" if key == "result" else key
            sets.append(f"{column} = ?")
            params.append(_json_dumps(value) if key == "result" and value is not None else value)
        sets.append("updated_at = ?")
        params.append(_iso_now())
        params.append(txn_id)
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute(f"UPDATE memory_txns SET {', '.join(sets)} WHERE txn_id = ?", params)
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to update transaction {txn_id}: {e}")
                raise

    def mark_txn_item_vector_done(self, txn_id: str, memory_id: str, op: Optional[str] = None) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                if op:
                    self.connection.execute(
                        "UPDATE memory_txn_items SET vector_done = 1, updated_at = ? "
                        "WHERE txn_id = ? AND memory_id = ? AND op = ?",
                        (_iso_now(), txn_id, memory_id, op),
                    )
                else:
                    self.connection.execute(
                        "UPDATE memory_txn_items SET vector_done = 1, updated_at = ? "
                        "WHERE txn_id = ? AND memory_id = ?",
                        (_iso_now(), txn_id, memory_id),
                    )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to mark vector done for {memory_id}: {e}")
                raise

    def record_txn_item_failure(self, txn_id: str, memory_id: str, error: str, op: Optional[str] = None) -> None:
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                if op:
                    self.connection.execute(
                        "UPDATE memory_txn_items SET attempts = attempts + 1, error = ?, updated_at = ? "
                        "WHERE txn_id = ? AND memory_id = ? AND op = ?",
                        (str(error)[:2000], _iso_now(), txn_id, memory_id, op),
                    )
                else:
                    self.connection.execute(
                        "UPDATE memory_txn_items SET attempts = attempts + 1, error = ?, updated_at = ? "
                        "WHERE txn_id = ? AND memory_id = ?",
                        (str(error)[:2000], _iso_now(), txn_id, memory_id),
                    )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to record item failure for {memory_id}: {e}")
                raise

    def finalize_transaction(
        self,
        txn_id: str,
        *,
        history_rows: List[Dict[str, Any]],
        result: Dict[str, Any],
        all_committed: bool,
        committed_at: Optional[str] = None,
    ) -> None:
        """Commit the audit history rows and the journal's terminal state atomically.

        History rows carry deterministic primary keys (uuid5 derived from the
        transaction/memory/op), so replays use ``INSERT OR IGNORE`` and never
        duplicate audit entries. This is the SQLite-side half of the commit; the
        vector side must already be applied (or reconciled) for every row.
        """
        now = _iso_now()
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                for hr in history_rows:
                    self.connection.execute(
                        """
                        INSERT OR IGNORE INTO history (
                            id, memory_id, old_memory, new_memory, event,
                            created_at, updated_at, is_deleted, actor_id, role
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            hr["id"],
                            hr["memory_id"],
                            hr.get("old_memory"),
                            hr.get("new_memory"),
                            hr.get("event"),
                            hr.get("created_at"),
                            hr.get("updated_at"),
                            hr.get("is_deleted", 0),
                            hr.get("actor_id"),
                            hr.get("role"),
                        ),
                    )
                    self.connection.execute(
                        "UPDATE memory_txn_items SET history_done = 1, updated_at = ? "
                        "WHERE txn_id = ? AND memory_id = ? AND op = ?",
                        (now, txn_id, hr["memory_id"], hr.get("op") or hr.get("event")),
                    )
                status = "APPLIED" if all_committed else "PENDING"
                self.connection.execute(
                    "UPDATE memory_txns SET status = ?, result_json = ?, "
                    "committed_at = COALESCE(committed_at, ?), error = NULL, updated_at = ? "
                    "WHERE txn_id = ?",
                    (status, _json_dumps(result), committed_at if all_committed else None, now, txn_id),
                )
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to finalize transaction {txn_id}: {e}")
                raise

    def cancel_transaction(self, txn_id: str, reason: Optional[str] = None) -> bool:
        """Mark a still-PENDING transaction cancelled. Returns True if this call did it."""
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                cur = self.connection.execute(
                    "UPDATE memory_txns SET status = 'CANCELLED', error = ?, updated_at = ? "
                    "WHERE txn_id = ? AND status = 'PENDING'",
                    (reason, _iso_now(), txn_id),
                )
                changed = cur.rowcount > 0
                self.connection.execute("COMMIT")
                return changed
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to cancel transaction {txn_id}: {e}")
                raise

    def get_uncommitted_memory_ids(self) -> List[str]:
        """Memory ids whose vector row exists but whose journal txn is not APPLIED.

        Search/get paths use this to hide half-committed records (crash window,
        parked failures, aborted commits). Rows with no journal item (all
        pre-upgrade data and any legacy write) are never returned.
        """
        with self._lock:
            cur = self.connection.execute(
                """
                SELECT DISTINCT i.memory_id
                FROM memory_txn_items i
                JOIN memory_txns t ON t.txn_id = i.txn_id
                WHERE t.status != 'APPLIED' AND i.vector_done = 1
                """
            )
            return [row[0] for row in cur.fetchall()]

    def reset(self) -> None:
        """Drop all tables. Caller is expected to replace this instance."""
        if not self.connection:
            raise RuntimeError("Cannot reset a closed SQLiteManager")
        with self._lock:
            try:
                self.connection.execute("BEGIN")
                self.connection.execute("DROP TABLE IF EXISTS history")
                self.connection.execute("DROP TABLE IF EXISTS messages")
                self.connection.execute("DROP TABLE IF EXISTS memory_txn_items")
                self.connection.execute("DROP TABLE IF EXISTS memory_txns")
                self.connection.execute("COMMIT")
            except Exception as e:
                self.connection.execute("ROLLBACK")
                logger.error(f"Failed to reset tables: {e}")
                raise

    def close(self) -> None:
        if self.connection:
            self.connection.close()
            self.connection = None

    def __del__(self):
        self.close()

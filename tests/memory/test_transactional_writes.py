"""Tests for the recoverable journal-first transactional write surface.

Covers the session-write contract from the task:

* extraction + conflict merge + history/vector commit as one recoverable txn;
* search/get only see APPLIED versions (visibility gate);
* retries idempotent by memory id and by idempotency key;
* distinguishable committed / duplicate / cancelled / pending / failed results;
* normal ``add``, existing-memory update/delete and no-new-content paths stay compatible;
* sync and async surfaces behave the same.
"""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from mem0.configs.base import MemoryConfig
from mem0.memory.main import AsyncMemory, Memory
from mem0.memory.storage import SQLiteManager
from mem0.memory.transactions import (
    JOURNAL_APPLIED,
    JOURNAL_CANCELLED,
    JOURNAL_FAILED,
    JOURNAL_PENDING,
    PlannedItem,
    TransactionCoordinator,
    TransactionOutcome,
    TransactionPlan,
)
from mem0.vector_stores.base import VectorStoreBase

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class DeterministicEmbedder:
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.embed_calls = 0
        self.batch_calls = 0

    def embed(self, text, action=None):
        self.embed_calls += 1
        digest = hashlib.md5(str(text).encode()).digest()
        return [((digest[i % len(digest)] / 255.0) - 0.5) for i in range(self.dim)]

    def embed_batch(self, texts, action=None):
        self.batch_calls += 1
        return [self.embed(text, action) for text in texts]


class ScriptedLLM:
    def __init__(self, response=None):
        self.response = response if response is not None else json.dumps({"memory": [{"text": "Fact one"}]})
        self.calls = []

    def generate_response(self, messages=None, response_format=None, **kwargs):
        self.calls.append(messages)
        return self.response


class FakeVectorStore(VectorStoreBase):
    """In-memory vector store with optional per-id / batch failure injection."""

    def __init__(self):
        self.rows = {}
        self.insert_calls = 0
        self.update_calls = []
        self.delete_calls = []
        self.fail_batch = False
        self.fail_ids = set()
        self.fail_data_substrings = set()

    def _maybe_fail(self, ids, payloads):
        if self.fail_batch and len(ids) > 1:
            raise RuntimeError("batch insert rejected by vector service")
        for mid, payload in zip(ids, payloads or []):
            if mid in self.fail_ids:
                raise RuntimeError(f"vector service down for {mid}")
            data = (payload or {}).get("data", "")
            if any(needle in data for needle in self.fail_data_substrings):
                raise RuntimeError(f"record rejected by vector store: {data}")

    def insert(self, vectors, payloads=None, ids=None):
        self.insert_calls += 1
        ids = list(ids or [])
        payloads = list(payloads or [])
        vectors = list(vectors or [])
        self._maybe_fail(ids, payloads)
        for i, mid in enumerate(ids):
            self.rows[mid] = SimpleNamespace(
                id=mid,
                vector=vectors[i] if i < len(vectors) else None,
                payload=payloads[i] if i < len(payloads) else {},
                score=1.0,
            )

    def search(self, query, vectors, top_k=5, filters=None):
        rows = list(self.rows.values())
        if filters:
            for key in ("user_id", "agent_id", "run_id"):
                if filters.get(key):
                    rows = [r for r in rows if r.payload.get(key) == filters[key]]
        return [SimpleNamespace(id=r.id, payload=r.payload, score=0.9) for r in rows[:top_k]]

    def delete(self, vector_id):
        self.rows.pop(vector_id, None)
        self.delete_calls.append(vector_id)

    def update(self, vector_id, vector=None, payload=None):
        row = self.rows.get(vector_id)
        if row is None:
            return False
        if payload is not None:
            row.payload = payload
        if vector is not None:
            row.vector = vector
        self.update_calls.append(vector_id)
        return True

    def get(self, vector_id):
        return self.rows.get(vector_id)

    def list(self, filters=None, top_k=None):
        rows = list(self.rows.values())
        if filters:
            for key in ("user_id", "agent_id", "run_id"):
                if filters.get(key):
                    rows = [r for r in rows if r.payload.get(key) == filters[key]]
        return rows

    def create_col(self, name, vector_size, distance):
        pass

    def list_cols(self):
        return ["mem0"]

    def delete_col(self):
        self.rows.clear()

    def col_info(self):
        return {}

    def reset(self):
        self.rows.clear()


@pytest.fixture
def store():
    return FakeVectorStore()


@pytest.fixture
def journal_db(tmp_path):
    db = SQLiteManager(str(tmp_path / "journal.db"))
    yield db
    db.close()


def _plan(items, key=None, scope="u:alice", kind="add_transaction"):
    return TransactionPlan(
        txn_kind=kind,
        scope_key=scope,
        scope={"user_id": "alice"},
        idempotency_key=key,
        items=items,
    )


def _add_item(memory_id, text, payload=None, embedding=None, op="ADD"):
    return PlannedItem(
        memory_id=memory_id,
        op=op,
        event=op,
        new_memory=text if op != "DELETE" else None,
        old_memory=None if op == "ADD" else "old",
        payload=payload or {"data": text, "hash": hashlib.md5(str(text).encode()).hexdigest()},
        embedding=embedding or [0.1, 0.2, 0.3],
    )


# ---------------------------------------------------------------------------
# Coordinator-level contract (durable SQLite journal + fake vector store)
# ---------------------------------------------------------------------------


class TestCoordinatorTransaction:
    def test_commit_is_atomic_verdict_with_history(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store)
        result = coord.submit_plan(_plan([_add_item("m1", "hello"), _add_item("m2", "world")], key="k1"))

        assert result.outcome == TransactionOutcome.COMMITTED
        assert result.ok and result.journal_status == JOURNAL_APPLIED
        assert [e["id"] for e in result.results] == ["m1", "m2"]
        assert set(store.rows) == {"m1", "m2"}
        assert [h["event"] for h in journal_db.get_history("m1")] == ["ADD"]
        assert [h["event"] for h in journal_db.get_history("m2")] == ["ADD"]
        assert journal_db.get_uncommitted_memory_ids() == []

    def test_duplicate_key_returns_duplicate_without_recommit(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store)
        first = coord.submit_plan(_plan([_add_item("m1", "hello")], key="dup"))
        assert first.outcome == TransactionOutcome.COMMITTED
        calls_after_first = store.insert_calls

        second = coord.submit_plan(_plan([_add_item("m1", "hello")], key="dup"))
        assert second.outcome == TransactionOutcome.DUPLICATE
        assert second.duplicate and second.ok
        assert second.transaction_id == first.transaction_id
        assert store.insert_calls == calls_after_first  # no second apply
        assert len(journal_db.get_history("m1")) == 1

    def test_vector_failure_leaves_recoverable_pending_then_sweep_commits(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store)
        store.fail_ids = {"m3"}
        result = coord.submit_plan(_plan([_add_item("m3", "car")], key="k3", scope="u:bob"))

        assert result.outcome == TransactionOutcome.PENDING
        assert result.recoverable and result.pending_memory_ids == ["m3"]
        assert "m3" not in store.rows
        # Nothing vector-applied -> visibility gate has nothing to hide.
        assert journal_db.get_uncommitted_memory_ids() == []

        store.fail_ids.clear()
        outcomes = coord.recover_pending()
        assert outcomes[result.transaction_id] == "committed"
        assert "m3" in store.rows
        assert len(journal_db.get_history("m3")) == 1
        assert journal_db.get_uncommitted_memory_ids() == []
        assert coord.get_result(result.transaction_id).ok

    def test_crash_after_vector_before_finalize_is_reconciled_without_double_apply(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store)
        # Simulate: vector write landed and item flag persisted, but the
        # SQLite finalize (history + APPLIED) never happened.
        store.rows["m4"] = SimpleNamespace(id="m4", payload={"data": "bike", "hash": "h4"}, score=1.0)
        journal_db.create_transaction(
            {"txn_id": "tx4", "status": JOURNAL_PENDING, "seq_ts": 1.0, "scope_key": "u:carol"},
            [{"seq": 0, "memory_id": "m4", "op": "ADD", "event": "ADD",
              "new_memory": "bike", "payload": {"data": "bike", "hash": "h4"}, "embedding": [0.5]}],
        )
        journal_db.mark_txn_item_vector_done("tx4", "m4", "ADD")

        before = store.insert_calls
        result = coord.recover_txn("tx4")
        assert result.ok and result.journal_status == JOURNAL_APPLIED
        assert store.insert_calls == before  # reconcile hit, no re-insert
        assert len(journal_db.get_history("m4")) == 1
        # Replaying finalize keeps a single deterministic history row.
        coord.recover_txn("tx4")
        assert len(journal_db.get_history("m4")) == 1

    def test_cancel_prepared_transaction_is_terminal_and_not_replayed(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store)
        prepared = coord.prepare_plan(_plan([_add_item("m5", "secret")], key="ckey", scope="u:dave"))
        assert prepared.journal_status == JOURNAL_PENDING
        assert "m5" not in store.rows

        cancelled = coord.cancel_txn(prepared.transaction_id, reason="user abort")
        assert cancelled.outcome == TransactionOutcome.CANCELLED
        assert cancelled.cancelled and not cancelled.ok
        assert coord.recover_pending() == {}  # cancelled rows are never swept

        # Same key re-submission answers with the durable cancellation.
        again = coord.submit_plan(_plan([_add_item("m5", "secret")], key="ckey", scope="u:dave"))
        assert again.outcome == TransactionOutcome.CANCELLED and again.cancelled
        assert "m5" not in store.rows

    def test_failed_rows_park_after_max_retries_and_isolate_poison(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store, max_retries=2)
        store.fail_ids = {"m9"}
        result = coord.submit_plan(_plan([_add_item("m9", "broken")], key="k9"))
        assert result.outcome == TransactionOutcome.PENDING

        outcomes = coord.recover_pending(max_retries=2)
        # Each sweep is one recovery attempt; the first failure leaves it PENDING.
        assert outcomes[result.transaction_id] == "pending"
        outcomes = coord.recover_pending(max_retries=2)
        assert outcomes[result.transaction_id] == "failed"
        parked = coord.get_result(result.transaction_id)
        assert parked.journal_status == JOURNAL_FAILED and parked.recoverable

        # A second, healthy transaction is processed in the same sweep despite
        # the poison row.
        healthy = coord.submit_plan(_plan([_add_item("m10", "ok")], key="k10"))
        assert healthy.ok

    def test_clock_rollback_does_not_freeze_recovery(self, journal_db, store):
        clock = {"now": 1000.0}
        coord = TransactionCoordinator(journal_db, store, clock=lambda: clock["now"])
        store.fail_ids = {"m11"}
        result = coord.submit_plan(_plan([_add_item("m11", "x")], key="k11"))
        assert result.outcome == TransactionOutcome.PENDING
        # Clock jumps backwards before the sweep; the row must still be mature.
        clock["now"] = 10.0
        store.fail_ids.clear()
        outcomes = coord.recover_pending(pending_timeout=3600.0)
        assert outcomes[result.transaction_id] == "committed"

    def test_uncommitted_vector_row_is_hidden_until_committed(self, journal_db, store):
        coord = TransactionCoordinator(journal_db, store)
        store.rows["m12"] = SimpleNamespace(id="m12", payload={"data": "half"}, score=1.0)
        journal_db.create_transaction(
            {"txn_id": "tx12", "status": JOURNAL_PENDING, "seq_ts": 1.0},
            [{"seq": 0, "memory_id": "m12", "op": "ADD", "event": "ADD",
              "new_memory": "half", "payload": {"data": "half"}, "embedding": [0.1]}],
        )
        journal_db.mark_txn_item_vector_done("tx12", "m12", "ADD")
        assert journal_db.get_uncommitted_memory_ids() == ["m12"]

        result = coord.recover_txn("tx12")
        assert result.ok
        assert journal_db.get_uncommitted_memory_ids() == []

    def test_non_durable_db_uses_legacy_sequence(self, store):
        mock_db = MagicMock()
        coord = TransactionCoordinator(mock_db, store)
        assert coord.durable is False
        result = coord.submit_mutation(op="ADD", memory_id="ml", new_memory="x",
                                       payload={"data": "x"}, embedding=[0.1])
        assert result.ok
        assert store.insert_calls == 1
        mock_db.add_history.assert_called_once()


# ---------------------------------------------------------------------------
# Integrated Memory / AsyncMemory end-to-end
# ---------------------------------------------------------------------------


@pytest.fixture
def memory_stack(tmp_path, monkeypatch):
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    embedder = DeterministicEmbedder()
    vs = FakeVectorStore()
    llm = ScriptedLLM()
    with (
        patch("mem0.utils.factory.EmbedderFactory.create", return_value=embedder),
        patch("mem0.utils.factory.VectorStoreFactory.create", return_value=vs),
        patch("mem0.utils.factory.LlmFactory.create", return_value=llm),
        patch("mem0.memory.main.capture_event"),
        patch("mem0.memory.main.extract_entities_batch", return_value=[]),
        patch("mem0.memory.main.extract_entities", return_value=[]),
    ):
        config = MemoryConfig(history_db_path=str(tmp_path / "memory.db"))
        memory = Memory(config)
        yield memory, vs, llm, embedder
        memory.close()


class TestMemoryAddTransaction:
    def test_happy_path_commits_history_and_is_visible(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        llm.response = json.dumps({"memory": [{"text": "User name is Aryan"}, {"text": "User likes Python"}]})

        result = memory.add_transaction("Hi, I am Aryan and I love Python", user_id="u1", idempotency_key="t1")

        assert result.success
        assert result.outcome == TransactionOutcome.COMMITTED
        assert result.status == "committed"
        assert len(result.results) == 2
        ids = [entry["id"] for entry in result.results]
        assert all(mid in vs.rows for mid in ids)
        for mid in ids:
            assert [h["event"] for h in memory.history(mid)] == ["ADD"]

        fetched = memory.get(ids[0])
        assert fetched is not None and fetched["memory"] == "User name is Aryan"
        listed = memory.get_all(filters={"user_id": "u1"})["results"]
        assert {item["id"] for item in listed} == set(ids)

        txn = memory.get_transaction(result.transaction_id)
        assert txn.journal_status == JOURNAL_APPLIED

    def test_duplicate_submission_is_distinct_and_does_not_recommit(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        llm.response = json.dumps({"memory": [{"text": "One stable fact"}]})

        first = memory.add_transaction("same input", user_id="u1", idempotency_key="dup-1")
        assert first.success
        assert vs.insert_calls == 1

        second = memory.add_transaction("same input", user_id="u1", idempotency_key="dup-1")
        assert second.outcome == TransactionOutcome.DUPLICATE
        assert second.duplicate and second.success
        assert second.transaction_id == first.transaction_id
        assert second.results == first.results
        assert vs.insert_calls == 1
        assert len(vs.rows) == 1
        assert len(memory.history(first.results[0]["id"])) == 1

    def test_cancel_handle_produces_cancelled_and_is_recoverable_state(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        handle = memory.begin_transaction("a secret plan", user_id="u2", idempotency_key="cancel-1")
        assert handle.status == JOURNAL_PENDING
        txn_id = handle.transaction_id
        assert vs.rows == {}  # prepare only journals; no vector apply

        cancelled = handle.cancel("user changed their mind")
        assert cancelled.outcome == TransactionOutcome.CANCELLED
        assert cancelled.cancelled and not cancelled.success
        assert memory.get_transaction(txn_id).journal_status == JOURNAL_CANCELLED
        assert memory.recover_pending_transactions() == {}

        repeated = memory.add_transaction("a secret plan", user_id="u2", idempotency_key="cancel-1")
        assert repeated.outcome == TransactionOutcome.CANCELLED and repeated.cancelled
        assert vs.rows == {}

    def test_partial_vector_failure_then_idempotent_recovery(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        llm.response = json.dumps({
            "memory": [
                {"text": "User name is Aryan"},
                {"text": "User is allergic to penicillin"},
                {"text": "User works as an engineer"},
            ]
        })
        poison = "User is allergic to penicillin"
        vs.fail_data_substrings = {poison}

        result = memory.add_transaction("about Aryan", user_id="u3", idempotency_key="partial-1")
        # Batch insert fails -> per-item fallback; poison rejected, other two commit.
        assert result.outcome == TransactionOutcome.PENDING
        assert result.recoverable
        committed = {e["memory"] for e in result.results}
        assert poison not in committed and len(committed) == 2
        assert len(vs.rows) == 2

        vs.fail_data_substrings.clear()
        recovered = memory.recover_transaction(result.transaction_id)
        assert recovered.success
        assert len(recovered.results) == 3
        assert len(vs.rows) == 3
        for entry in recovered.results:
            assert len(memory.history(entry["id"])) == 1

        # Retrying recovery again changes nothing.
        again = memory.recover_transaction(result.transaction_id)
        assert again.success and len(vs.rows) == 3

    def test_search_hides_uncommitted_crash_window_row(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        result = memory.add_transaction("committed fact", user_id="u4", idempotency_key="gate-ok")
        committed_id = result.results[0]["id"]

        # Fabricate a crash-window row: vector present, txn still PENDING with flag.
        hidden_id = "hidden-half-memory"
        vs.rows[hidden_id] = SimpleNamespace(
            id=hidden_id, payload={"data": "half written fact", "user_id": "u4"}, score=0.9
        )
        memory.db.create_transaction(
            {"txn_id": "gate-txn", "status": JOURNAL_PENDING, "seq_ts": 1.0,
             "scope_key": "user_id=u4", "scope": {"user_id": "u4"}},
            [{"seq": 0, "memory_id": hidden_id, "op": "ADD", "event": "ADD",
              "new_memory": "half written fact",
              "payload": {"data": "half written fact", "user_id": "u4"}, "embedding": [0.1]}],
        )
        memory.db.mark_txn_item_vector_done("gate-txn", hidden_id, "ADD")

        assert memory.get(hidden_id) is None
        all_ids = {item["id"] for item in memory.get_all(filters={"user_id": "u4"})["results"]}
        assert hidden_id not in all_ids and committed_id in all_ids

        found = memory.search("half written", filters={"user_id": "u4"}, limit=10)["results"]
        assert all(item["id"] != hidden_id for item in found)

        recovered = memory.recover_transaction("gate-txn")
        assert recovered.ok
        assert memory.get(hidden_id) is not None

    def test_no_new_content_path_is_successful_empty_and_idempotent(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        llm.response = json.dumps({"memory": []})

        result = memory.add_transaction("nothing extractable", user_id="u5", idempotency_key="empty-1")
        assert result.success and result.results == [] and result.item_count == 0
        assert vs.rows == {}

        repeat = memory.add_transaction("nothing extractable", user_id="u5", idempotency_key="empty-1")
        assert repeat.outcome == TransactionOutcome.DUPLICATE and repeat.results == []

    def test_infer_false_raw_path(self, memory_stack):
        memory, vs, llm, embedder = memory_stack
        result = memory.add_transaction("a raw unprocessed fact", user_id="u6", infer=False,
                                        idempotency_key="raw-1")
        assert result.success
        assert len(result.results) == 1
        entry = result.results[0]
        assert entry["memory"] == "a raw unprocessed fact" and entry["role"] == "user"
        assert memory.get(entry["id"])["memory"] == "a raw unprocessed fact"

    def test_classic_add_paths_remain_compatible(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        # infer=True default pipeline still returns the classic {"results": [...]} shape.
        classic = memory.add([{"role": "user", "content": "classic conversational input"}], user_id="u7")
        assert set(classic.keys()) == {"results"}
        assert classic["results"][0]["event"] == "ADD"
        assert memory.get(classic["results"][0]["id"]) is not None

        # infer=False classic path via the same add() surface.
        raw = memory.add("classic raw input", user_id="u7", infer=False)
        assert raw["results"][0]["memory"] == "classic raw input"

    def test_update_and_delete_go_through_journal_and_history(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        created = memory.add_transaction("Original text", user_id="u8", infer=False, idempotency_key="crud-1")
        mid = created.results[0]["id"]

        updated = memory.update(mid, text="Updated text")
        assert "success" in updated["message"].lower()
        assert [h["event"] for h in memory.history(mid)] == ["ADD", "UPDATE"]
        assert memory.get(mid)["memory"] == "Updated text"

        deleted = memory.delete(mid)
        assert "deleted" in deleted["message"].lower()
        assert [h["event"] for h in memory.history(mid)] == ["ADD", "UPDATE", "DELETE"]
        assert memory.get(mid) is None

    def test_transactional_api_with_mock_sqlite_falls_back_to_legacy(self, monkeypatch, tmp_path):
        """A SQLiteManager test double (as in the existing unit suites) keeps working."""
        monkeypatch.setenv("MEM0_TELEMETRY", "false")
        embedder = DeterministicEmbedder()
        vs = FakeVectorStore()
        llm = ScriptedLLM()
        mock_db = MagicMock()
        mock_db.get_last_messages.return_value = []
        with (
            patch("mem0.utils.factory.EmbedderFactory.create", return_value=embedder),
            patch("mem0.utils.factory.VectorStoreFactory.create", return_value=vs),
            patch("mem0.utils.factory.LlmFactory.create", return_value=llm),
            patch("mem0.memory.main.SQLiteManager", return_value=mock_db),
            patch("mem0.memory.main.capture_event"),
            patch("mem0.memory.main.extract_entities_batch", return_value=[]),
            patch("mem0.memory.main.extract_entities", return_value=[]),
        ):
            memory = Memory(MemoryConfig(history_db_path=str(tmp_path / "x.db")))
            result = memory.add_transaction("mock-db raw", user_id="u9", infer=False)
            assert result.success
            assert result.outcome == TransactionOutcome.COMMITTED
            assert vs.insert_calls == 1
            mock_db.add_history.assert_called()
            memory.close()

    def test_legacy_add_surface_carries_idempotency_key(self, memory_stack):
        memory, vs, llm, _ = memory_stack
        # The classic add() call style gains the transactional verdict only
        # when the new opt-in parameters are supplied.
        result = memory.add("via legacy add", user_id="u10", idempotency_key="legacy-key")
        assert result.success
        assert result.outcome == TransactionOutcome.COMMITTED

        repeat = memory.add("via legacy add", user_id="u10", idempotency_key="legacy-key")
        assert repeat.outcome == TransactionOutcome.DUPLICATE and repeat.success
        assert vs.insert_calls == 1  # no double commit

        flagged = memory.add("via transactional flag", user_id="u10", transactional=True)
        assert flagged.success and flagged.transaction_id

    def test_handle_commit_is_idempotent_and_context_block_cancels_on_error(self, memory_stack):
        memory, vs, llm, _ = memory_stack

        handle = memory.begin_transaction("handle fact", user_id="u11", idempotency_key="handle-1")
        assert handle.status == JOURNAL_PENDING
        result = handle.commit()
        assert result.success and handle.ok
        assert len(vs.rows) == 1
        # Calling commit twice on the same handle never re-commits.
        assert handle.commit().success
        assert len(vs.rows) == 1

        with pytest.raises(RuntimeError, match="boom"):
            with memory.begin_transaction("ctx fact", user_id="u11", idempotency_key="ctx-1") as ctx:
                assert ctx.status == JOURNAL_PENDING
                raise RuntimeError("boom")
        assert memory.get_transaction(ctx.transaction_id).journal_status == JOURNAL_CANCELLED
        assert memory.recover_pending_transactions() == {}

@pytest.mark.asyncio
class TestAsyncMemoryAddTransaction:
    async def test_async_happy_duplicate_cancel_recovery(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MEM0_TELEMETRY", "false")
        embedder = DeterministicEmbedder()
        vs = FakeVectorStore()
        llm = ScriptedLLM(
            response=json.dumps({"memory": [{"text": "Async fact one"}, {"text": "Async fact two"}]})
        )
        with (
            patch("mem0.utils.factory.EmbedderFactory.create", return_value=embedder),
            patch("mem0.utils.factory.VectorStoreFactory.create", return_value=vs),
            patch("mem0.utils.factory.LlmFactory.create", return_value=llm),
            patch("mem0.memory.main.capture_event"),
            patch("mem0.memory.main.extract_entities_batch", return_value=[]),
            patch("mem0.memory.main.extract_entities", return_value=[]),
        ):
            memory = AsyncMemory(MemoryConfig(history_db_path=str(tmp_path / "async.db")))
            try:
                result = await memory.add_transaction("async input", user_id="a1", idempotency_key="ak1")
                assert result.success and len(result.results) == 2
                assert len(vs.rows) == 2

                dup = await memory.add_transaction("async input", user_id="a1", idempotency_key="ak1")
                assert dup.outcome == TransactionOutcome.DUPLICATE and dup.success
                assert vs.insert_calls == 1

                # Prepare -> cancel workflow.
                prepared = await memory.prepare_transaction("cancellable", user_id="a2",
                                                            idempotency_key="acancel")
                assert prepared.journal_status == JOURNAL_PENDING
                cancelled = await memory.cancel_transaction(prepared.transaction_id, reason="nope")
                assert cancelled.outcome == TransactionOutcome.CANCELLED
                assert await memory.recover_pending_transactions() == {}

                # Fault + recovery by id: poison one extracted fact during the
                # afault submission, then clear the fault and recover.
                vs.fail_data_substrings = {"Async fact two"}
                faulted = await memory.add_transaction("async fault", user_id="a3", idempotency_key="afault")
                assert faulted.outcome == TransactionOutcome.PENDING
                vs.fail_data_substrings.clear()
                recovered = await memory.recover_transaction(faulted.transaction_id)
                assert recovered.success
                assert len(vs.rows) == 4  # 2 (ak1) + 2 (afault after recovery)
            finally:
                memory.close()

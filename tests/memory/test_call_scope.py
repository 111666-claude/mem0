"""Regression tests for per-call identity scope (multi-user isolation).

A single Memory/AsyncMemory instance can serve many users in one process.
These tests pin the contract:

* scope is captured from the call arguments and never read from shared state;
* an ID-based read/write/delete verifies the same identity the call supplied;
* a missing identity is rejected and a foreign identity raises PermissionError;
* the legacy single-user path (no filters) and the multi-agent path stay valid;
* a cancelled async add never leaves an orphaned vector behind.
"""

import asyncio
import json
import threading

import pytest

from mem0.memory.main import AsyncMemory, CallScope, Memory


def _make_sync_memory(mocker, tmp_path):
    mocker.patch("mem0.memory.main.MEM0_TELEMETRY", False)
    embedder = mocker.MagicMock()
    embedder.embed.return_value = [0.1, 0.2, 0.3, 0.4]
    embedder.embed_batch.side_effect = lambda texts, *a, **k: [[0.1, 0.2, 0.3, 0.4] for _ in texts]
    mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=embedder)
    mocker.patch("mem0.utils.factory.LlmFactory.create", return_value=mocker.MagicMock())
    return Memory.from_config(
        {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": str(tmp_path / "qdrant"),
                    "collection_name": "scope",
                    "embedding_model_dims": 4,
                },
            },
            "history_db_path": str(tmp_path / "history.db"),
        }
    )


def _make_async_memory(mocker, tmp_path):
    mocker.patch("mem0.memory.main.MEM0_TELEMETRY", False)
    embedder = mocker.MagicMock()
    embedder.embed.return_value = [0.1, 0.2, 0.3, 0.4]
    embedder.embed_batch.side_effect = lambda texts, *a, **k: [[0.1, 0.2, 0.3, 0.4] for _ in texts]
    mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=embedder)
    mocker.patch("mem0.utils.factory.LlmFactory.create", return_value=mocker.MagicMock())
    return AsyncMemory.from_config(
        {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": str(tmp_path / "qdrant-async"),
                    "collection_name": "scope-async",
                    "embedding_model_dims": 4,
                },
            },
            "history_db_path": str(tmp_path / "history-async.db"),
        }
    )


# --------------------------------------------------------------------------- #
# CallScope unit behaviour
# --------------------------------------------------------------------------- #
def test_call_scope_does_not_mutate_caller_filters():
    original = {"user_id": "alice", "custom": {"in": ["x"]}}
    scope = CallScope.from_filters(original)
    assert scope.user_id == "alice"
    assert scope.provided is True
    # The caller's filters object is read, never mutated.
    assert original == {"user_id": "alice", "custom": {"in": ["x"]}}


def test_call_scope_rejects_blank_identity():
    with pytest.raises(ValueError):
        CallScope.from_filters({"user_id": "   "})


def test_call_scope_verify_payload_matches_supplied_keys_only():
    # Multi-agent: a user-scoped call matches a user+agent stored record.
    scope = CallScope.from_filters({"user_id": "alice"})
    scope.verify_payload({"user_id": "alice", "agent_id": "support-bot"}, "get", "m1")

    foreign = CallScope.from_filters({"user_id": "bob"})
    with pytest.raises(PermissionError):
        foreign.verify_payload({"user_id": "alice"}, "get", "m1")

    agent_scope = CallScope.from_filters({"user_id": "alice", "agent_id": "other"})
    with pytest.raises(PermissionError):
        agent_scope.verify_payload({"user_id": "alice", "agent_id": "support-bot"}, "get", "m1")


def test_scope_mismatch_error_does_not_leak_identity_value():
    scope = CallScope.from_filters({"user_id": "secret-user"})
    with pytest.raises(PermissionError) as exc:
        scope.verify_payload({"user_id": "someone-else"}, "delete", "mem-9")
    assert "secret-user" not in str(exc.value)


# --------------------------------------------------------------------------- #
# Sync Memory
# --------------------------------------------------------------------------- #
def test_sync_id_operations_enforce_scope(mocker, tmp_path):
    memory = _make_sync_memory(mocker, tmp_path)
    added = memory.add([{"role": "user", "content": "alice fact"}], user_id="alice", infer=False)
    memory_id = added["results"][0]["id"]

    # Same identity can read, update and delete.
    assert memory.get(memory_id, filters={"user_id": "alice"}) is not None
    memory.update(memory_id, text="alice updated", filters={"user_id": "alice"})
    assert memory.history(memory_id, filters={"user_id": "alice"})

    # A different user is denied on every ID-based operation.
    with pytest.raises(PermissionError):
        memory.get(memory_id, filters={"user_id": "bob"})
    with pytest.raises(PermissionError):
        memory.update(memory_id, text="hijack", filters={"user_id": "bob"})
    with pytest.raises(PermissionError):
        memory.history(memory_id, filters={"user_id": "bob"})
    with pytest.raises(PermissionError):
        memory.delete(memory_id, filters={"user_id": "bob"})

    # The denied delete must not have removed the memory.
    assert memory.get(memory_id, filters={"user_id": "alice"}) is not None


def test_sync_legacy_unscoped_path_still_works(mocker, tmp_path):
    memory = _make_sync_memory(mocker, tmp_path)
    memory_id = memory.add([{"role": "user", "content": "legacy fact"}], user_id="alice", infer=False)["results"][0][
        "id"
    ]
    # No filters -> legacy single-user behaviour, no PermissionError.
    assert memory.get(memory_id) is not None
    memory.update(memory_id, text="legacy updated")
    assert memory.history(memory_id)
    memory.delete(memory_id)
    assert memory.get(memory_id) is None


def test_sync_multi_agent_scope_compatibility(mocker, tmp_path):
    memory = _make_sync_memory(mocker, tmp_path)
    memory_id = memory.add(
        [{"role": "user", "content": "agent fact"}],
        user_id="alice",
        agent_id="support-bot",
        infer=False,
    )["results"][0]["id"]
    # A user-only scope still sees the agent-scoped memory.
    assert memory.get(memory_id, filters={"user_id": "alice"}) is not None
    # An exact agent+user scope matches too.
    assert memory.get(memory_id, filters={"user_id": "alice", "agent_id": "support-bot"}) is not None


def test_sync_empty_scope_is_rejected(mocker, tmp_path):
    memory = _make_sync_memory(mocker, tmp_path)
    with pytest.raises(ValueError):
        memory.get("anything", filters={"user_id": ""})


# --------------------------------------------------------------------------- #
# AsyncMemory
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_async_id_operations_enforce_scope(mocker, tmp_path):
    memory = _make_async_memory(mocker, tmp_path)
    memory_id = (await memory.add([{"role": "user", "content": "alice fact"}], user_id="alice", infer=False))[
        "results"
    ][0]["id"]

    assert await memory.get(memory_id, filters={"user_id": "alice"}) is not None
    await memory.update(memory_id, text="alice updated", filters={"user_id": "alice"})
    await memory.history(memory_id, filters={"user_id": "alice"})

    with pytest.raises(PermissionError):
        await memory.get(memory_id, filters={"user_id": "bob"})
    with pytest.raises(PermissionError):
        await memory.update(memory_id, text="hijack", filters={"user_id": "bob"})
    with pytest.raises(PermissionError):
        await memory.delete(memory_id, filters={"user_id": "bob"})

    assert await memory.get(memory_id, filters={"user_id": "alice"}) is not None


@pytest.mark.asyncio
async def test_async_legacy_unscoped_path_still_works(mocker, tmp_path):
    memory = _make_async_memory(mocker, tmp_path)
    memory_id = (await memory.add([{"role": "user", "content": "legacy fact"}], user_id="alice", infer=False))[
        "results"
    ][0]["id"]
    assert await memory.get(memory_id) is not None
    await memory.update(memory_id, text="legacy updated")
    await memory.delete(memory_id)
    assert await memory.get(memory_id) is None


@pytest.mark.asyncio
async def test_async_cancelled_add_rolls_back_inserted_vector(mocker, tmp_path):
    memory = _make_async_memory(mocker, tmp_path)
    # Seed one committed memory so the store is non-empty.
    seed_id = (await memory.add([{"role": "user", "content": "seed fact"}], user_id="alice", infer=False))["results"][
        0
    ]["id"]

    entered = threading.Event()
    release = threading.Event()
    real_add_history = memory.db.add_history

    def blocking_add_history(*args, **kwargs):
        # The vector insert has already committed at this point.
        entered.set()
        # Park the worker thread until the test releases it post-cancel.
        release.wait(timeout=10)
        return real_add_history(*args, **kwargs)

    memory.db.add_history = blocking_add_history
    try:
        task = asyncio.create_task(memory.add([{"role": "user", "content": "late fact"}], user_id="alice", infer=False))
        # entered is a threading.Event; poll it without blocking the event loop.
        while not entered.wait(timeout=0.01):
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        memory.db.add_history = real_add_history

    # The seeded memory survives; the cancelled add left no orphan vector.
    assert await memory.get(seed_id) is not None
    listed = await asyncio.to_thread(memory.vector_store.list, filters={"user_id": "alice"}, top_k=100)
    rows = listed[0] if listed and isinstance(listed[0], list) else listed
    assert {row.id for row in rows} == {seed_id}


def _build_mock_async_memory(mocker):
    """Fully mocked AsyncMemory: no real threads touch a shared embedded DB."""
    embedder = mocker.MagicMock()
    embedder.embed.return_value = [0.1, 0.2, 0.3]
    embedder.embed_batch.side_effect = lambda texts, *a, **k: [[0.1, 0.2, 0.3] for _ in texts]
    mocker.patch("mem0.utils.factory.EmbedderFactory.create", return_value=embedder)

    vector_store = mocker.MagicMock()
    vector_store.search.return_value = []
    mocker.patch(
        "mem0.utils.factory.VectorStoreFactory.create",
        side_effect=[vector_store, mocker.MagicMock()],
    )

    llm = mocker.MagicMock()
    llm.generate_response.return_value = json.dumps(
        {"memory": [
            {"id": "0", "text": "fact one", "attributed_to": "user"},
            {"id": "1", "text": "fact two", "attributed_to": "user"},
        ]}
    )
    mocker.patch("mem0.utils.factory.LlmFactory.create", return_value=llm)
    mocker.patch("mem0.memory.main.SQLiteManager", mocker.MagicMock())
    mocker.patch("mem0.memory.main.MEM0_TELEMETRY", False)

    memory = AsyncMemory()
    memory.config = mocker.MagicMock()
    memory.config.custom_instructions = None
    memory.config.custom_update_memory_prompt = None
    memory.api_version = "v1.1"
    memory.vector_store = vector_store
    memory.db = mocker.MagicMock()
    return memory


@pytest.mark.asyncio
async def test_async_cancelled_inferred_add_rolls_back_candidate_vectors(mocker):
    memory = _build_mock_async_memory(mocker)

    entered = threading.Event()
    release = threading.Event()
    real_insert = memory.vector_store.insert

    def blocking_insert(*args, **kwargs):
        entered.set()
        release.wait(timeout=10)
        return real_insert(*args, **kwargs)

    memory.vector_store.insert = blocking_insert
    try:
        task = asyncio.create_task(
            memory.add([{"role": "user", "content": "two facts"}], user_id="alice", infer=True)
        )
        while not entered.wait(timeout=0.01):
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()

    # Every candidate id is rolled back; no history or session write committed.
    deleted_ids = {
        call.kwargs.get("vector_id") for call in memory.vector_store.delete.call_args_list
    }
    assert deleted_ids, "cancellation must trigger rollback deletes"
    memory.db.batch_add_history.assert_not_called()
    memory.db.add_history.assert_not_called()
    memory.db.save_messages.assert_not_called()

"""End-to-end rerank behaviour through ``Memory.search``.

The reranker is a small :class:`BaseReranker` subclass (same contract as every
provider), so these tests pin the integration rather than a provider SDK:
success reorders, failure and cancellation keep the retrieval results and
report a degraded status, and the ordinary no-reranker / empty-candidate paths
are untouched.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from mem0.memory import main as memory_main
from mem0.memory.main import AsyncMemory, Memory
from mem0.reranker.base import BaseReranker


class ScriptedReranker(BaseReranker):
    """Returns scripted scores (or raises a scripted error) and records calls."""

    def __init__(self, scores=None, error=None):
        self.config = None
        self.scores = scores
        self.error = error
        self.calls = []
        super().__init__()

    def _score_documents(self, query, documents, cancel_token=None):
        self.calls.append(list(documents))
        if cancel_token is not None:
            cancel_token.check()
        if self.error is not None:
            raise self.error
        return self.scores if self.scores is not None else [0.1 for _ in documents]


@pytest.fixture(autouse=True)
def silence_notices(monkeypatch):
    for name in (
        "capture_event",
        "display_temporal_usage_notice",
        "display_scale_threshold_notice",
        "display_performance_slow_query_notice",
        "display_first_run_notice",
    ):
        monkeypatch.setattr(memory_main, name, MagicMock())
    for name in (
        "display_temporal_usage_notice_async",
        "display_scale_threshold_notice_async",
        "display_performance_slow_query_notice_async",
        "display_first_run_notice_async",
    ):
        monkeypatch.setattr(memory_main, name, AsyncMock())


def make_sync_memory(results, reranker):
    memory = Memory.__new__(Memory)
    memory.api_version = "v1.1"
    memory.reranker = reranker
    memory._search_vector_store = MagicMock(return_value=list(results))
    return memory


def make_async_memory(results, reranker):
    memory = AsyncMemory.__new__(AsyncMemory)
    memory.api_version = "v1.1"
    memory.reranker = reranker
    memory._search_vector_store = AsyncMock(return_value=list(results))
    return memory


def retrieval(n):
    return [{"id": f"m{i}", "memory": f"doc{i}", "score": 1.0 - i / 100} for i in range(n)]


class TestSuccess:
    def test_success_reorders_and_adds_rerank_score(self):
        reranker = ScriptedReranker(scores=[0.2, 0.9, 0.5])
        memory = make_sync_memory(retrieval(3), reranker)

        result = Memory.search(memory, "q", filters={"user_id": "u1"}, rerank=True, top_k=3)

        assert [r["memory"] for r in result["results"]] == ["doc1", "doc2", "doc0"]
        assert result["results"][0]["rerank_score"] == 0.9
        assert result["results"][0]["score"] == 0.99  # vector score preserved
        assert "rerank" not in result  # success adds no degraded marker
        assert reranker.calls == [["doc0", "doc1", "doc2"]]

    def test_async_success_matches_sync(self):
        reranker = ScriptedReranker(scores=[0.2, 0.9, 0.5])
        memory = make_async_memory(retrieval(3), reranker)

        result = asyncio.run(AsyncMemory.search(memory, "q", filters={"user_id": "u1"}, rerank=True, top_k=3))

        assert [r["memory"] for r in result["results"]] == ["doc1", "doc2", "doc0"]


class TestFailure:
    def test_failure_returns_retrieval_results_and_marks_degraded(self):
        reranker = ScriptedReranker(error=RuntimeError("provider down"))
        memory = make_sync_memory(retrieval(4), reranker)

        result = Memory.search(memory, "q", filters={"user_id": "u1"}, rerank=True, top_k=2)

        # Retrieval results untouched: same order, same length (no top_k re-apply).
        assert [r["memory"] for r in result["results"]] == [f"doc{i}" for i in range(4)]
        assert result["rerank"]["status"] == "failed"
        assert result["rerank"]["degraded"] is True
        assert result["rerank"]["error_type"] == "RuntimeError"

    def test_async_failure_marks_degraded(self):
        reranker = ScriptedReranker(error=RuntimeError("provider down"))
        memory = make_async_memory(retrieval(3), reranker)

        result = asyncio.run(AsyncMemory.search(memory, "q", filters={"user_id": "u1"}, rerank=True))

        assert [r["memory"] for r in result["results"]] == ["doc0", "doc1", "doc2"]
        assert result["rerank"]["status"] == "failed"


class TestCancellation:
    def test_timeout_keeps_results_and_marks_cancelled(self):
        reranker = ScriptedReranker(scores=[0.9, 0.1])
        memory = make_sync_memory(retrieval(2), reranker)

        result = Memory.search(
            memory,
            "q",
            filters={"user_id": "u1"},
            rerank=True,
            rerank_timeout=0,
        )

        assert [r["memory"] for r in result["results"]] == ["doc0", "doc1"]
        assert result["rerank"]["status"] == "cancelled"
        assert result["rerank"]["degraded"] is True
        assert "error" not in result["rerank"]
        assert reranker.calls == []


class TestCompatibility:
    def test_no_reranker_configured_is_a_no_op(self):
        memory = make_sync_memory(retrieval(3), None)

        result = Memory.search(memory, "q", filters={"user_id": "u1"}, rerank=True)

        assert result == {"results": retrieval(3)}

    def test_rerank_false_leaves_results_untouched(self):
        reranker = ScriptedReranker(scores=[0.1, 0.2, 0.3])
        memory = make_sync_memory(retrieval(3), reranker)

        result = Memory.search(memory, "q", filters={"user_id": "u1"})

        assert result == {"results": retrieval(3)}
        assert reranker.calls == []

    def test_empty_candidates_skip_the_reranker(self):
        reranker = ScriptedReranker()
        memory = make_sync_memory([], reranker)

        result = Memory.search(memory, "q", filters={"user_id": "u1"}, rerank=True)

        assert result == {"results": []}
        assert reranker.calls == []

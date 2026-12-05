"""Contract tests for the unified reranker interface.

Covers the parts every provider inherits: input/output types, score
normalization, stable ordering, duplicate collapsing, cancellation, degradation
markers, checkpointed resume, and close semantics.
"""

import threading

import pytest

from mem0.reranker.base import (
    BaseReranker,
    CancellationToken,
    RerankClosedError,
    RerankInterrupted,
    RerankRequest,
    RerankStatus,
    normalize_rerank_scores,
)


class MockReranker(BaseReranker):
    """Reranker whose scoring behaviour is scripted by the test.

    ``script`` is a list of outcomes consumed per ``_score_documents`` call:
    a list of scores, an exception, or a callable returning either.
    """

    def __init__(self, script, config=None):
        self.config = config
        self.script = list(script)
        self.calls = []
        self.closed_resources = 0
        super().__init__()

    def _score_documents(self, query, documents, cancel_token=None):
        self.calls.append(list(documents))
        step = self.script.pop(0) if self.script else [0.5 for _ in documents]
        if callable(step):
            step = step(query, documents, cancel_token)
        if isinstance(step, BaseException):
            raise step
        return step

    def _close_resources(self):
        self.closed_resources += 1


def docs(n, **extra):
    return [{"memory": f"doc{i}", "score": 1.0 - i / 100, **extra} for i in range(n)]


class TestRequestValidation:
    def test_rejects_non_string_query(self):
        with pytest.raises(TypeError):
            RerankRequest(query=1, documents=[])  # type: ignore[arg-type]

    def test_rejects_string_documents(self):
        with pytest.raises(TypeError):
            RerankRequest(query="q", documents="abc")  # type: ignore[arg-type]

    def test_rejects_negative_top_k(self):
        with pytest.raises(ValueError):
            RerankRequest(query="q", documents=[], top_k=-1)

    def test_accepts_empty_candidates(self):
        assert RerankRequest(query="q", documents=[]).documents == []


class TestNormalization:
    def test_unit_scores_are_untouched(self):
        assert normalize_rerank_scores([0.1, 0.5, 1.0]) == [0.1, 0.5, 1.0]

    def test_percentages_are_scaled(self):
        assert normalize_rerank_scores([10.0, 50.0, 100.0]) == [0.1, 0.5, 1.0]

    def test_logits_use_sigmoid(self):
        out = normalize_rerank_scores([-3.0, 0.0, 4.0])
        assert out[1] == pytest.approx(0.5)
        assert out[0] < 0.05 < 0.9 < out[2]

    def test_raw_flag_forces_sigmoid_outside_unit_range(self):
        out = normalize_rerank_scores([2.0, 3.0], raw=True)
        assert out[0] == pytest.approx(0.880797, abs=1e-5)
        assert out[1] == pytest.approx(0.952574, abs=1e-5)

    def test_normalization_preserves_order(self):
        raw = [7.0, 2.0, 0.0, 0.9]
        out = normalize_rerank_scores(raw)
        assert sorted(range(len(raw)), key=raw.__getitem__) == sorted(range(len(out)), key=out.__getitem__)

    def test_non_finite_scores_are_rejected(self):
        with pytest.raises(ValueError):
            normalize_rerank_scores([0.4, float("nan")])
        with pytest.raises(ValueError):
            normalize_rerank_scores([0.4, float("inf")])

    def test_empty(self):
        assert normalize_rerank_scores([]) == []


class TestSuccessOutcome:
    def test_orders_by_score_and_retains_original_fields(self):
        reranker = MockReranker([[0.3, 0.9, 0.6]], config=type("C", (), {"top_k": None})())
        request = RerankRequest("q", docs(3))
        outcome = reranker.create_run(request).execute()

        assert outcome.status is RerankStatus.SUCCESS
        assert outcome.degraded is False
        assert [d["memory"] for d in outcome.documents] == ["doc1", "doc2", "doc0"]
        assert [d["rerank_score"] for d in outcome.documents] == [0.9, 0.6, 0.3]
        # Original vector score survives reranking.
        assert [d["score"] for d in outcome.documents] == [0.99, 0.98, 1.0]

    def test_top_k_limits_only_on_success(self):
        reranker = MockReranker([[0.3, 0.9, 0.6]])
        outcome = reranker.rerank_with_outcome("q", docs(3), top_k=2)
        assert len(outcome.documents) == 2
        assert [d["memory"] for d in outcome.documents] == ["doc1", "doc2"]

    def test_config_top_k_used_when_call_has_none(self):
        config = type("C", (), {"top_k": 1})()
        reranker = MockReranker([[0.3, 0.9]], config=config)
        outcome = reranker.rerank_with_outcome("q", docs(2))
        assert len(outcome.documents) == 1

    def test_equal_scores_keep_retrieval_order(self):
        reranker = MockReranker([[0.5, 0.5, 0.5]])
        outcome = reranker.rerank_with_outcome("q", docs(3))
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1", "doc2"]

    def test_does_not_mutate_caller_documents(self):
        reranker = MockReranker([[0.1]])
        documents = docs(1)
        reranker.rerank("q", documents)
        assert "rerank_score" not in documents[0]

    def test_empty_candidates_skip_the_provider(self):
        reranker = MockReranker([RuntimeError("must not be called")])
        outcome = reranker.rerank_with_outcome("q", [])
        assert outcome.status is RerankStatus.SUCCESS
        assert outcome.documents == []
        assert reranker.calls == []


class TestDedup:
    def test_duplicate_text_collapsed_keeping_first(self):
        duplicates = [
            {"memory": "same", "id": "a", "score": 0.9},
            {"memory": "same", "id": "b", "score": 0.8},
            {"memory": "other", "id": "c", "score": 0.7},
        ]
        reranker = MockReranker([lambda q, d, t: [0.4, 0.8]])
        outcome = reranker.rerank_with_outcome("q", duplicates)
        assert reranker.calls == [["same", "other"]]
        assert [d["id"] for d in outcome.documents] == ["c", "a"]

    def test_dedup_uses_id_when_texts_collide(self):
        documents = [
            {"memory": "text A", "id": "a"},
            {"memory": "text B", "id": "a"},
        ]
        reranker = MockReranker([[0.9]])
        outcome = reranker.rerank_with_outcome("q", documents)
        assert reranker.calls == [["text A"]]
        assert outcome.documents[0]["id"] == "a"


class TestFailure:
    def test_failure_keeps_retrieval_results_and_marks_degraded(self):
        reranker = MockReranker([RuntimeError("provider down")])
        documents = docs(4)
        outcome = reranker.rerank_with_outcome("q", documents, top_k=1)

        assert outcome.status is RerankStatus.FAILED
        assert outcome.degraded is True
        assert outcome.error is not None and "provider down" in str(outcome.error)
        # Every retrieved document comes back, original order, no top_k trim.
        assert [d["memory"] for d in outcome.documents] == [f"doc{i}" for i in range(4)]
        assert all(d["rerank_score"] == 0.0 for d in outcome.documents)
        assert all("rerank_score" not in d for d in documents)

    def test_partial_scores_are_not_discarded(self):
        # Provider stops after two of four documents and reports the rest missing.
        reranker = MockReranker([[0.9, 0.1, None, None]])
        outcome = reranker.rerank_with_outcome("q", docs(4))

        assert outcome.status is RerankStatus.SUCCESS
        assert outcome.degraded is True
        assert len(outcome.documents) == 4
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1", "doc2", "doc3"]

    def test_interrupted_run_resumes_only_pending_documents(self):
        reranker = MockReranker(
            [
                RerankInterrupted([0.9, 0.6], error=RuntimeError("429")),
                [0.2],
            ]
        )
        run = reranker.create_run(RerankRequest("q", docs(3)))
        first = run.execute()

        assert first.status is RerankStatus.FAILED
        assert reranker.calls == [["doc0", "doc1", "doc2"]]

        second = run.execute()
        assert second.status is RerankStatus.SUCCESS
        assert reranker.calls[1] == ["doc2"]
        assert [d["memory"] for d in second.documents] == ["doc0", "doc1", "doc2"]
        assert [d["rerank_score"] for d in second.documents] == [0.9, 0.6, 0.2]


class TestCancellation:
    def test_pre_cancelled_token_skips_the_provider(self):
        reranker = MockReranker([RuntimeError("must not be called")])
        token = CancellationToken()
        token.cancel()
        outcome = reranker.rerank_with_outcome("q", docs(2), cancel_token=token)

        assert outcome.status is RerankStatus.CANCELLED
        assert outcome.degraded is True
        assert reranker.calls == []
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1"]

    def test_cancel_mid_run_reports_cancelled(self):
        def score(query, documents, token):
            token.cancel()
            raise RerankInterrupted([], error=token.check or None)

        # Simulate a provider that observes the token after its first call.
        def provider_step(query, documents, token):
            raise RerankInterrupted([0.7], error=None, cancelled=True)

        reranker = MockReranker([provider_step])
        outcome = reranker.rerank_with_outcome("q", docs(3))

        assert outcome.status is RerankStatus.CANCELLED
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1", "doc2"]

    def test_timeout_is_a_cancellation(self):
        reranker = MockReranker([[0.9, 0.1]])
        outcome = reranker.rerank_with_outcome("q", docs(2), timeout=0)
        assert outcome.status is RerankStatus.CANCELLED

    def test_timeout_token_expires_before_the_call(self):
        token = CancellationToken(timeout=0)
        assert token.cancelled
        with pytest.raises(Exception):
            token.check()


class TestRecovery:
    def test_success_is_terminal_and_not_resubmitted(self):
        reranker = MockReranker([[0.8, 0.2]])
        run = reranker.create_run(RerankRequest("q", docs(2)))
        first = run.execute()
        second = run.execute()

        assert first.status is RerankStatus.SUCCESS
        assert second.status is RerankStatus.SUCCESS
        assert len(reranker.calls) == 1, "a successful run must not be resubmitted"

    def test_retry_failure_preserves_the_original_error(self):
        reranker = MockReranker(
            [
                RuntimeError("first failure"),
                RuntimeError("second failure"),
            ]
        )
        run = reranker.create_run(RerankRequest("q", docs(2)))
        first = run.execute()
        second = run.execute()

        assert run.error is not None
        assert "first failure" in str(run.error)
        assert "first failure" in str(first.error)
        assert "first failure" in str(second.error)

    def test_retry_after_cancellation_resumes(self):
        reranker = MockReranker([[0.9, 0.4]])
        run = reranker.create_run(RerankRequest("q", docs(2)))
        token = CancellationToken()
        token.cancel()
        first = run.execute(cancel_token=token)
        assert first.status is RerankStatus.CANCELLED
        assert reranker.calls == []

        second = run.execute()
        assert second.status is RerankStatus.SUCCESS
        assert len(reranker.calls) == 1

    def test_unrecoverable_run_keeps_original_error(self):
        reranker = MockReranker([RuntimeError("boom")])
        run = reranker.create_run(RerankRequest("q", docs(2)))
        run.execute()
        # Closing makes a resume impossible; the original error must survive.
        reranker.close()
        with pytest.raises(RerankClosedError) as excinfo:
            run.execute()
        assert "closed" in str(excinfo.value)
        # The failure that made recovery impossible is still reachable.
        assert excinfo.value.__cause__ is not None
        assert "boom" in str(excinfo.value.__cause__)


class TestClose:
    def test_close_is_idempotent(self):
        reranker = MockReranker([])
        reranker.close()
        reranker.close()
        assert reranker.closed_resources == 1

    def test_use_after_close_raises(self):
        reranker = MockReranker([], config=type("C", (), {"top_k": None})())
        reranker.close()
        with pytest.raises(RerankClosedError):
            reranker.rerank("q", docs(1))

    def test_context_manager_closes(self):
        with MockReranker([]) as reranker:
            assert not reranker.closed
        assert reranker.closed

    def test_close_does_not_accumulate_resources(self):
        for _ in range(3):
            reranker = MockReranker([])
            reranker.close()
            assert reranker.closed_resources == 1


class TestConcurrentUse:
    def test_run_serializes_execution(self):
        started = threading.Event()
        release = threading.Event()

        def slow(query, documents, token):
            started.set()
            release.wait(1.0)
            return [0.1]

        reranker = MockReranker([slow])
        run = reranker.create_run(RerankRequest("q", docs(1)))
        output = []
        thread = threading.Thread(target=lambda: output.append(run.execute()))
        thread.start()
        started.wait(1.0)
        release.set()
        thread.join(2.0)
        assert output and output[0].status is RerankStatus.SUCCESS

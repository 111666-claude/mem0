"""Provider-level contract tests.

Providers share the pipeline in ``mem0.reranker.base``; these pin the parts each
provider contributes (score extraction and validation) so a hosted API that
returns a different score range, an unsorted list, or a partial answer behaves
the same as any other provider.
"""

from unittest.mock import MagicMock

import pytest

from mem0.configs.rerankers.cohere import CohereRerankerConfig
from mem0.configs.rerankers.zero_entropy import ZeroEntropyRerankerConfig
from mem0.reranker.base import CancellationToken, RerankStatus


def _docs(n, **extra):
    return [{"memory": f"doc{i}", "id": f"m{i}", **extra} for i in range(n)]


def _cohere_result(index, score):
    return MagicMock(index=index, relevance_score=score)


def _zero_result(index, score):
    return MagicMock(index=index, relevance_score=score)


class TestCohereContract:
    def test_percentage_scores_are_normalized_before_ranking(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.return_value = MagicMock(results=[_cohere_result(0, 20.0), _cohere_result(1, 90.0)])
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert outcome.status is RerankStatus.SUCCESS
        assert [d["memory"] for d in outcome.documents] == ["doc1", "doc0"]
        assert outcome.documents[0]["rerank_score"] == pytest.approx(0.9)

    def test_unsorted_results_are_sorted_stably(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.return_value = MagicMock(
            results=[_cohere_result(2, 0.2), _cohere_result(0, 0.9), _cohere_result(1, 0.2)]
        )
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(3))

        # doc0 first; doc1/doc2 tie at 0.2 and keep retrieval order.
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1", "doc2"]

    def test_partial_answer_keeps_unscored_documents_and_marks_degraded(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.return_value = MagicMock(results=[_cohere_result(1, 0.8)])
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(3), top_k=1)

        assert outcome.status is RerankStatus.SUCCESS
        assert outcome.degraded is True
        # The top_k still trims the success list, but no document was lost from
        # the outcome's score map.
        assert outcome.scores == {0: 0.0, 1: 0.8, 2: 0.0}

    def test_out_of_range_index_is_rejected_as_a_failure(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.return_value = MagicMock(results=[_cohere_result(9, 0.9)])
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(3))

        assert outcome.status is RerankStatus.FAILED
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1", "doc2"]

    def test_duplicate_index_is_rejected_as_a_failure(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.return_value = MagicMock(results=[_cohere_result(0, 0.9), _cohere_result(0, 0.5)])
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert outcome.status is RerankStatus.FAILED

    def test_requests_scores_for_every_candidate(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.return_value = MagicMock(results=[])
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        reranker.rerank("q", _docs(3), top_k=1)

        assert fake_client.rerank.call_args.kwargs["top_n"] == 3

    def test_pre_cancelled_token_skips_the_api(self, mock_cohere):
        module, fake_client = mock_cohere
        token = CancellationToken()
        token.cancel()
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(2), cancel_token=token)

        assert outcome.status is RerankStatus.CANCELLED
        fake_client.rerank.assert_not_called()

    def test_close_releases_the_client_once(self, mock_cohere):
        module, fake_client = mock_cohere
        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))
        reranker.close()
        reranker.close()

        fake_client.close.assert_called_once()
        assert reranker.client is None


class TestZeroEntropyContract:
    def test_percentage_scores_are_normalized(self, mock_zero_entropy):
        module, fake_client = mock_zero_entropy
        fake_client.models.rerank.return_value = MagicMock(results=[_zero_result(0, 30.0), _zero_result(1, 80.0)])
        reranker = module.ZeroEntropyReranker(ZeroEntropyRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert [d["memory"] for d in outcome.documents] == ["doc1", "doc0"]
        assert outcome.documents[0]["rerank_score"] == pytest.approx(0.8)

    def test_partial_answer_keeps_all_documents(self, mock_zero_entropy):
        module, fake_client = mock_zero_entropy
        fake_client.models.rerank.return_value = MagicMock(results=[_zero_result(0, 0.6)])
        reranker = module.ZeroEntropyReranker(ZeroEntropyRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(3))

        assert outcome.degraded is True
        assert len(outcome.documents) == 3

    def test_negative_scores_are_sigmoid_normalized(self, mock_zero_entropy):
        module, fake_client = mock_zero_entropy
        fake_client.models.rerank.return_value = MagicMock(results=[_zero_result(0, -2.0), _zero_result(1, 4.0)])
        reranker = module.ZeroEntropyReranker(ZeroEntropyRerankerConfig(api_key="test-key"))

        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert [d["memory"] for d in outcome.documents] == ["doc1", "doc0"]
        for doc in outcome.documents:
            assert 0.0 <= doc["rerank_score"] <= 1.0

"""A failed reranker must keep the retrieval results intact.

The fallback used to re-apply the per-call/config ``top_k`` and could therefore
return a shorter list than retrieval produced. A degraded rerank must instead
return every retrieved document, in its original order, with a neutral score.
"""

from mem0.configs.rerankers.cohere import CohereRerankerConfig
from mem0.configs.rerankers.zero_entropy import ZeroEntropyRerankerConfig


def _docs(n):
    return [{"memory": f"doc{i}"} for i in range(n)]


class TestCohereFallbackKeepsRetrievalSet:
    def test_fallback_ignores_config_top_k(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.side_effect = RuntimeError("API error")

        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key", top_k=2))
        result = reranker.rerank("query", _docs(5))

        assert [doc["memory"] for doc in result] == [f"doc{i}" for i in range(5)]

    def test_fallback_ignores_per_call_top_k(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.side_effect = RuntimeError("API error")

        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key", top_k=4))
        result = reranker.rerank("query", _docs(5), top_k=1)

        assert [doc["memory"] for doc in result] == [f"doc{i}" for i in range(5)]

    def test_fallback_returns_all_when_no_top_k(self, mock_cohere):
        module, fake_client = mock_cohere
        fake_client.rerank.side_effect = RuntimeError("API error")

        reranker = module.CohereReranker(CohereRerankerConfig(api_key="test-key"))
        result = reranker.rerank("query", _docs(5))

        assert len(result) == 5


class TestZeroEntropyFallbackKeepsRetrievalSet:
    def test_fallback_ignores_config_top_k(self, mock_zero_entropy):
        module, fake_client = mock_zero_entropy
        fake_client.models.rerank.side_effect = RuntimeError("API error")

        reranker = module.ZeroEntropyReranker(ZeroEntropyRerankerConfig(api_key="test-key", top_k=2))
        result = reranker.rerank("query", _docs(5))

        assert [doc["memory"] for doc in result] == [f"doc{i}" for i in range(5)]

    def test_fallback_ignores_per_call_top_k(self, mock_zero_entropy):
        module, fake_client = mock_zero_entropy
        fake_client.models.rerank.side_effect = RuntimeError("API error")

        reranker = module.ZeroEntropyReranker(ZeroEntropyRerankerConfig(api_key="test-key", top_k=4))
        result = reranker.rerank("query", _docs(5), top_k=1)

        assert [doc["memory"] for doc in result] == [f"doc{i}" for i in range(5)]

    def test_fallback_returns_all_when_no_top_k(self, mock_zero_entropy):
        module, fake_client = mock_zero_entropy
        fake_client.models.rerank.side_effect = RuntimeError("API error")

        reranker = module.ZeroEntropyReranker(ZeroEntropyRerankerConfig(api_key="test-key"))
        result = reranker.rerank("query", _docs(5))

        assert len(result) == 5

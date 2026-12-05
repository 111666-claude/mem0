"""Contract tests for local cross-encoder rerankers.

The model layer is mocked: these pin how HuggingFace / SentenceTransformer
adapt their logits into the shared pipeline (normalization, batching,
cancellation, raw-logit opt-out) and that ``close`` releases the model.
"""

from unittest.mock import MagicMock, patch

import pytest

from mem0.configs.rerankers.huggingface import HuggingFaceRerankerConfig
from mem0.configs.rerankers.sentence_transformer import (
    SentenceTransformerRerankerConfig,
)
from mem0.reranker.base import CancellationToken, RerankStatus


def _docs(n):
    return [{"memory": f"doc{i}"} for i in range(n)]


class _Batch(dict):
    """Stand-in for a tokenizer output: mapping that supports ``.to(device)``."""

    def to(self, device):
        return self


class _Context:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def _make_hf_reranker(logits_by_batch, batch_size=2):
    """Build a HuggingFaceReranker whose model returns scripted logits.

    ``logits_by_batch`` is a list of lists, one per tokenizer call.
    """
    tokenizer = MagicMock(return_value=_Batch())
    scripted = []

    def model_forward(**kwargs):
        next_logits = logits_by_batch[len(scripted)]
        scripted.append(next_logits)
        outputs = MagicMock()
        import numpy as np

        outputs.logits.squeeze.return_value.cpu.return_value.numpy.return_value = np.array(next_logits, dtype=float)
        return outputs

    model = MagicMock(side_effect=model_forward)
    model.eval.return_value = None

    with (
        patch("mem0.reranker.huggingface_reranker.AutoTokenizer") as tokenizer_cls,
        patch("mem0.reranker.huggingface_reranker.AutoModelForSequenceClassification") as model_cls,
        patch(
            "mem0.reranker.huggingface_reranker.HuggingFaceReranker._torch_ctx",
            _Context,
        ),
    ):
        tokenizer_cls.from_pretrained.return_value = tokenizer
        model_cls.from_pretrained.return_value = model
        config = HuggingFaceRerankerConfig(batch_size=batch_size, max_length=64)
        reranker = __import__(
            "mem0.reranker.huggingface_reranker", fromlist=["HuggingFaceReranker"]
        ).HuggingFaceReranker(config)
        reranker.tokenizer = tokenizer
        reranker.model = model
    return reranker, scripted


class TestHuggingFaceContract:
    def test_logits_are_sigmoid_normalized_and_sorted(self):
        # batch_size=1 -> one logit per forward pass, four documents -> four passes.
        reranker, _ = _make_hf_reranker([[0.0], [2.0]], batch_size=1)
        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert outcome.status is RerankStatus.SUCCESS
        assert [d["memory"] for d in outcome.documents] == ["doc1", "doc0"]
        assert outcome.documents[0]["rerank_score"] == pytest.approx(0.880797, abs=1e-5)
        assert outcome.documents[1]["rerank_score"] == pytest.approx(0.5)

    def test_batches_continue_after_first_batch(self):
        # batch_size=2 -> two tokenizer/model calls for four docs.
        reranker, _ = _make_hf_reranker([[0.1, 0.2], [0.3, 0.4]], batch_size=2)
        outcome = reranker.rerank_with_outcome("q", _docs(4))
        assert len(outcome.documents) == 4

    def test_normalize_false_surfaces_raw_logits(self):
        reranker, _ = _make_hf_reranker([[2.0]])
        reranker.config.normalize = False
        outcome = reranker.rerank_with_outcome("q", _docs(1))
        assert outcome.documents[0]["rerank_score"] == 2.0

    def test_cancellation_between_batches_stops_the_forward_pass(self):
        token = CancellationToken()
        token.cancel()
        reranker, scripted = _make_hf_reranker([[0.1], [0.2]])
        outcome = reranker.rerank_with_outcome("q", _docs(2), cancel_token=token)

        assert outcome.status is RerankStatus.CANCELLED
        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1"]
        assert scripted == []

    def test_close_releases_model_and_tokenizer(self):
        reranker, _ = _make_hf_reranker([[0.1]])
        reranker.close()
        assert reranker.model is None
        assert reranker.tokenizer is None


class TestSentenceTransformerContract:
    def _build(self, scores):
        import numpy as np

        model = MagicMock()
        model.predict.return_value = np.asarray(scores, dtype=float)
        with (
            patch(
                "mem0.reranker.sentence_transformer_reranker.CrossEncoder",
                create=True,
            ) as encoder_cls,
            patch(
                "mem0.reranker.sentence_transformer_reranker.SENTENCE_TRANSFORMERS_AVAILABLE",
                True,
            ),
        ):
            encoder_cls.return_value = model
            reranker = __import__(
                "mem0.reranker.sentence_transformer_reranker",
                fromlist=["SentenceTransformerReranker"],
            ).SentenceTransformerReranker(SentenceTransformerRerankerConfig())
            reranker.model = model
        return reranker

    def test_logits_are_normalized_via_sigmoid(self):
        reranker = self._build([3.0, -1.0])
        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert [d["memory"] for d in outcome.documents] == ["doc0", "doc1"]
        assert 0.0 <= outcome.documents[0]["rerank_score"] <= 1.0
        assert outcome.documents[0]["rerank_score"] > outcome.documents[1]["rerank_score"]

    def test_pre_cancelled_token_skips_predict(self):
        token = CancellationToken()
        token.cancel()
        reranker = self._build([0.5, 0.5])
        outcome = reranker.rerank_with_outcome("q", _docs(2), cancel_token=token)

        assert outcome.status is RerankStatus.CANCELLED
        reranker.model.predict.assert_not_called()

    def test_predict_failure_keeps_retrieval_results(self):
        reranker = self._build([0.5])
        reranker.model.predict.side_effect = RuntimeError("predict error")
        outcome = reranker.rerank_with_outcome("q", _docs(2))

        assert outcome.status is RerankStatus.FAILED
        assert len(outcome.documents) == 2

    def test_close_releases_model(self):
        reranker = self._build([0.5])
        reranker.close()
        assert reranker.model is None

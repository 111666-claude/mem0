import logging
import os
from typing import List, Optional

from mem0.reranker.base import BaseReranker, CancellationToken, RerankScores

try:
    from zeroentropy import ZeroEntropy

    ZERO_ENTROPY_AVAILABLE = True
except ImportError:
    ZERO_ENTROPY_AVAILABLE = False

logger = logging.getLogger(__name__)


class ZeroEntropyReranker(BaseReranker):
    """Zero Entropy-based reranker implementation."""

    def __init__(self, config):
        """
        Initialize Zero Entropy reranker.

        Args:
            config: ZeroEntropyRerankerConfig object with configuration parameters
        """
        if not ZERO_ENTROPY_AVAILABLE:
            raise ImportError(
                "zeroentropy package is required for ZeroEntropyReranker. Install with: pip install zeroentropy"
            )

        self.config = config
        self.api_key = config.api_key or os.getenv("ZERO_ENTROPY_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Zero Entropy API key is required. "
                "Set ZERO_ENTROPY_API_KEY environment variable or pass api_key in config."
            )

        self.model = config.model or "zerank-1"
        self.client = ZeroEntropy(api_key=self.api_key)
        super().__init__()

    def _score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> RerankScores:
        """Call Zero Entropy's rerank endpoint once for the whole candidate set.

        The API may return scores for only a subset of the documents (or in a
        non-sorted order); unanswered documents are reported as ``None`` so the
        shared pipeline keeps them rather than dropping them.
        """
        if cancel_token is not None:
            cancel_token.check()

        response = self.client.models.rerank(
            model=self.model,
            query=query,
            documents=documents,
        )

        if cancel_token is not None:
            cancel_token.check()

        scores: List[Optional[float]] = [None] * len(documents)
        for result in response.results:
            index = result.index
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(documents):
                raise ValueError(f"Zero Entropy returned an out-of-range document index: {index!r}")
            if scores[index] is not None:
                raise ValueError(f"Zero Entropy returned document index {index} more than once")
            scores[index] = result.relevance_score

        degraded = any(score is None for score in scores)
        return RerankScores(scores=scores, degraded=degraded)

    def _close_resources(self) -> None:
        client = getattr(self, "client", None)
        close = getattr(client, "close", None)
        if callable(close):
            close()
        self.client = None

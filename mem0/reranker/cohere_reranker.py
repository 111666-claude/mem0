import logging
import os
from typing import List, Optional

from mem0.reranker.base import BaseReranker, CancellationToken, RerankScores

try:
    import cohere

    COHERE_AVAILABLE = True
except ImportError:
    COHERE_AVAILABLE = False

logger = logging.getLogger(__name__)


class CohereReranker(BaseReranker):
    """Cohere-based reranker implementation."""

    def __init__(self, config):
        """
        Initialize Cohere reranker.

        Args:
            config: CohereRerankerConfig object with configuration parameters
        """
        if not COHERE_AVAILABLE:
            raise ImportError("cohere package is required for CohereReranker. Install with: pip install cohere")

        self.config = config
        self.api_key = config.api_key or os.getenv("COHERE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Cohere API key is required. Set COHERE_API_KEY environment variable or pass api_key in config."
            )

        self.model = config.model
        self.client = cohere.Client(self.api_key)
        super().__init__()

    def _score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> RerankScores:
        """Call Cohere's rerank endpoint once for the whole candidate set.

        Cohere returns an index -> relevance_score list and may answer for only
        a subset of the documents when ``top_n`` is smaller than the candidate
        count. Unanswered documents are reported as ``None`` so the shared
        pipeline keeps them (neutral score, degraded outcome) instead of
        silently dropping them.
        """
        if cancel_token is not None:
            cancel_token.check()

        response = self.client.rerank(
            model=self.model,
            query=query,
            documents=documents,
            # Ask for a score for every candidate; top_k/top_n is applied by the
            # shared pipeline after scores are normalized. A caller-supplied
            # top_k used to be forwarded here, which made the API answer for a
            # shorter list.
            top_n=len(documents),
            return_documents=self.config.return_documents,
            max_chunks_per_doc=self.config.max_chunks_per_doc,
        )

        if cancel_token is not None:
            cancel_token.check()

        scores: List[Optional[float]] = [None] * len(documents)
        for result in response.results:
            index = result.index
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(documents):
                raise ValueError(f"Cohere returned an out-of-range document index: {index!r}")
            if scores[index] is not None:
                raise ValueError(f"Cohere returned document index {index} more than once")
            scores[index] = result.relevance_score

        degraded = any(score is None for score in scores)
        return RerankScores(scores=scores, degraded=degraded)

    def _close_resources(self) -> None:
        client = getattr(self, "client", None)
        close = getattr(client, "close", None)
        if callable(close):
            close()
        self.client = None

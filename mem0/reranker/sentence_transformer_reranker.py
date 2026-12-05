import logging
from typing import Dict, List, Optional, Union

import numpy as np

from mem0.configs.rerankers.base import BaseRerankerConfig
from mem0.configs.rerankers.sentence_transformer import (
    SentenceTransformerRerankerConfig,
)
from mem0.reranker.base import BaseReranker, CancellationToken, RerankScores

try:
    from sentence_transformers import CrossEncoder

    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


class SentenceTransformerReranker(BaseReranker):
    """Sentence Transformer based reranker implementation."""

    def __init__(self, config: Union[BaseRerankerConfig, SentenceTransformerRerankerConfig, Dict]):
        """
        Initialize Sentence Transformer reranker.

        Args:
            config: Configuration object with reranker parameters
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers package is required for SentenceTransformerReranker. Install with: pip install sentence-transformers"
            )

        # Convert to SentenceTransformerRerankerConfig if needed
        if isinstance(config, dict):
            config = SentenceTransformerRerankerConfig(**config)
        elif isinstance(config, BaseRerankerConfig) and not isinstance(config, SentenceTransformerRerankerConfig):
            # Convert BaseRerankerConfig to SentenceTransformerRerankerConfig with defaults
            config = SentenceTransformerRerankerConfig(
                provider=getattr(config, "provider", "sentence_transformer"),
                model=getattr(config, "model", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
                api_key=getattr(config, "api_key", None),
                top_k=getattr(config, "top_k", None),
                device=None,  # Will auto-detect
                batch_size=32,  # Default
                show_progress_bar=False,  # Default
            )

        self.config = config
        self.model = CrossEncoder(self.config.model, device=self.config.device)
        super().__init__()

    def _score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> RerankScores:
        """Score documents with the cross-encoder.

        ``CrossEncoder.predict`` batches internally; cancellation is honoured
        before the call. Raw logits are reported as ``raw`` so the shared
        pipeline normalizes them.
        """
        if cancel_token is not None:
            cancel_token.check()

        # Create query-document pairs
        pairs = [[query, doc_text] for doc_text in documents]

        scores = self.model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=self.config.show_progress_bar,
        )
        if isinstance(scores, np.ndarray):
            scores = scores.tolist()

        if cancel_token is not None:
            cancel_token.check()

        return RerankScores(scores=[float(score) for score in scores], raw=True)

    def _close_resources(self) -> None:
        self.model = None

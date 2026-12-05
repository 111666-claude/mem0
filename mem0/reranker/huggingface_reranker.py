import logging
from typing import Dict, List, Optional, Union

import numpy as np

from mem0.configs.rerankers.base import BaseRerankerConfig
from mem0.configs.rerankers.huggingface import HuggingFaceRerankerConfig
from mem0.reranker.base import BaseReranker, CancellationToken, RerankScores

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

logger = logging.getLogger(__name__)


class HuggingFaceReranker(BaseReranker):
    """HuggingFace Transformers based reranker implementation."""

    def __init__(self, config: Union[BaseRerankerConfig, HuggingFaceRerankerConfig, Dict]):
        """
        Initialize HuggingFace reranker.

        Args:
            config: Configuration object with reranker parameters
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers package is required for HuggingFaceReranker. Install with: pip install transformers torch"
            )

        # Convert to HuggingFaceRerankerConfig if needed
        if isinstance(config, dict):
            config = HuggingFaceRerankerConfig(**config)
        elif isinstance(config, BaseRerankerConfig) and not isinstance(config, HuggingFaceRerankerConfig):
            # Convert BaseRerankerConfig to HuggingFaceRerankerConfig with defaults
            config = HuggingFaceRerankerConfig(
                provider=getattr(config, "provider", "huggingface"),
                model=getattr(config, "model", "BAAI/bge-reranker-base"),
                api_key=getattr(config, "api_key", None),
                top_k=getattr(config, "top_k", None),
                device=None,  # Will auto-detect
                batch_size=32,  # Default
                max_length=512,  # Default
                normalize=True,  # Default
            )

        self.config = config

        # Set device
        if self.config.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.config.device

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.config.model)
        self.model.to(self.device)
        self.model.eval()
        super().__init__()

    @staticmethod
    def _torch_ctx():
        """Inference-mode context; no_grad is meaningless without autograd."""
        return torch.no_grad()

    @staticmethod
    def _normalize_scores(scores: List[float]) -> List[float]:
        """Map raw cross-encoder logits into the [0, 1] range via a sigmoid.

        Cross-encoder rerankers (e.g. ``BAAI/bge-reranker-*``) emit unbounded
        logits; the documented way to obtain an interpretable [0, 1] relevance
        score is a per-document sigmoid (``1 / (1 + e^-x)``), which preserves the
        ranking order.

        This replaces the previous min-max scaling, which produced *set-relative*
        scores: the lowest-ranked document was always forced to 0.0, and a single
        document (or any set of tied scores) collapsed to 0.0 — wrongly reporting
        a result as completely irrelevant. Sigmoid scores each document on its own
        merit, so those cases are handled naturally.
        """
        if not scores:
            return []
        arr = np.asarray(scores, dtype=float)
        return (1.0 / (1.0 + np.exp(-arr))).tolist()

    def _score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> RerankScores:
        """Score documents with the cross-encoder, batching and checkpointing.

        Logits are reported as ``raw`` so the shared pipeline normalizes them
        (or, when ``normalize=False``, surfaces them as-is). Cancellation is
        honoured between batches.
        """
        scores: List[Optional[float]] = []

        # Process documents in batches
        for i in range(0, len(documents), self.config.batch_size):
            if cancel_token is not None:
                cancel_token.check()
            batch_docs = documents[i : i + self.config.batch_size]
            batch_pairs = [[query, doc] for doc in batch_docs]

            # Tokenize batch
            inputs = self.tokenizer(
                batch_pairs,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            ).to(self.device)

            # Get scores
            with self._torch_ctx():
                outputs = self.model(**inputs)
                batch_scores = outputs.logits.squeeze(-1).cpu().numpy()

                # Handle single item case
                if batch_scores.ndim == 0:
                    batch_scores = [float(batch_scores)]
                else:
                    batch_scores = batch_scores.tolist()

            scores.extend(float(score) for score in batch_scores)

        return RerankScores(scores=scores, raw=True, normalize=self.config.normalize)

    def _close_resources(self) -> None:
        # Drop the model/tokenizer references so a closed reranker cannot be
        # reused and repeated construction does not accumulate them.
        self.model = None
        self.tokenizer = None

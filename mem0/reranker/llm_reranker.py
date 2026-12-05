import logging
import re
from typing import Dict, List, Optional, Union

from mem0.configs.rerankers.base import BaseRerankerConfig
from mem0.configs.rerankers.llm import LLMRerankerConfig
from mem0.reranker.base import BaseReranker, CancellationToken, RerankInterrupted
from mem0.utils.factory import LlmFactory

logger = logging.getLogger(__name__)


class LLMReranker(BaseReranker):
    """LLM-based reranker implementation."""

    def __init__(self, config: Union[BaseRerankerConfig, LLMRerankerConfig, Dict]):
        """
        Initialize LLM reranker.

        Args:
            config: Configuration object with reranker parameters
        """
        # Convert to LLMRerankerConfig if needed
        if isinstance(config, dict):
            config = LLMRerankerConfig(**config)
        elif isinstance(config, BaseRerankerConfig) and not isinstance(config, LLMRerankerConfig):
            # Convert BaseRerankerConfig to LLMRerankerConfig with defaults
            config = LLMRerankerConfig(
                provider=getattr(config, "provider", "openai"),
                model=getattr(config, "model", "gpt-5-mini"),
                api_key=getattr(config, "api_key", None),
                top_k=getattr(config, "top_k", None),
                temperature=0.0,  # Default for reranking
                max_tokens=100,  # Default for reranking
            )

        self.config = config

        # If a nested ``llm`` dict is provided (e.g. for non-OpenAI providers
        # like Ollama that need provider-specific fields such as
        # ``ollama_base_url``), use it to configure the LLM factory.
        if self.config.llm:
            nested = self.config.llm
            llm_provider = nested.get("provider", self.config.provider)
            llm_config: dict = dict(nested.get("config") or {})
            llm_config.setdefault("model", self.config.model)
            llm_config.setdefault("temperature", self.config.temperature)
            llm_config.setdefault("max_tokens", self.config.max_tokens)
            if self.config.api_key:
                llm_config.setdefault("api_key", self.config.api_key)
        else:
            llm_provider = self.config.provider
            llm_config = {
                "model": self.config.model,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
            }
            if self.config.api_key:
                llm_config["api_key"] = self.config.api_key

        # Initialize LLM using the factory
        self.llm = LlmFactory.create(llm_provider, llm_config)
        super().__init__()

        # Honor custom scoring_prompt from config if provided
        custom_prompt = getattr(self.config, "scoring_prompt", None)
        if custom_prompt:
            import warnings

            warnings.warn(
                "LLMRerankerConfig.scoring_prompt is deprecated and will be removed in a future version. "
                "The prompt is now used as the system message.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._system_prompt = custom_prompt
        else:
            self._system_prompt = self._SYSTEM_PROMPT

    _SYSTEM_PROMPT = (
        "You are a relevance scoring assistant. "
        "Given a query and a document, score how relevant the document is to the query.\n\n"
        "Score the relevance on a scale from 0.0 to 1.0, where:\n"
        "- 1.0 = Perfectly relevant and directly answers the query\n"
        "- 0.8-0.9 = Highly relevant with good information\n"
        "- 0.6-0.7 = Moderately relevant with some useful information\n"
        "- 0.4-0.5 = Slightly relevant with limited useful information\n"
        "- 0.0-0.3 = Not relevant or no useful information\n\n"
        "Respond with only a single numerical score between 0.0 and 1.0. "
        "Do not include any explanation or additional text."
    )

    # Maximum character length for query and document inputs to prevent prompt flooding.
    _MAX_INPUT_LEN = 4000

    def _extract_score(self, response_text: str) -> float:
        """Extract numerical score from LLM response."""
        # Prefer a decimal, fall back to an integer, then clamp: out-of-range outputs
        # like "2.0"/"5" become 1.0 instead of being mis-parsed into a stray 0/1 digit.
        matches = re.findall(r"-?\d+\.\d+", response_text) or re.findall(r"-?\d+", response_text)

        if matches:
            score = float(matches[0])
            return min(max(score, 0.0), 1.0)  # Clamp between 0.0 and 1.0

        # Fallback: return 0.5 if no valid score found
        return 0.5

    def _score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> List[Optional[float]]:
        """Score each document with one LLM call, checkpointing completed calls.

        A per-document failure stops the loop: the documents already scored are
        handed back via :class:`RerankInterrupted`, so a resumed run only pays
        for the remaining ones and the whole result is not discarded.
        """
        scores: List[Optional[float]] = []
        for doc_text in documents:
            if cancel_token is not None:
                cancel_token.check()
            # Truncate inputs to prevent prompt flooding, then send as separate
            # system/user messages so instructions cannot be overridden by user data.
            safe_query = query[: self._MAX_INPUT_LEN]
            safe_doc = doc_text[: self._MAX_INPUT_LEN]
            user_message = f"Query: {safe_query}\n\nDocument: {safe_doc}"

            try:
                response = self.llm.generate_response(
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": user_message},
                    ]
                )
            except Exception as e:
                # Stop here so earlier scores are not thrown away, but report it
                # as a failed rerank: the caller gets the retrieval results back.
                raise RerankInterrupted(scores, error=e) from e
            scores.append(self._extract_score(response))
        return scores

    def _close_resources(self) -> None:
        # Provider LLMs own HTTP clients; release them if they expose a close
        # hook so repeated reranker construction does not accumulate clients.
        llm = getattr(self, "llm", None)
        close = getattr(llm, "close", None)
        if callable(close):
            close()
        self.llm = None

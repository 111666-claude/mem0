"""Shared reranker contract: unified request/outcome, cancellation, scoring pipeline.

Every provider implements :meth:`BaseReranker._score_documents` and inherits the
rest of the pipeline from here. Keeping normalization, deduplication, stable
ordering, fallback, cancellation and recovery in one place is what makes
providers interchangeable: a hosted API that answers with a partial or
differently scaled score list cannot change the caller's retrieval set.

Terminal outcomes
-----------------
* ``SUCCESS``   - the reranker scored the candidates; results are reordered.
  When a provider could not score every document the outcome is additionally
  marked ``degraded`` and the missing documents keep a neutral score.
* ``FAILED``    - the reranker could not score them; the retrieval results are
  returned untouched and the outcome is marked ``degraded``.
* ``CANCELLED`` - the caller (or a timeout) cancelled the call; the retrieval
  results are returned untouched.

A :class:`RerankRun` may be executed more than once. Scores confirmed before a
failure or cancellation are checkpointed, so a resume only scores the pending
documents. A run that reached ``SUCCESS`` is terminal: executing it again does
not call the provider.
"""

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)


class RerankStatus(str, Enum):
    """Terminal state of a rerank call."""

    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RerankCancelled(Exception):
    """Raised when a cancellation token fires."""


class RerankInterrupted(Exception):
    """Raised by a provider that stopped after confirming some documents.

    ``completed_scores`` is positional over the documents handed to
    :meth:`BaseReranker._score_documents`; entries that were already obtained
    are checkpointed so a resume does not repeat that work.
    """

    def __init__(
        self,
        completed_scores: Sequence[Optional[float]] = (),
        error: Optional[BaseException] = None,
        cancelled: bool = False,
        raw: bool = False,
    ):
        self.completed_scores = list(completed_scores)
        self.error = error
        self.raw = raw
        self.cancelled = cancelled or isinstance(error, RerankCancelled)
        super().__init__(str(error) if error is not None else "rerank interrupted")


class RerankClosedError(RuntimeError):
    """Raised when a reranker is used after :meth:`BaseReranker.close`."""


@dataclass(frozen=True)
class RerankRequest:
    """Unified reranker input.

    ``documents`` keeps the retrieval result dicts unchanged; providers extract
    text with :func:`document_text`. ``top_k`` is per-call and overrides the
    provider config when set.
    """

    query: str
    documents: Sequence[Dict[str, Any]]
    top_k: Optional[int] = None

    def __post_init__(self):
        if not isinstance(self.query, str):
            raise TypeError("RerankRequest.query must be a string")
        if isinstance(self.documents, (str, bytes)) or not isinstance(self.documents, Sequence):
            raise TypeError("RerankRequest.documents must be a sequence of documents")
        if self.top_k is not None:
            if not isinstance(self.top_k, int) or isinstance(self.top_k, bool):
                raise TypeError("RerankRequest.top_k must be an integer or None")
            if self.top_k < 0:
                raise ValueError("RerankRequest.top_k must be >= 0")


@dataclass
class RerankScores:
    """Provider scoring result.

    ``scores`` is positional over the documents handed to
    :meth:`BaseReranker._score_documents`. ``None`` means "not scored" (for
    example an API answered for a subset of documents) and is treated as a
    neutral score while marking the outcome degraded.

    ``raw=True`` means the numbers are unbounded (typically cross-encoder
    logits) and must be normalized before ordering. ``normalize=False`` opts out
    of normalization entirely (the retired ``normalize=False`` config path) but
    still validates that the numbers are finite. ``degraded=True`` means the
    provider itself knows the result is partial or otherwise lower fidelity.
    """

    scores: List[Optional[float]]
    raw: bool = False
    normalize: bool = True
    degraded: bool = False


class RerankScoresMismatchError(ValueError):
    """A provider answered with scores that do not line up with the documents."""


@dataclass
class RerankOutcome:
    """Unified reranker output.

    ``documents`` is always the list returned to callers today, so legacy
    consumers can keep reading ``doc["rerank_score"]``. On non-success it holds
    the retrieval results in their original order (copies stamped with a
    neutral ``0.0`` score), never a shortened or reordered subset.

    ``scores`` exposes the normalized checkpoint by document index and
    ``error`` keeps the first failure so a retry that fails again never
    replaces the original error.
    """

    status: RerankStatus
    documents: List[Dict[str, Any]]
    degraded: bool = False
    error: Optional[BaseException] = None
    scores: Dict[int, float] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status is RerankStatus.SUCCESS

    @property
    def cancelled(self) -> bool:
        return self.status is RerankStatus.CANCELLED

    @property
    def failed(self) -> bool:
        return self.status is RerankStatus.FAILED

    def __bool__(self) -> bool:
        return self.succeeded


class CancellationToken:
    """Cooperative cancellation for rerank calls.

    Providers check the token at document/batch boundaries, so a token that is
    already cancelled prevents any provider call, and one cancelled mid-run
    stops the remaining scoring. ``timeout`` adds a deadline in seconds.

    Cancellation is cooperative: a single blocking provider SDK call cannot be
    preempted from here and is allowed to finish, but its result is discarded if
    the token fired while it was in flight.
    """

    def __init__(self, timeout: Optional[float] = None):
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise TypeError("CancellationToken.timeout must be a number or None")
            if timeout < 0:
                raise ValueError("CancellationToken.timeout must be >= 0")
        self._event = threading.Event()
        self._timeout = timeout
        self._deadline = time.monotonic() + timeout if timeout is not None else None

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set() or self.timed_out

    def is_cancelled(self) -> bool:
        return self.cancelled

    @property
    def timed_out(self) -> bool:
        return self._deadline is not None and time.monotonic() >= self._deadline

    @property
    def remaining(self) -> Optional[float]:
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    def check(self) -> None:
        """Raise :class:`RerankCancelled` if cancellation or the deadline fired."""
        if self._event.is_set():
            raise RerankCancelled("rerank call was cancelled")
        if self.timed_out:
            raise RerankCancelled("rerank call timed out")


def document_text(doc: Any) -> str:
    """Extract the text a reranker scores from a retrieval result dict."""
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        if "memory" in doc:
            return str(doc["memory"])
        if "text" in doc:
            return str(doc["text"])
        if "content" in doc:
            return str(doc["content"])
    return str(doc)


def _is_duplicate(doc: Any, text: str, seen_texts: set, seen_ids: set) -> bool:
    """Collapse candidates the reranker would score identically.

    Two candidates are duplicates when their text is equal (the reranker
    returns the same number for both) or when they share a memory id. The first
    occurrence is kept, preserving retrieval order.
    """
    if isinstance(doc, dict) and doc.get("id") is not None:
        doc_id = str(doc["id"])
        if doc_id in seen_ids:
            return True
        seen_ids.add(doc_id)
    return text in seen_texts


def normalize_rerank_scores(scores: Sequence[float], raw: bool = False) -> List[float]:
    """Map arbitrary provider scores into ``[0, 1]`` before ordering.

    A provider's ranking order is preserved (every mapping below is monotonic),
    so normalization changes the scale, never the order:

    * ``raw=True`` (logits) goes through a sigmoid;
    * values already in ``[0, 1]`` are returned unchanged;
    * values in ``[0, 100]`` with at least one value above 1 are treated as
      percentages;
    * anything else goes through a sigmoid.

    Non-finite values are a provider contract violation, not a score.
    """
    raw_values = [float(score) for score in scores]
    for value in raw_values:
        if not math.isfinite(value):
            raise ValueError("rerank score must be a finite number")

    if not raw_values:
        return []

    if not raw and all(0.0 <= value <= 1.0 for value in raw_values):
        return raw_values

    if not raw and all(0.0 <= value <= 100.0 for value in raw_values):
        return [value / 100.0 for value in raw_values]

    return [1.0 / (1.0 + math.exp(-value)) for value in raw_values]


def _combine_tokens(first: Optional[CancellationToken], second: CancellationToken) -> CancellationToken:
    """Treat either token firing as cancellation, without a watcher thread."""

    class _Combined(CancellationToken):
        def __init__(self):
            super().__init__(timeout=None)

        @property
        def cancelled(self):
            return (first is not None and first.cancelled) or second.cancelled

        @property
        def timed_out(self):
            return second.timed_out

    return _Combined()


def _unpack_scores(batch: Any, expected: int) -> Tuple[List[Optional[float]], bool, bool, bool]:
    if isinstance(batch, RerankScores):
        scores = list(batch.scores)
        raw = batch.raw
        normalize = batch.normalize
        degraded = batch.degraded
    else:
        scores = list(batch)
        raw = False
        normalize = True
        degraded = False
    if len(scores) != expected:
        raise RerankScoresMismatchError(f"reranker returned {len(scores)} scores for {expected} documents")
    return scores, raw, normalize, degraded


class RerankRun:
    """A single resumable rerank execution over a :class:`RerankRequest`."""

    def __init__(self, reranker: "BaseReranker", request: RerankRequest):
        self._reranker = reranker
        self._request = request
        self._lock = threading.Lock()
        self._confirmed: Dict[int, float] = {}
        self._degraded = False
        self._error: Optional[BaseException] = None
        self._terminal: Optional[RerankOutcome] = None

        self.documents: List[Dict[str, Any]] = []
        self.texts: List[str] = []
        seen_texts = set()
        seen_ids = set()
        for doc in request.documents:
            text = document_text(doc)
            if _is_duplicate(doc, text, seen_texts, seen_ids):
                continue
            seen_texts.add(text)
            # Copy so callers' retrieval dicts are never mutated.
            self.documents.append(dict(doc) if isinstance(doc, dict) else {"memory": text})
            self.texts.append(text)

    @property
    def request(self) -> RerankRequest:
        return self._request

    @property
    def confirmed(self) -> Dict[int, float]:
        """Confirmed document-index -> normalized score checkpoint."""
        return dict(self._confirmed)

    @property
    def pending(self) -> List[int]:
        return [index for index in range(len(self.documents)) if index not in self._confirmed]

    @property
    def error(self) -> Optional[BaseException]:
        """First error seen by this run, preserved across retries."""
        return self._error

    def _effective_top_k(self) -> Optional[int]:
        if self._request.top_k is not None:
            return self._request.top_k
        return self._reranker.effective_top_k()

    def _neutral_documents(self) -> List[Dict[str, Any]]:
        """Original retrieval results, untouched apart from a neutral score."""
        neutral = []
        for doc in self._request.documents:
            copied = dict(doc) if isinstance(doc, dict) else {"memory": document_text(doc)}
            copied["rerank_score"] = 0.0
            neutral.append(copied)
        return neutral

    def _record_error(self, error: Optional[BaseException]) -> None:
        """Keep the first error: a later retry must not overwrite it."""
        if error is not None and self._error is None:
            self._error = error

    def _build_outcome(self, status: RerankStatus) -> RerankOutcome:
        if status is not RerankStatus.SUCCESS:
            return RerankOutcome(
                status=status,
                documents=self._neutral_documents(),
                degraded=True,
                error=self._error,
                scores=dict(self._confirmed),
            )

        ranked: List[Tuple[int, float]] = list(self._confirmed.items())
        # Stable: equal scores keep retrieval order (document index ascending).
        ranked.sort(key=lambda item: (-item[1], item[0]))
        top_k = self._effective_top_k()
        if top_k is not None:
            ranked = ranked[:top_k]

        documents = []
        for index, score in ranked:
            doc = dict(self.documents[index])
            doc["rerank_score"] = float(score)
            documents.append(doc)

        return RerankOutcome(
            status=RerankStatus.SUCCESS,
            documents=documents,
            degraded=self._degraded,
            error=None,
            scores=dict(self._confirmed),
        )

    def _checkpoint(
        self,
        indexes: Sequence[int],
        scores: Sequence[Optional[float]],
        raw: bool,
        normalize: bool = True,
    ) -> None:
        """Confirm every slot; missing scores become 0.0 and mark the run degraded.

        ``scores`` is positional over ``indexes``. A provider that stopped early
        can hand back a shorter list; the trailing slots are simply left
        unconfirmed so a resume scores them.
        """
        present = [float(score) for score in scores if score is not None]
        if normalize:
            normalized = normalize_rerank_scores(present, raw=raw) if present else []
        else:
            for value in present:
                if not math.isfinite(value):
                    raise ValueError("rerank score must be a finite number")
            normalized = present
        normalized_iter = iter(normalized)
        for index, score in zip(indexes, scores):
            if score is None:
                self._degraded = True
                self._confirmed[index] = 0.0
                continue
            self._confirmed[index] = next(normalized_iter)

    def execute(
        self,
        cancel_token: Optional[CancellationToken] = None,
        timeout: Optional[float] = None,
    ) -> RerankOutcome:
        """Run or resume the rerank.

        ``timeout`` is combined with a caller-supplied token when both are
        given: either one cancels the call.
        """
        with self._lock:
            if self._terminal is not None and self._terminal.succeeded:
                # A successful run is terminal: never resubmit the work.
                return self._terminal
            if self._reranker.closed:
                raise RerankClosedError("reranker is closed") from self._error

            token = cancel_token
            if timeout is not None:
                token = _combine_tokens(cancel_token, CancellationToken(timeout=timeout))

            if not self.documents:
                self._terminal = RerankOutcome(
                    status=RerankStatus.SUCCESS,
                    documents=[],
                    degraded=False,
                    scores={},
                )
                return self._terminal

            if token is not None and token.cancelled:
                self._record_error(RerankCancelled("rerank call was cancelled"))
                self._terminal = self._build_outcome(RerankStatus.CANCELLED)
                return self._terminal

            pending = self.pending
            if not pending:
                # Everything was confirmed by an earlier attempt even though the
                # last status was not SUCCESS (for example the run was cancelled
                # right after the provider returned). There is no new work to
                # submit; publish the checkpoint.
                self._terminal = self._build_outcome(RerankStatus.SUCCESS)
                return self._terminal

            try:
                if token is not None:
                    token.check()
                batch = self._reranker.score_documents(
                    self._request.query,
                    [self.texts[index] for index in pending],
                    token,
                )
                scores, raw, normalize, batch_degraded = _unpack_scores(batch, len(pending))
                if batch_degraded:
                    self._degraded = True
                # If cancellation raced the provider call, discard its result.
                if token is not None:
                    token.check()
            except RerankInterrupted as exc:
                scores = list(exc.completed_scores)
                raw = exc.raw
                normalize = True
                self._degraded = True
                self._record_error(exc.error or exc)
                if not exc.cancelled:
                    logger.warning("Reranking stopped early, using original results: %s", exc.error or exc)
                if scores:
                    self._checkpoint(pending, scores, raw, normalize)
                status = RerankStatus.CANCELLED if exc.cancelled else RerankStatus.FAILED
                self._terminal = self._build_outcome(status)
                return self._terminal
            except RerankCancelled as exc:
                self._record_error(exc)
                self._terminal = self._build_outcome(RerankStatus.CANCELLED)
                return self._terminal
            except Exception as exc:  # noqa: BLE001 - degrade, never surface provider errors
                logger.warning("Reranking failed, using original results: %s", exc)
                self._record_error(exc)
                self._terminal = self._build_outcome(RerankStatus.FAILED)
                return self._terminal

            self._checkpoint(pending, scores, raw, normalize)
            self._terminal = self._build_outcome(RerankStatus.SUCCESS)
            return self._terminal


class BaseReranker(ABC):
    """Abstract base class for all rerankers."""

    def __init__(self):
        self._closed = False

    @property
    def closed(self) -> bool:
        return getattr(self, "_closed", False)

    def effective_top_k(self) -> Optional[int]:
        """Provider default ``top_k``, used when the call does not set one."""
        return getattr(getattr(self, "config", None), "top_k", None)

    @abstractmethod
    def _score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> Union[Sequence[Optional[float]], RerankScores]:
        """Score ``documents`` (text, not dicts) for ``query``.

        Implementations must call ``cancel_token.check()`` at document/batch
        boundaries and may raise on provider failures. Returning ``None`` for
        an unscored document is allowed; the shared pipeline keeps that
        document with a neutral score and marks the outcome degraded.
        """
        raise NotImplementedError

    def score_documents(
        self,
        query: str,
        documents: List[str],
        cancel_token: Optional[CancellationToken] = None,
    ) -> Union[Sequence[Optional[float]], RerankScores]:
        """Public wrapper providers call; honours the closed state."""
        if getattr(self, "_closed", False):
            raise RerankClosedError("reranker is closed")
        return self._score_documents(query, documents, cancel_token)

    def create_run(
        self,
        request: Union[RerankRequest, str],
        documents: Optional[Sequence[Dict[str, Any]]] = None,
        top_k: Optional[int] = None,
    ) -> RerankRun:
        if not isinstance(request, RerankRequest):
            request = RerankRequest(str(request), list(documents or []), top_k)
        return RerankRun(self, request)

    def rerank_with_outcome(
        self,
        request: Union[RerankRequest, str],
        documents: Optional[Sequence[Dict[str, Any]]] = None,
        top_k: Optional[int] = None,
        *,
        cancel_token: Optional[CancellationToken] = None,
        timeout: Optional[float] = None,
    ) -> RerankOutcome:
        """Run a request and return its typed terminal outcome.

        Provider failures and cancellation are reported, not raised, so callers
        always receive the retrieval results back.
        """
        if not isinstance(request, RerankRequest):
            request = RerankRequest(str(request), list(documents or []), top_k)
        return self.create_run(request).execute(cancel_token=cancel_token, timeout=timeout)

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        *,
        cancel_token: Optional[CancellationToken] = None,
        timeout: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Rerank documents and return the list-shaped legacy response.

        On failure or cancellation the retrieval results come back in their
        original order with a neutral ``rerank_score``; ``top_k`` is not
        re-applied to a fallback.
        """
        outcome = self.rerank_with_outcome(
            query,
            documents,
            top_k,
            cancel_token=cancel_token,
            timeout=timeout,
        )
        return outcome.documents

    def close(self) -> None:
        """Release provider resources. Idempotent."""
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self._close_resources()
        except Exception as exc:  # noqa: BLE001 - closing must not raise
            logger.debug("Failed to close reranker resources: %s", exc)

    def _close_resources(self) -> None:
        """Provider hook for releasing clients/models. Must tolerate repeats."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

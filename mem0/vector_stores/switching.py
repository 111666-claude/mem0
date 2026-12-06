"""Pre-flight capability probing and idempotent vector-store configuration switching.

When a vector-store configuration is switched, a provider may not support every
operation the workload relies on (metadata filters, batch updates, or an
explicit embedding dimension).  Today those gaps surface as runtime errors long
after the choice was made, and a switch can silently land on a different backend.

This module moves the decision to selection time:

* :class:`CapabilityRegistry` holds the *declared* capability profile of every
  provider and the explicit equivalence relations between backends.
* :meth:`CapabilityRegistry.assess` probes a provider against a set of required
  features and returns the explicit list of missing items.
* :class:`VectorStoreSwitcher.switch` validates a versioned switch request,
  probes capabilities, and only substitutes a backend when an equivalent
  backend is *declared* and satisfies every requirement.  Every call ends in one
  of three terminal states exposed on :class:`SwitchOutcome`:
  ``success``, ``failed`` or ``cancelled``.
* Selecting the same normalized configuration again is an idempotent no-op that
  neither bumps the generation nor touches a factory/client.
* A switch commits a new configuration *generation*.  Stores already created by
  running ``Memory`` instances keep their own provider, client and connections;
  only stores created afterwards (via :meth:`VectorStoreSwitcher.create_store`
  or a new ``Memory``) use the active selection.
* Switch configuration carries a schema version.  Version-less payloads are the
  legacy (v1) client shape and keep the original direct-factory behaviour;
  explicit v2 payloads opt into the capability gate.  Unknown versions are
  resolved through an explicit, visible degradation (or a hard rejection under
  the strict policy), and :meth:`VectorStoreSwitcher.rollback` restores the
  previous selection so the old behaviour keeps working.

The module never starts threads, timers or background tasks, caches no store
instances, and releases every temporary probe client it creates.  The existing
:class:`mem0.utils.factory.VectorStoreFactory` behaviour and error messages are
left untouched; this module is an opt-in selection layer on top of it.

Example::

    from mem0.vector_stores.switching import VectorStoreSwitcher, FEATURE_BATCH_UPDATE

    switcher = VectorStoreSwitcher()
    outcome = switcher.switch(
        {"version": 2, "provider": "chroma",
         "config": {"collection_name": "mem0", "path": "/tmp/chroma"},
         "required_features": ["filters", "batch_update", "embedding_dimensions"]},
    )
    assert outcome.status == "failed"
    assert [m.feature for m in outcome.missing] == [
        "batch_update", "embedding_dimensions"
    ]
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from pydantic import BaseModel, Field, model_validator

from mem0.utils.factory import VectorStoreFactory

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Capability vocabulary
# ---------------------------------------------------------------------------

FEATURE_FILTERS = "filters"
"""Metadata filters on search/list (e.g. user_id / agent_id scoping)."""

FEATURE_BATCH_UPDATE = "batch_update"
"""Applying updates to multiple records (or multiple operations) in one batch."""

FEATURE_EMBEDDING_DIMENSIONS = "embedding_dimensions"
"""An explicit embedding dimension parameter is accepted at collection creation."""

KNOWN_CAPABILITY_FEATURES: Tuple[str, ...] = (
    FEATURE_FILTERS,
    FEATURE_BATCH_UPDATE,
    FEATURE_EMBEDDING_DIMENSIONS,
)

#: Features the OSS memory surface always relies on: scope filters and a known
#: vector dimension.  ``batch_update`` is opt-in for workloads that need it.
DEFAULT_REQUIRED_FEATURES: Tuple[str, ...] = (
    FEATURE_FILTERS,
    FEATURE_EMBEDDING_DIMENSIONS,
)

# ---------------------------------------------------------------------------
# Switch configuration schema versions and resolution policies
# ---------------------------------------------------------------------------

CONFIG_VERSION_LEGACY = 1
"""Version-less / v1 payloads: the historical ``{"provider", "config"}`` shape."""

CONFIG_VERSION_CURRENT = 2
"""Current switch schema: versioned payload with explicit capability requirements."""

SUPPORTED_CONFIG_VERSIONS: Tuple[int, ...] = (CONFIG_VERSION_LEGACY, CONFIG_VERSION_CURRENT)

UNKNOWN_VERSION_POLICY_DEGRADE = "degrade_legacy"
"""Unknown versions are explicitly marked and handled through the legacy path."""

UNKNOWN_VERSION_POLICY_REJECT = "reject"
"""Unknown versions fail the switch with a clear version error."""

UNKNOWN_VERSION_POLICIES: Tuple[str, ...] = (
    UNKNOWN_VERSION_POLICY_DEGRADE,
    UNKNOWN_VERSION_POLICY_REJECT,
)

LEGACY_MODE = "v1-legacy"
GATED_MODE = "v2-gated"
VERSION_DEGRADED_MODE = "unknown-version-degraded"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VectorStoreSwitchError(Exception):
    """Base class for vector-store switching failures."""


class UnsupportedSwitchConfigVersion(VectorStoreSwitchError):
    """Raised (or reported as a failed outcome) for an unknown config version."""


class SwitchCancelled(VectorStoreSwitchError):
    """Raised internally when a switch token is cancelled at a checkpoint."""


class SwitcherClosedError(VectorStoreSwitchError):
    """Raised when a closed switcher is used."""


# ---------------------------------------------------------------------------
# Terminal statuses and result models
# ---------------------------------------------------------------------------


class SwitchStatus(str, Enum):
    """The three terminal states of a switch attempt."""

    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StoreCapabilities(BaseModel):
    """Declared capability profile for one vector-store backend.

    The three canonical flags describe the mem0 integration surface.  ``extra_features``
    allows providers (and test doubles) to declare additional, caller-defined
    capability keys without changing this model.
    """

    provider: str = Field(..., description="Provider name as registered in VectorStoreFactory")
    supports_filters: bool = True
    supports_batch_update: bool = False
    supports_embedding_dimensions: bool = True
    extra_features: Dict[str, bool] = Field(default_factory=dict)
    equivalence_group: Optional[str] = Field(
        None, description="Shared group name; members of one group are declared equivalent"
    )
    equivalent_backends: List[str] = Field(
        default_factory=list,
        description="Other provider names this backend is explicitly declared equivalent to",
    )
    summary: Optional[str] = None

    def supports(self, feature: str) -> bool:
        """Return whether this profile declares ``feature`` as supported."""
        if feature == FEATURE_FILTERS:
            return self.supports_filters
        if feature == FEATURE_BATCH_UPDATE:
            return self.supports_batch_update
        if feature == FEATURE_EMBEDDING_DIMENSIONS:
            return self.supports_embedding_dimensions
        return bool(self.extra_features.get(feature, False))

    def missing_features(self, required: Sequence[str]) -> List[str]:
        """Return the required feature names this profile does not declare."""
        return [feature for feature in required if not self.supports(feature)]


class CapabilityRequirements(BaseModel):
    """The feature set a switch workload requires."""

    features: List[str] = Field(default_factory=lambda: list(DEFAULT_REQUIRED_FEATURES))

    @model_validator(mode="after")
    def _normalize_features(self) -> "CapabilityRequirements":
        normalized: List[str] = []
        seen = set()
        for feature in self.features:
            if not isinstance(feature, str) or not feature.strip():
                raise ValueError("Capability feature names must be non-empty strings")
            feature = feature.strip()
            if feature not in seen:
                seen.add(feature)
                normalized.append(feature)
        self.features = normalized
        return self

    @classmethod
    def coerce(cls, value: Optional[Union["CapabilityRequirements", Sequence[str], str]]) -> "CapabilityRequirements":
        if value is None:
            return cls()
        if isinstance(value, CapabilityRequirements):
            return value
        if isinstance(value, str):
            return cls(features=[value])
        if isinstance(value, Sequence):
            return cls(features=list(value))
        raise TypeError(f"Cannot coerce {type(value)!r} into CapabilityRequirements")


class MissingCapability(BaseModel):
    """One explicit capability gap returned at selection time."""

    feature: str
    provider: str
    message: str


class CapabilityAssessment(BaseModel):
    """Result of probing one provider against a requirement set."""

    provider: str
    requested_features: List[str]
    capabilities: Optional[StoreCapabilities] = None
    missing: List[MissingCapability] = Field(default_factory=list)
    satisfied: bool = True
    declared_equivalents: List[str] = Field(default_factory=list)
    fallback_candidates: List[str] = Field(default_factory=list)

    @property
    def missing_features(self) -> List[str]:
        return [item.feature for item in self.missing]


class SwitchConfig(BaseModel):
    """Versioned vector-store switch request.

    A plain dict without ``version`` is interpreted as a legacy v1 payload by
    :func:`coerce_switch_config`; constructing this model directly defaults to
    the current v2 schema so new clients get the capability gate.
    """

    version: int = CONFIG_VERSION_CURRENT
    provider: str
    config: Dict[str, Any] = Field(default_factory=dict)
    required_features: List[str] = Field(default_factory=lambda: list(DEFAULT_REQUIRED_FEATURES))
    name: Optional[str] = None

    def fingerprint(self) -> str:
        """Stable identity of this selection, used for idempotent repeats."""
        payload = {
            "version": self.version,
            "provider": self.provider,
            "config": _canonical_jsonable(self.config),
            "required_features": sorted(self.required_features),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class SwitchOutcome(BaseModel):
    """Terminal result of one :meth:`VectorStoreSwitcher.switch` call."""

    status: SwitchStatus
    request_id: str
    mode: str
    requested_provider: Optional[str] = None
    effective_provider: Optional[str] = None
    config_version: Optional[int] = None
    version_known: bool = True
    version_degraded: bool = False
    requirements: List[str] = Field(default_factory=list)
    missing: List[MissingCapability] = Field(default_factory=list)
    assessment: Optional[CapabilityAssessment] = None
    effective_assessment: Optional[CapabilityAssessment] = None
    degraded: bool = False
    degradation_reasons: List[str] = Field(default_factory=list)
    fallback_chain: List[str] = Field(default_factory=list)
    idempotent: bool = False
    generation: int = 0
    previous_generation: int = 0
    warnings: List[str] = Field(default_factory=list)
    error_type: Optional[str] = None
    error: Optional[str] = None
    live_probe: bool = False
    probe_summary: Optional[Dict[str, Any]] = None
    duration_ms: float = 0.0

    @property
    def success(self) -> bool:
        return self.status == SwitchStatus.SUCCESS

    @property
    def cancelled(self) -> bool:
        return self.status == SwitchStatus.CANCELLED

    @property
    def terminal(self) -> bool:
        """All three reported statuses are terminal; a switch never stays pending."""
        return self.status in (SwitchStatus.SUCCESS, SwitchStatus.FAILED, SwitchStatus.CANCELLED)

    def raise_for_terminal(self) -> "SwitchOutcome":
        """Raise the typed error corresponding to a failed/cancelled outcome."""
        if self.status == SwitchStatus.FAILED:
            if self.error_type == UnsupportedSwitchConfigVersion.__name__:
                raise UnsupportedSwitchConfigVersion(self.error or "Unsupported config version")
            if self.missing and not self.degraded:
                features = ", ".join(item.feature for item in self.missing)
                raise VectorStoreSwitchError(
                    f"Vector store '{self.requested_provider}' is missing required capabilities: {features}. "
                    f"{self.error or ''}".strip()
                )
            raise VectorStoreSwitchError(self.error or "Vector store switch failed")
        if self.status == SwitchStatus.CANCELLED:
            raise SwitchCancelled(self.error or "Vector store switch was cancelled")
        return self


class SwitcherStats(BaseModel):
    """Observable counters so repeated runs can be checked for accumulation."""

    switches: int = 0
    successes: int = 0
    failures: int = 0
    cancellations: int = 0
    idempotent_hits: int = 0
    rollbacks: int = 0
    stores_created: int = 0
    live_probes: int = 0
    probe_clients_opened: int = 0
    probe_clients_closed: int = 0


# ---------------------------------------------------------------------------
# Cancellation token
# ---------------------------------------------------------------------------


class CancellationToken:
    """Cooperative cancellation handle wrapping a :class:`threading.Event`.

    The switcher checks the token at every stage boundary.  Cancelling is the
    caller's responsibility; the token starts unset and creates no threads.
    """

    def __init__(self, event: Optional[threading.Event] = None) -> None:
        self._event = event or threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise SwitchCancelled("Vector store switch was cancelled")

    @classmethod
    def pre_cancelled(cls) -> "CancellationToken":
        token = cls()
        token.cancel()
        return token


def _as_token(token: Optional[Union[CancellationToken, threading.Event]]) -> CancellationToken:
    if token is None:
        return CancellationToken()
    if isinstance(token, CancellationToken):
        return token
    if isinstance(token, threading.Event):
        return CancellationToken(token)
    raise TypeError(f"Unsupported cancellation token type: {type(token)!r}")


# ---------------------------------------------------------------------------
# Payload coercion
# ---------------------------------------------------------------------------


def _coerce_version(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(f"Invalid config version: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text.startswith("v"):
            text = text[1:]
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"Invalid config version: {value!r}") from exc
    raise ValueError(f"Invalid config version: {value!r}")


def _canonical_jsonable(value: Any) -> Any:
    """Normalize config values into JSON-sortable, fingerprint-stable data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _canonical_jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_canonical_jsonable(v) for v in value]
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:  # pragma: no cover - defensive for exotic config objects
            return str(value)
    return value


def coerce_switch_config(payload: Any) -> SwitchConfig:
    """Normalize any supported switch payload into a :class:`SwitchConfig`.

    Accepts a :class:`SwitchConfig`, a ``{"provider", "config", ...}`` mapping in
    either legacy (no version) or v2 (``version``) shape, a mem0
    :class:`VectorStoreConfig` / :class:`MemoryConfig`, or a pydantic config
    object exposing ``provider``/``config`` attributes.
    """
    if payload is None:
        raise ValueError("A vector-store switch config is required")

    if isinstance(payload, SwitchConfig):
        return payload

    # A full MemoryConfig exposes .vector_store; unwrap it so callers can pass
    # the same object they pass to Memory(...).
    vector_store = getattr(payload, "vector_store", None)
    if vector_store is not None and not isinstance(payload, dict):
        payload = vector_store

    if isinstance(payload, BaseModel) and hasattr(payload, "provider"):
        provider = getattr(payload, "provider")
        raw_config = getattr(payload, "config", None)
        config = raw_config.model_dump() if isinstance(raw_config, BaseModel) else dict(raw_config or {})
        # The upstream VectorStoreConfig has no switch-schema version, so it is
        # an old-client payload and stays on the legacy path.
        return SwitchConfig(version=CONFIG_VERSION_LEGACY, provider=str(provider), config=config)

    if isinstance(payload, dict):
        data = dict(payload)
        provider = data.pop("provider", None)
        if provider is None:
            raise ValueError("Switch config must include a 'provider'")
        raw_config = data.pop("config", None)
        if isinstance(raw_config, BaseModel):
            config = raw_config.model_dump()
        elif raw_config is None:
            config = {}
        elif isinstance(raw_config, dict):
            config = dict(raw_config)
        else:
            raise ValueError("Switch config 'config' must be a dict or a provider config model")

        if "version" in data and data["version"] is not None:
            version = _coerce_version(data.pop("version"))
        else:
            # Absent version is the historical wire shape: old client.
            version = CONFIG_VERSION_LEGACY

        features = None
        for key in ("required_features", "required_capabilities", "features"):
            if key in data and data[key] is not None:
                features = data.pop(key)
                break
        data.pop("required_capabilities", None)
        data.pop("features", None)
        name = data.pop("name", None)
        # Any remaining keys are ignored rather than forwarded to a provider
        # constructor that would reject them as extra fields.
        return SwitchConfig(
            version=version,
            provider=str(provider),
            config=config,
            required_features=CapabilityRequirements.coerce(features).features,
            name=name if isinstance(name, str) else None,
        )

    raise TypeError(f"Unsupported switch config payload type: {type(payload)!r}")


def resolve_version(version: int, policy: str) -> Tuple[str, bool, bool, Optional[str]]:
    """Resolve a payload version to an execution mode.

    Returns ``(mode, version_known, version_degraded, warning)``.
    """
    if version in SUPPORTED_CONFIG_VERSIONS:
        if version == CONFIG_VERSION_CURRENT:
            return GATED_MODE, True, False, None
        return LEGACY_MODE, True, False, None
    message = (
        f"Unknown vector-store switch config version {version!r} "
        f"(supported: {list(SUPPORTED_CONFIG_VERSIONS)}); entering explicit legacy degradation"
    )
    if policy == UNKNOWN_VERSION_POLICY_REJECT:
        raise UnsupportedSwitchConfigVersion(message)
    if policy not in UNKNOWN_VERSION_POLICIES:
        raise ValueError(f"Unknown unknown-version policy: {policy!r}")
    logger.warning(message)
    return VERSION_DEGRADED_MODE, False, True, message


# ---------------------------------------------------------------------------
# Capability registry and built-in declarations
# ---------------------------------------------------------------------------


def _default_profiles() -> List[StoreCapabilities]:
    """Declared capability matrix for the providers registered in the factory.

    The flags describe the mem0 wrapper surface (``mem0/vector_stores/<provider>.py``),
    not the upstream SDK in isolation.  Equivalence groups are explicit
    declarations: a switch may only substitute a member of the same group (or a
    provider listed in ``equivalent_backends``).
    """
    local_group = "local-embedded"
    redis_group = "redis-compatible"
    search_group = "search-engine"
    return [
        StoreCapabilities(
            provider="qdrant",
            supports_filters=True,
            supports_batch_update=True,
            supports_embedding_dimensions=True,
            equivalence_group=local_group,
            summary="Native payload filters, batch_update_points/batch upsert, explicit embedding_model_dims",
        ),
        StoreCapabilities(
            provider="chroma",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=False,
            equivalence_group=local_group,
            summary="Where-clause filters; wrapper update is single-id; collection dimension is inferred from vectors",
        ),
        StoreCapabilities(
            provider="faiss",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            equivalence_group=local_group,
            summary="In-process payload filters; single-id rebuild update; explicit embedding_model_dims index",
        ),
        StoreCapabilities(
            provider="redis",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            equivalence_group=redis_group,
            summary="RedisVL filters and embedding_model_dims; wrapper update is single-record",
        ),
        StoreCapabilities(
            provider="valkey",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            equivalence_group=redis_group,
            summary="Valkey/Redis-compatible filters and embedding_model_dims; wrapper update is single-record",
        ),
        StoreCapabilities(
            provider="elasticsearch",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            equivalence_group=search_group,
            summary="Native query filters and embedding_model_dims; bulk path is used for inserts, wrapper update is single-id",
        ),
        StoreCapabilities(
            provider="opensearch",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            equivalence_group=search_group,
            summary="Native query filters and embedding_model_dims; wrapper update is single-id",
        ),
        StoreCapabilities(
            provider="pgvector",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="SQL filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="supabase",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="PostgREST filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="mongodb",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Mongo query filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="milvus",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Milvus expression filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="pinecone",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Pinecone metadata filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="weaviate",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Weaviate filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="azure_ai_search",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Azure Search filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="azure_mysql",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="MySQL/Vector filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="baidu",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Baidu vector filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="cassandra",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Cassandra filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="databricks",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Databricks Vector Search filters and embedding_dimension",
        ),
        StoreCapabilities(
            provider="oracledb",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Oracle AI Vector Search filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="s3_vectors",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="S3 Vectors filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="turbopuffer",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=True,
            summary="Turbopuffer filters and embedding_model_dims",
        ),
        StoreCapabilities(
            provider="vertex_ai_vector_search",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=False,
            summary="Index dimensions are fixed by the pre-deployed Vertex index",
        ),
        StoreCapabilities(
            provider="neptune",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=False,
            summary="Neptune Analytics vector index dimensions are set at index creation",
        ),
        StoreCapabilities(
            provider="upstash_vector",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=False,
            summary="Upstash index dimensions are configured on the index",
        ),
        StoreCapabilities(
            provider="langchain",
            supports_filters=True,
            supports_batch_update=False,
            supports_embedding_dimensions=False,
            summary="Delegates to the injected LangChain VectorStore",
        ),
    ]


DEFAULT_CAPABILITY_PROFILES: Tuple[StoreCapabilities, ...] = tuple(_default_profiles())


def infer_capabilities(provider: str) -> StoreCapabilities:
    """Best-effort structural probe for a provider without an explicit profile.

    The declared registry is authoritative; this only gives unknown/ad-hoc
    providers a conservative profile so selection can still report something.
    """
    profile = StoreCapabilities(
        provider=provider,
        supports_filters=True,
        supports_batch_update=False,
        supports_embedding_dimensions=False,
        summary="Inferred conservative profile (no explicit capability declaration)",
    )
    try:
        class_path = VectorStoreFactory.provider_to_class.get(provider)
        if not class_path:
            return profile
        module_path, class_name = class_path.rsplit(".", 1)
        module = __import__(module_path, fromlist=[class_name])
        provider_cls = getattr(module, class_name)
        if any(
            callable(getattr(provider_cls, name, None))
            for name in ("update_batch", "batch_update", "batch_update_points")
        ):
            profile.supports_batch_update = True
        config_map = None
        try:
            from mem0.vector_stores.configs import VectorStoreConfig

            config_map = VectorStoreConfig._provider_configs  # type: ignore[attr-defined]
        except Exception:
            config_map = None
        config_name = (config_map or {}).get(provider)
        if config_name:
            config_module = __import__(f"mem0.configs.vector_stores.{provider}", fromlist=[config_name])
            config_cls = getattr(config_module, config_name)
            annotations = getattr(config_cls, "model_fields", {}) or getattr(config_cls, "__annotations__", {})
            dim_names = {"embedding_model_dims", "embedding_dimension", "vector_size", "dimension", "dims"}
            if dim_names & set(annotations):
                profile.supports_embedding_dimensions = True
    except Exception as exc:  # missing optional SDK / import error: keep conservative profile
        logger.debug("Capability inference failed for %s: %s", provider, exc)
    return profile


class CapabilityRegistry:
    """Registry of declared capability profiles and equivalence relations."""

    def __init__(
        self,
        profiles: Optional[Iterable[StoreCapabilities]] = None,
        equivalence: Optional[Iterable[Tuple[str, str]]] = None,
        include_defaults: bool = True,
    ) -> None:
        self._profiles: Dict[str, StoreCapabilities] = {}
        self._equivalence: Dict[str, set] = {}
        if include_defaults:
            for profile in DEFAULT_CAPABILITY_PROFILES:
                self.register(profile)
        for profile in profiles or ():
            self.register(profile)
        for left, right in equivalence or ():
            self.declare_equivalence(left, right)

    def register(self, profile: StoreCapabilities) -> None:
        self._profiles[profile.provider] = profile
        for other in profile.equivalent_backends:
            self.declare_equivalence(profile.provider, other)

    def declare_equivalence(self, left: str, right: str) -> None:
        """Declare two backends equivalent in both directions (explicit gate)."""
        if not left or not right:
            raise ValueError("Equivalence declaration requires two provider names")
        self._equivalence.setdefault(left, set()).add(right)
        self._equivalence.setdefault(right, set()).add(left)

    def get(self, provider: str) -> Optional[StoreCapabilities]:
        return self._profiles.get(provider)

    def providers(self) -> List[str]:
        return sorted(self._profiles)

    def is_equivalent(self, left: str, right: str) -> bool:
        if left == right:
            return True
        if right in self._equivalence.get(left, set()) or left in self._equivalence.get(right, set()):
            return True
        left_profile = self._profiles.get(left)
        right_profile = self._profiles.get(right)
        if left_profile is not None and right in left_profile.equivalent_backends:
            return True
        if right_profile is not None and left in right_profile.equivalent_backends:
            return True
        left_group = left_profile.equivalence_group if left_profile else None
        right_group = right_profile.equivalence_group if right_profile else None
        return bool(left_group and left_group == right_group)

    def equivalents(self, provider: str) -> List[str]:
        """All providers linked to ``provider`` by a declared equivalence."""
        names = set(self._equivalence.get(provider, set()))
        profile = self._profiles.get(provider)
        if profile is not None:
            names.update(profile.equivalent_backends)
            if profile.equivalence_group:
                for other, other_profile in self._profiles.items():
                    if other != provider and other_profile.equivalence_group == profile.equivalence_group:
                        names.add(other)
        for other, links in self._equivalence.items():
            if provider in links:
                names.add(other)
        return sorted(names)

    def assess(self, provider: str, required: Sequence[str]) -> CapabilityAssessment:
        """Probe ``provider`` against ``required`` and list every missing item."""
        requirements = CapabilityRequirements.coerce(required).features
        profile = self._profiles.get(provider)
        if profile is None:
            profile = infer_capabilities(provider)
        missing_features = profile.missing_features(requirements)
        missing = [
            MissingCapability(
                feature=feature,
                provider=provider,
                message=(
                    f"Provider '{provider}' does not declare support for capability '{feature}' "
                    f"(profile: {profile.summary or 'declared profile'})."
                ),
            )
            for feature in missing_features
        ]
        equivalents = self.equivalents(provider)
        candidates = [
            candidate
            for candidate in equivalents
            if candidate != provider
            and candidate in self._profiles
            and not self._profiles[candidate].missing_features(requirements)
        ]
        # Deterministic order for reproducible decisions.
        candidates.sort()
        return CapabilityAssessment(
            provider=provider,
            requested_features=requirements,
            capabilities=profile,
            missing=missing,
            satisfied=not missing,
            declared_equivalents=equivalents,
            fallback_candidates=candidates,
        )


DEFAULT_CAPABILITY_REGISTRY = CapabilityRegistry()


# ---------------------------------------------------------------------------
# Switcher
# ---------------------------------------------------------------------------

#: Factory callable shape: ``(provider, config_dict) -> vector store instance``.
FactoryFn = Callable[[str, Dict[str, Any]], Any]


def _default_factory(provider: str, config: Dict[str, Any]) -> Any:
    return VectorStoreFactory.create(provider, config)


def _release_store(store: Any) -> None:
    """Best-effort release of a temporary probe store (never raises)."""
    if store is None:
        return
    for close_attr in ("close", "shutdown", "disconnect"):
        close = getattr(store, close_attr, None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # cleanup must never mask the probe result
                logger.debug("Error releasing probe store via %s: %s", close_attr, exc)
            return
    client = getattr(store, "client", None)
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:
            logger.debug("Error releasing probe store client: %s", exc)


@dataclass
class ActiveSelection:
    fingerprint: str
    requested: SwitchConfig
    effective: SwitchConfig
    outcome: SwitchOutcome
    generation: int
    committed_at: float


class VectorStoreSwitcher:
    """Select and activate vector-store configurations with pre-flight checks.

    The switcher is a configuration coordinator, not a store holder: successful
    switches update the active selection/generation; already-created store
    instances are never touched.  Use :meth:`create_store` to materialize a new
    store for a new ``Memory``/consumer.
    """

    def __init__(
        self,
        *,
        registry: Optional[CapabilityRegistry] = None,
        factory: Optional[FactoryFn] = None,
        max_history: int = 64,
    ) -> None:
        self._registry = registry or DEFAULT_CAPABILITY_REGISTRY
        self._factory: FactoryFn = factory or _default_factory
        self._max_history = max(1, max_history)
        self._lock = threading.RLock()
        self._closed = False
        self._generation = 0
        self._history: Deque[ActiveSelection] = deque(maxlen=self._max_history)
        self._current: Optional[ActiveSelection] = None
        self.stats = SwitcherStats()

    # -- introspection ------------------------------------------------------

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def current(self) -> Optional[SwitchConfig]:
        with self._lock:
            return self._current.effective if self._current is not None else None

    @property
    def current_requested(self) -> Optional[SwitchConfig]:
        with self._lock:
            return self._current.requested if self._current is not None else None

    @property
    def history(self) -> List[SwitchConfig]:
        with self._lock:
            return [entry.effective for entry in self._history]

    # -- lifecycle ----------------------------------------------------------

    def close(self) -> None:
        """Release switcher-owned state.

        The switcher caches no stores and owns no threads, so closing only drops
        the active selection and bounded history.  It is idempotent.  Stores
        previously returned by :meth:`create_store` remain owned by their
        callers (same lifecycle contract as ``VectorStoreFactory.create``).
        """
        with self._lock:
            self._closed = True
            self._current = None
            self._history.clear()

    # -- probing ------------------------------------------------------------

    def probe(
        self,
        payload: Any,
        *,
        required_features: Optional[Sequence[str]] = None,
    ) -> CapabilityAssessment:
        """Probe the provider in ``payload`` without changing the active selection."""
        config = coerce_switch_config(payload)
        features = (
            CapabilityRequirements.coerce(required_features).features
            if required_features is not None
            else config.required_features
        )
        return self._registry.assess(config.provider, features)

    def probe_live(
        self,
        payload: Any,
        *,
        cancel_token: Optional[Union[CancellationToken, threading.Event]] = None,
    ) -> Tuple[Any, CapabilityAssessment, Dict[str, Any]]:
        """Create a short-lived store to verify the backend actually constructs.

        The probe store is always released before returning.  Returns
        ``(probe_store, assessment, probe_summary)``; the caller does not own the
        returned store (it is closed by the time this returns).
        """
        token = _as_token(cancel_token)
        config = coerce_switch_config(payload)
        assessment = self._registry.assess(config.provider, config.required_features)
        token.raise_if_cancelled()
        store = None
        try:
            with self._lock:
                if self._closed:
                    raise SwitcherClosedError("Cannot probe with a closed switcher")
                self.stats.live_probes += 1
                store = self._factory(config.provider, dict(config.config))
                self.stats.probe_clients_opened += 1
            token.raise_if_cancelled()
            summary = self._summarize_probe(store)
            return store, assessment, summary
        finally:
            _release_store(store)
            if store is not None:
                self.stats.probe_clients_closed += 1

    @staticmethod
    def _summarize_probe(store: Any) -> Dict[str, Any]:
        info = getattr(store, "col_info", None)
        if callable(info):
            try:
                result = info()
                if isinstance(result, dict):
                    return {"col_info": _canonical_jsonable(result)}
                return {"col_info_type": type(result).__name__}
            except Exception as exc:
                return {"col_info_error": f"{type(exc).__name__}: {exc}"}
        return {"store_type": type(store).__name__}

    # -- switching ----------------------------------------------------------

    def switch(
        self,
        payload: Any,
        *,
        required_features: Optional[Sequence[str]] = None,
        cancel_token: Optional[Union[CancellationToken, threading.Event]] = None,
        unknown_version_policy: str = UNKNOWN_VERSION_POLICY_DEGRADE,
        live_probe: bool = False,
        raise_on_terminal: bool = False,
    ) -> SwitchOutcome:
        """Validate, probe and activate a vector-store configuration.

        Returns a :class:`SwitchOutcome` whose ``status`` is one of
        ``success``/``failed``/``cancelled``.  State only changes on success.
        With ``raise_on_terminal=True`` a failed/cancelled outcome raises the
        typed exception instead of being returned.
        """
        outcome = self._switch_impl(
            payload,
            required_features=required_features,
            cancel_token=cancel_token,
            unknown_version_policy=unknown_version_policy,
            live_probe=live_probe,
        )
        if raise_on_terminal:
            outcome.raise_for_terminal()
        return outcome

    def _switch_impl(
        self,
        payload: Any,
        *,
        required_features: Optional[Sequence[str]] = None,
        cancel_token: Optional[Union[CancellationToken, threading.Event]] = None,
        unknown_version_policy: str = UNKNOWN_VERSION_POLICY_DEGRADE,
        live_probe: bool = False,
    ) -> SwitchOutcome:
        token = _as_token(cancel_token)
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        requested: Optional[SwitchConfig] = None
        assessment: Optional[CapabilityAssessment] = None
        effective_assessment: Optional[CapabilityAssessment] = None
        mode: Optional[str] = None

        def elapsed_ms() -> float:
            return round((time.perf_counter() - started) * 1000.0, 3)

        def finish(outcome: SwitchOutcome) -> SwitchOutcome:
            outcome.duration_ms = elapsed_ms()
            return outcome

        try:
            with self._lock:
                if self._closed:
                    raise SwitcherClosedError("Cannot switch with a closed VectorStoreSwitcher")

                # Checkpoint 0: cancellation before any work or state change.
                token.raise_if_cancelled()

                requested = coerce_switch_config(payload)
                if required_features is not None:
                    requested = requested.model_copy(
                        update={"required_features": CapabilityRequirements.coerce(required_features).features}
                    )
                fingerprint = requested.fingerprint()

                # Idempotent repeat of the active selection: no probe, no factory,
                # no generation bump, no history growth.
                if self._current is not None and fingerprint == self._current.fingerprint:
                    self.stats.switches += 1
                    self.stats.idempotent_hits += 1
                    active = self._current
                    outcome = SwitchOutcome(
                        status=SwitchStatus.SUCCESS,
                        request_id=request_id,
                        mode=active.outcome.mode,
                        requested_provider=active.requested.provider,
                        effective_provider=active.effective.provider,
                        config_version=active.requested.version,
                        version_known=active.outcome.version_known,
                        version_degraded=active.outcome.version_degraded,
                        requirements=list(active.requested.required_features),
                        missing=list(active.outcome.missing),
                        assessment=active.outcome.assessment,
                        effective_assessment=active.outcome.effective_assessment,
                        degraded=active.outcome.degraded,
                        degradation_reasons=list(active.outcome.degradation_reasons),
                        fallback_chain=list(active.outcome.fallback_chain),
                        idempotent=True,
                        generation=active.generation,
                        previous_generation=active.generation,
                        warnings=list(active.outcome.warnings),
                        live_probe=active.outcome.live_probe,
                        probe_summary=active.outcome.probe_summary,
                    )
                    return finish(outcome)

                self.stats.switches += 1

                mode, version_known, version_degraded, version_warning = resolve_version(
                    requested.version, unknown_version_policy
                )
                warnings: List[str] = []
                if version_warning:
                    warnings.append(version_warning)

                # Checkpoint 1: after parsing/version resolution.
                token.raise_if_cancelled()

                # Selection-time capability probe against the requested provider.
                assessment = self._registry.assess(requested.provider, requested.required_features)

                # Checkpoint 2: after the probe, before any decision/commit.
                token.raise_if_cancelled()

                effective = requested
                degraded = False
                degradation_reasons: List[str] = []
                fallback_chain: List[str] = [requested.provider]
                missing = list(assessment.missing)

                if mode == GATED_MODE and missing:
                    candidates = list(assessment.fallback_candidates)
                    if not candidates:
                        features = ", ".join(item.feature for item in missing)
                        error = (
                            f"Provider '{requested.provider}' is missing required capabilities: {features}. "
                            f"No declared-equivalent backend satisfies all requirements; refusing silent fallback."
                        )
                        self.stats.failures += 1
                        return finish(
                            SwitchOutcome(
                                status=SwitchStatus.FAILED,
                                request_id=request_id,
                                mode=mode,
                                requested_provider=requested.provider,
                                effective_provider=None,
                                config_version=requested.version,
                                version_known=version_known,
                                version_degraded=version_degraded,
                                requirements=list(requested.required_features),
                                missing=missing,
                                assessment=assessment,
                                warnings=warnings,
                                error_type="CapabilityNotSatisfied",
                                error=error,
                            )
                        )
                    chosen = candidates[0]
                    chosen_assessment = self._registry.assess(chosen, requested.required_features)
                    gap_names = ", ".join(item.feature for item in missing)
                    reason = (
                        f"Requested provider '{requested.provider}' lacks {gap_names}; "
                        f"declared-equivalent '{chosen}' satisfies all required features "
                        f"({', '.join(requested.required_features)})."
                    )
                    logger.info("Capability degradation: %s", reason)
                    effective = requested.model_copy(update={"provider": chosen})
                    degraded = True
                    degradation_reasons.append(reason)
                    fallback_chain.append(chosen)
                    # Keep the requested provider's report (with its gaps) as the
                    # primary assessment; the candidate report describes the backend
                    # that will actually back new instances.
                    effective_assessment = chosen_assessment

                elif mode in (LEGACY_MODE, VERSION_DEGRADED_MODE):
                    # Old/unknown-version clients keep the historical direct path
                    # (no gate, no substitution).  The bypass is always stated
                    # explicitly so coexistence and rollback are observable; any
                    # unmet features are listed as well.
                    gap_names = ", ".join(item.feature for item in missing)
                    if missing:
                        warnings.append(
                            f"Config version={requested.version} uses the legacy selection path for "
                            f"'{requested.provider}' without the v2 capability gate; unmet features: "
                            f"{gap_names}. Send version=2 with required_features to block incompatible selections."
                        )
                    else:
                        warnings.append(
                            f"Config version={requested.version} uses the legacy selection path for "
                            f"'{requested.provider}' (direct factory behaviour, no capability gate or "
                            "declared-equivalence substitution)."
                        )

                # Optional live construction probe of the effective selection.
                probe_summary: Optional[Dict[str, Any]] = None
                if live_probe:
                    token.raise_if_cancelled()  # Checkpoint 3
                    probe_store = None
                    try:
                        self.stats.live_probes += 1
                        probe_store = self._factory(effective.provider, dict(effective.config))
                        self.stats.probe_clients_opened += 1
                        probe_summary = self._summarize_probe(probe_store)
                        token.raise_if_cancelled()  # Checkpoint 4 after construction
                    finally:
                        _release_store(probe_store)
                        if probe_store is not None:
                            self.stats.probe_clients_closed += 1

                # Commit: new generation, new active selection.  Existing store
                # instances are not referenced or mutated here.
                self._generation += 1
                generation = self._generation
                outcome = SwitchOutcome(
                    status=SwitchStatus.SUCCESS,
                    request_id=request_id,
                    mode=mode,
                    requested_provider=requested.provider,
                    effective_provider=effective.provider,
                    config_version=requested.version,
                    version_known=version_known,
                    version_degraded=version_degraded,
                    requirements=list(requested.required_features),
                    missing=missing,
                    assessment=assessment,
                    effective_assessment=effective_assessment,
                    degraded=degraded,
                    degradation_reasons=degradation_reasons,
                    fallback_chain=fallback_chain,
                    idempotent=False,
                    generation=generation,
                    previous_generation=generation - 1,
                    warnings=warnings,
                    live_probe=live_probe,
                    probe_summary=probe_summary,
                )
                active = ActiveSelection(
                    fingerprint=fingerprint,
                    requested=requested,
                    effective=effective,
                    outcome=outcome,
                    generation=generation,
                    committed_at=time.time(),
                )
                self._history.append(active)
                self._current = active
                self.stats.successes += 1
                return finish(outcome)

        except SwitchCancelled as exc:
            self.stats.cancellations += 1
            return finish(
                SwitchOutcome(
                    status=SwitchStatus.CANCELLED,
                    request_id=request_id,
                    mode=mode or GATED_MODE,
                    requested_provider=requested.provider if requested else None,
                    effective_provider=None,
                    config_version=requested.version if requested else None,
                    requirements=list(requested.required_features) if requested else [],
                    assessment=assessment,
                    error_type=type(exc).__name__,
                    error=str(exc) or "Vector store switch was cancelled",
                )
            )
        except SwitcherClosedError:
            # Lifecycle misuse is a programming error, not a switch terminal state.
            raise
        except UnsupportedSwitchConfigVersion as exc:
            self.stats.failures += 1
            return finish(
                SwitchOutcome(
                    status=SwitchStatus.FAILED,
                    request_id=request_id,
                    mode=mode or GATED_MODE,
                    requested_provider=requested.provider if requested else None,
                    config_version=requested.version if requested else None,
                    requirements=list(requested.required_features) if requested else [],
                    assessment=assessment,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
            )
        except Exception as exc:  # validation/import/factory errors become a failed terminal state
            self.stats.failures += 1
            logger.warning("Vector store switch failed: %s: %s", type(exc).__name__, exc)
            return finish(
                SwitchOutcome(
                    status=SwitchStatus.FAILED,
                    request_id=request_id,
                    mode=mode or GATED_MODE,
                    requested_provider=requested.provider if requested else None,
                    config_version=requested.version if requested else None,
                    requirements=list(requested.required_features) if requested else [],
                    assessment=assessment,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
            )

    # -- materialization ----------------------------------------------------

    def create_store(
        self,
        config: Optional[Any] = None,
        *,
        cancel_token: Optional[Union[CancellationToken, threading.Event]] = None,
    ) -> Any:
        """Create a brand-new vector-store instance from a config or the active selection.

        Each call goes through the factory and returns a fresh instance with its
        own connections; the switcher never caches it.  Instances already created
        by running ``Memory`` objects are unaffected by later switches.
        """
        token = _as_token(cancel_token)
        token.raise_if_cancelled()
        with self._lock:
            if self._closed:
                raise SwitcherClosedError("Cannot create a store with a closed switcher")
            if config is None:
                if self._current is None:
                    raise VectorStoreSwitchError(
                        "No active vector-store selection; call switch() with a config first, "
                        "or pass a config to create_store()"
                    )
                selection = self._current.effective
            else:
                selection = coerce_switch_config(config)
            provider = selection.provider
            store_config = dict(selection.config)
        store = self._factory(provider, store_config)
        self.stats.stores_created += 1
        return store

    # -- rollback -----------------------------------------------------------

    def rollback(
        self,
        *,
        steps: int = 1,
        cancel_token: Optional[Union[CancellationToken, threading.Event]] = None,
    ) -> SwitchOutcome:
        """Restore a previous committed selection.

        ``steps=1`` drops the current generation and re-activates the one before
        it.  The restored selection is committed through the same state path, so
        a legacy v1 selection regains the original direct-factory behaviour.
        """
        token = _as_token(cancel_token)
        started = time.perf_counter()
        request_id = uuid.uuid4().hex[:12]
        try:
            with self._lock:
                if self._closed:
                    raise SwitcherClosedError("Cannot roll back a closed VectorStoreSwitcher")
                token.raise_if_cancelled()
                if steps < 1:
                    raise ValueError("rollback steps must be >= 1")
                if len(self._history) <= steps:
                    self.stats.failures += 1
                    return SwitchOutcome(
                        status=SwitchStatus.FAILED,
                        request_id=request_id,
                        mode="rollback",
                        error_type="VectorStoreSwitchError",
                        error=f"No previous selection to roll back to (history size={len(self._history)}, steps={steps})",
                        duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    )
                for _ in range(steps):
                    self._history.pop()
                active = self._history[-1]
                self._current = active
                self.stats.rollbacks += 1
                outcome = SwitchOutcome(
                    status=SwitchStatus.SUCCESS,
                    request_id=request_id,
                    mode=active.outcome.mode,
                    requested_provider=active.requested.provider,
                    effective_provider=active.effective.provider,
                    config_version=active.requested.version,
                    version_known=active.outcome.version_known,
                    version_degraded=active.outcome.version_degraded,
                    requirements=list(active.requested.required_features),
                    missing=list(active.outcome.missing),
                    assessment=active.outcome.assessment,
                    degraded=active.outcome.degraded,
                    degradation_reasons=list(active.outcome.degradation_reasons),
                    fallback_chain=list(active.outcome.fallback_chain),
                    generation=active.generation,
                    previous_generation=active.generation + steps,
                    warnings=[*active.outcome.warnings, f"Rolled back to generation {active.generation}"],
                    duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
                )
                return outcome
        except SwitchCancelled as exc:
            self.stats.cancellations += 1
            return SwitchOutcome(
                status=SwitchStatus.CANCELLED,
                request_id=request_id,
                mode="rollback",
                error_type=type(exc).__name__,
                error=str(exc),
                duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )


# ---------------------------------------------------------------------------
# Module-level convenience API with a process-wide default switcher
# ---------------------------------------------------------------------------

_DEFAULT_SWITCHER: Optional[VectorStoreSwitcher] = None
_DEFAULT_SWITCHER_LOCK = threading.Lock()


def get_default_switcher() -> VectorStoreSwitcher:
    """Return the process-wide default :class:`VectorStoreSwitcher`."""
    global _DEFAULT_SWITCHER
    if _DEFAULT_SWITCHER is None:
        with _DEFAULT_SWITCHER_LOCK:
            if _DEFAULT_SWITCHER is None:
                _DEFAULT_SWITCHER = VectorStoreSwitcher()
    return _DEFAULT_SWITCHER


def probe_vector_store(
    provider: str,
    required_features: Optional[Sequence[str]] = None,
    *,
    registry: Optional[CapabilityRegistry] = None,
) -> CapabilityAssessment:
    """Convenience wrapper around :meth:`CapabilityRegistry.assess`."""
    reg = registry or DEFAULT_CAPABILITY_REGISTRY
    features = CapabilityRequirements.coerce(required_features).features
    return reg.assess(provider, features)


def switch_vector_store_config(payload: Any, **kwargs: Any) -> SwitchOutcome:
    """Switch via the process-wide default switcher (see :meth:`VectorStoreSwitcher.switch`)."""
    return get_default_switcher().switch(payload, **kwargs)

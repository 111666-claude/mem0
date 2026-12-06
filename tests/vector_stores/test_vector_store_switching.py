"""Tests for the vector-store capability probe and configuration switcher.

These tests exercise the selection-time capability gate, declared-equivalence
degradation, idempotency, instance isolation, the success/failed/cancelled
terminal states, resource hygiene across repeated runs, and the v1/v2 version
migration window.  Synthetic fakes keep the switching logic deterministic and
dependency-free; the last group exercises the real local Chroma/FAISS/Qdrant
paths (skipped when the optional SDK is unavailable).
"""

from __future__ import annotations

import threading
import uuid
from typing import Any, Dict, List, Optional

import pytest

from mem0.vector_stores.base import VectorStoreBase
from mem0.vector_stores.switching import (
    CONFIG_VERSION_CURRENT,
    CONFIG_VERSION_LEGACY,
    DEFAULT_CAPABILITY_REGISTRY,
    FEATURE_BATCH_UPDATE,
    FEATURE_EMBEDDING_DIMENSIONS,
    FEATURE_FILTERS,
    CancellationToken,
    CapabilityRegistry,
    CapabilityRequirements,
    SwitchStatus,
    SwitcherClosedError,
    SwitchOutcome,
    StoreCapabilities,
    UnsupportedSwitchConfigVersion,
    VectorStoreSwitchError,
    VectorStoreSwitcher,
    coerce_switch_config,
    probe_vector_store,
    switch_vector_store_config,
)
from mem0.utils.factory import VectorStoreFactory


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class FakeStore:
    """Minimal vector store double that records lifecycle calls."""

    def __init__(self, provider: str, config: Dict[str, Any]):
        self.provider = provider
        self.config = config
        self.closed = False
        self.col_info_calls = 0

    def close(self) -> None:
        self.closed = True


class RecordingFactory:
    """Factory stand-in recording every creation and the stores it returns."""

    def __init__(self, *, fail: Optional[Exception] = None, store_cls=FakeStore):
        self.calls: List[tuple] = []
        self.stores: List[FakeStore] = []
        self.fail = fail
        self.store_cls = store_cls

    def __call__(self, provider: str, config: Dict[str, Any]) -> FakeStore:
        self.calls.append((provider, dict(config)))
        if self.fail is not None:
            raise self.fail
        store = self.store_cls(provider, config)
        self.stores.append(store)
        return store


def synthetic_registry() -> CapabilityRegistry:
    """Registry with a declared-equivalence group and a lone provider."""
    return CapabilityRegistry(
        include_defaults=False,
        profiles=[
            StoreCapabilities(
                provider="basic_local",
                supports_filters=False,
                supports_batch_update=False,
                supports_embedding_dimensions=False,
                equivalence_group="local-equivalent",
                summary="A minimal backend with no declared capabilities",
            ),
            StoreCapabilities(
                provider="full_local",
                supports_filters=True,
                supports_batch_update=True,
                supports_embedding_dimensions=True,
                equivalence_group="local-equivalent",
                summary="A full-featured declared equivalent",
            ),
            StoreCapabilities(
                provider="lone_store",
                supports_filters=False,
                supports_batch_update=False,
                supports_embedding_dimensions=False,
                summary="No equivalence declared to anything",
            ),
            StoreCapabilities(
                provider="filter_only",
                supports_filters=True,
                supports_batch_update=False,
                supports_embedding_dimensions=False,
                extra_features={"custom_knn": True},
            ),
            StoreCapabilities(provider="manual_a", supports_filters=True),
            StoreCapabilities(provider="manual_b", supports_filters=True),
        ],
        equivalence=[("manual_a", "manual_b")],
    )


@pytest.fixture
def factory() -> RecordingFactory:
    return RecordingFactory()


@pytest.fixture
def switcher(factory: RecordingFactory) -> VectorStoreSwitcher:
    return VectorStoreSwitcher(registry=synthetic_registry(), factory=factory)


def v2_payload(provider: str, features: Optional[List[str]] = None, **config: Any) -> Dict[str, Any]:
    return {
        "version": CONFIG_VERSION_CURRENT,
        "provider": provider,
        "config": config or {"collection_name": "mem0"},
        "required_features": features or [FEATURE_FILTERS, FEATURE_EMBEDDING_DIMENSIONS],
    }


# ---------------------------------------------------------------------------
# Capability registry and probing
# ---------------------------------------------------------------------------


class TestCapabilityRegistry:
    def test_named_local_profiles_match_actual_surface(self):
        reg = CapabilityRegistry()
        chroma = reg.get("chroma")
        faiss = reg.get("faiss")
        qdrant = reg.get("qdrant")
        assert chroma is not None and faiss is not None and qdrant is not None

        # Chroma's mem0 wrapper has single-id update and infers dimensions.
        assert chroma.supports_filters is True
        assert chroma.supports_batch_update is False
        assert chroma.supports_embedding_dimensions is False

        # FAISS has explicit dims and payload filtering but single-id updates.
        assert faiss.supports_filters is True
        assert faiss.supports_batch_update is False
        assert faiss.supports_embedding_dimensions is True

        # Qdrant is the full-capability local option.
        assert qdrant.supports_filters is True
        assert qdrant.supports_batch_update is True
        assert qdrant.supports_embedding_dimensions is True

    def test_assess_returns_explicit_missing_items(self):
        assessment = DEFAULT_CAPABILITY_REGISTRY.assess(
            "chroma", [FEATURE_FILTERS, FEATURE_BATCH_UPDATE, FEATURE_EMBEDDING_DIMENSIONS]
        )
        assert assessment.satisfied is False
        assert assessment.missing_features == [FEATURE_BATCH_UPDATE, FEATURE_EMBEDDING_DIMENSIONS]
        assert {item.provider for item in assessment.missing} == {"chroma"}
        assert all(item.message for item in assessment.missing)

    def test_assess_satisfied_for_adequate_requirements(self):
        assert (
            DEFAULT_CAPABILITY_REGISTRY.assess(
                "qdrant", [FEATURE_FILTERS, FEATURE_BATCH_UPDATE, FEATURE_EMBEDDING_DIMENSIONS]
            ).satisfied
            is True
        )
        assert (
            DEFAULT_CAPABILITY_REGISTRY.assess("faiss", [FEATURE_FILTERS, FEATURE_EMBEDDING_DIMENSIONS]).satisfied
            is True
        )
        assert DEFAULT_CAPABILITY_REGISTRY.assess("chroma", [FEATURE_FILTERS]).satisfied is True

    def test_equivalence_is_declaration_gated(self):
        reg = synthetic_registry()
        assert reg.is_equivalent("basic_local", "full_local")  # shared group
        assert reg.is_equivalent("manual_a", "manual_b")  # explicit symmetric edge
        assert not reg.is_equivalent("lone_store", "full_local")
        assert reg.assess("basic_local", [FEATURE_FILTERS]).fallback_candidates == ["full_local"]

    def test_fallback_candidates_must_satisfy_every_requirement(self):
        reg = CapabilityRegistry(
            include_defaults=False,
            profiles=[
                StoreCapabilities(provider="requested", supports_filters=False, equivalence_group="g"),
                StoreCapabilities(provider="weak_equiv", supports_filters=False, equivalence_group="g"),
                StoreCapabilities(provider="strong_equiv", supports_filters=True, equivalence_group="g"),
            ],
        )
        assessment = reg.assess("requested", [FEATURE_FILTERS])
        assert assessment.missing_features == [FEATURE_FILTERS]
        assert assessment.fallback_candidates == ["strong_equiv"]

    def test_custom_feature_keys_are_supported(self):
        reg = synthetic_registry()
        assessment = reg.assess("filter_only", ["custom_knn"])
        assert assessment.satisfied is True
        assert reg.assess("filter_only", ["custom_knn", FEATURE_BATCH_UPDATE]).missing_features == [
            FEATURE_BATCH_UPDATE
        ]

    def test_requirements_coercion_dedupes_and_validates(self):
        req = CapabilityRequirements.coerce(["filters", "filters", "  batch_update "])
        assert req.features == ["filters", "batch_update"]
        assert CapabilityRequirements.coerce(None).features == list(["filters", "embedding_dimensions"])
        with pytest.raises(ValueError):
            CapabilityRequirements(features=[""])

    def test_probe_vector_store_convenience(self):
        report = probe_vector_store("qdrant", ["filters"])
        assert report.provider == "qdrant" and report.satisfied is True


# ---------------------------------------------------------------------------
# Three terminal states
# ---------------------------------------------------------------------------


class TestTerminalStates:
    def test_three_terminal_states_are_observable(self, switcher: VectorStoreSwitcher):
        # 1) success: a v2 selection whose provider meets every requirement.
        success = switcher.switch(v2_payload("full_local", ["filters", "batch_update", "embedding_dimensions"]))
        assert isinstance(success, SwitchOutcome)
        assert success.status == SwitchStatus.SUCCESS
        assert success.status.value == "success"
        assert success.terminal is True
        assert success.success is True

        # 2) failure: missing capability with no declared-equivalent substitute.
        failed = switcher.switch(v2_payload("lone_store", [FEATURE_FILTERS]))
        assert failed.status == SwitchStatus.FAILED
        assert failed.status.value == "failed"
        assert failed.terminal is True
        assert [m.feature for m in failed.missing] == [FEATURE_FILTERS]
        assert failed.error_type == "CapabilityNotSatisfied"

        # 3) cancelled: a pre-cancelled token stops the switch before any change.
        cancelled = switcher.switch(
            v2_payload("full_local"),
            cancel_token=CancellationToken.pre_cancelled(),
        )
        assert cancelled.status == SwitchStatus.CANCELLED
        assert cancelled.status.value == "cancelled"
        assert cancelled.terminal is True
        assert cancelled.cancelled is True

        stats = switcher.stats
        assert stats.successes == 1
        assert stats.failures == 1
        assert stats.cancellations == 1

    def test_failure_keeps_previous_active_selection(self, switcher: VectorStoreSwitcher):
        first = switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]))
        assert first.success and switcher.generation == 1
        before = switcher.current.provider
        failed = switcher.switch(v2_payload("lone_store", [FEATURE_FILTERS]))
        assert failed.status == SwitchStatus.FAILED
        assert switcher.generation == 1
        assert switcher.current.provider == before == "full_local"

    def test_cancellation_mid_probe_is_terminal_and_state_free(self, factory: RecordingFactory):
        token = CancellationToken()

        class CancellingRegistry(CapabilityRegistry):
            def assess(self, provider, required):
                token.cancel()  # cancellation lands during the probe stage
                return super().assess(provider, required)

        switcher = VectorStoreSwitcher(
            registry=CancellingRegistry(profiles=[StoreCapabilities(provider="full_local", supports_filters=True)]),
            factory=factory,
        )
        outcome = switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]), cancel_token=token)
        assert outcome.status == SwitchStatus.CANCELLED
        assert switcher.current is None
        assert factory.calls == []  # selection never materializes a store

    def test_cancel_token_event_adapter(self):
        import threading

        event = threading.Event()
        token = CancellationToken(event)
        assert token.cancelled is False
        event.set()
        assert token.cancelled is True
        with pytest.raises(Exception):
            token.raise_if_cancelled()

    def test_raise_on_terminal_surfaces_typed_errors(self, switcher: VectorStoreSwitcher):
        with pytest.raises(Exception, match="missing required capabilities"):
            switcher.switch(v2_payload("lone_store", [FEATURE_FILTERS]), raise_on_terminal=True)
        with pytest.raises(Exception):
            switcher.switch(
                v2_payload("full_local"), cancel_token=CancellationToken.pre_cancelled(), raise_on_terminal=True
            )


# ---------------------------------------------------------------------------
# Idempotency and generations
# ---------------------------------------------------------------------------


class TestIdempotency:
    def test_repeated_identical_selection_is_idempotent(self, switcher: VectorStoreSwitcher, factory: RecordingFactory):
        payload = v2_payload("full_local", [FEATURE_FILTERS, FEATURE_BATCH_UPDATE], path="/tmp/x")
        first = switcher.switch(payload)
        second = switcher.switch(dict(payload))
        third = switcher.switch({**payload, "config": dict(payload["config"])})

        assert first.idempotent is False
        assert second.idempotent is True
        assert third.idempotent is True
        assert second.generation == first.generation == 1
        assert third.generation == 1
        assert switcher.stats.idempotent_hits == 2
        assert len(switcher.history) == 1
        # Switching is selection-only: no store factory calls at all.
        assert factory.calls == []

    def test_config_key_order_and_feature_order_do_not_change_identity(self, switcher: VectorStoreSwitcher):
        p1 = {
            "version": 2,
            "provider": "full_local",
            "config": {"b": 2, "a": 1},
            "required_features": ["filters", "embedding_dimensions"],
        }
        p2 = {
            "version": 2,
            "provider": "full_local",
            "config": {"a": 1, "b": 2},
            "required_features": ["embedding_dimensions", "filters"],
        }
        assert switcher.switch(p1).success
        repeat = switcher.switch(p2)
        assert repeat.idempotent is True

    def test_different_config_bumps_generation(self, switcher: VectorStoreSwitcher):
        assert switcher.switch(v2_payload("full_local", [FEATURE_FILTERS], collection_name="a")).generation == 1
        assert switcher.switch(v2_payload("full_local", [FEATURE_FILTERS], collection_name="b")).generation == 2
        assert switcher.current.config["collection_name"] == "b"

    def test_failed_then_retry_same_payload_is_allowed(self, switcher: VectorStoreSwitcher):
        payload = v2_payload("lone_store", [FEATURE_FILTERS])
        assert switcher.switch(payload).status == SwitchStatus.FAILED
        # The failed attempt did not commit a fingerprint, so a later valid switch works.
        ok = switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]))
        assert ok.success and ok.generation == 1


# ---------------------------------------------------------------------------
# Declared-equivalence degradation
# ---------------------------------------------------------------------------


class TestDegradation:
    def test_degrade_to_declared_equivalent_satisfying_backend(
        self, switcher: VectorStoreSwitcher, factory: RecordingFactory
    ):
        outcome = switcher.switch(v2_payload("basic_local", [FEATURE_FILTERS, FEATURE_EMBEDDING_DIMENSIONS]))
        assert outcome.status == SwitchStatus.SUCCESS
        assert outcome.degraded is True
        assert outcome.requested_provider == "basic_local"
        assert outcome.effective_provider == "full_local"
        assert outcome.fallback_chain == ["basic_local", "full_local"]
        # The requested provider's gaps stay explicit on the outcome.
        assert [m.feature for m in outcome.missing] == [FEATURE_FILTERS, FEATURE_EMBEDDING_DIMENSIONS]
        assert outcome.effective_assessment is not None
        assert outcome.effective_assessment.satisfied is True
        assert outcome.degradation_reasons and "declared-equivalent" in outcome.degradation_reasons[0]

        # New instances are materialized from the effective (degraded) selection.
        store = switcher.create_store()
        assert store.provider == "full_local"
        assert factory.calls[-1][0] == "full_local"

    def test_no_silent_fallback_without_declared_equivalence(self, switcher: VectorStoreSwitcher):
        outcome = switcher.switch(v2_payload("lone_store", [FEATURE_FILTERS]))
        assert outcome.status == SwitchStatus.FAILED
        assert outcome.effective_provider is None
        assert outcome.degraded is False
        assert "declared-equivalent" in (outcome.error or "")
        # A satisfying but non-declared provider must not be chosen behind the scenes.
        assert switcher.current is None

    def test_builtin_chroma_full_requirements_degrade_to_qdrant(self):
        switcher = VectorStoreSwitcher(registry=CapabilityRegistry(), factory=RecordingFactory())
        outcome = switcher.switch(
            {
                "version": 2,
                "provider": "chroma",
                "config": {"collection_name": "mem0", "path": "/tmp/chroma-demo"},
                "required_features": [FEATURE_FILTERS, FEATURE_BATCH_UPDATE, FEATURE_EMBEDDING_DIMENSIONS],
            }
        )
        assert outcome.success
        assert outcome.degraded is True
        assert outcome.effective_provider == "qdrant"
        assert outcome.fallback_chain[-1] == "qdrant"
        assert [m.feature for m in outcome.missing] == [FEATURE_BATCH_UPDATE, FEATURE_EMBEDDING_DIMENSIONS]

    def test_builtin_chroma_filters_only_succeeds_directly(self):
        switcher = VectorStoreSwitcher(registry=CapabilityRegistry(), factory=RecordingFactory())
        outcome = switcher.switch(
            {
                "version": 2,
                "provider": "chroma",
                "config": {"collection_name": "mem0", "path": "/tmp/chroma-demo"},
                "required_features": [FEATURE_FILTERS],
            }
        )
        assert outcome.success and outcome.degraded is False
        assert outcome.effective_provider == "chroma"


# ---------------------------------------------------------------------------
# Instance isolation and materialization
# ---------------------------------------------------------------------------


class TestInstanceIsolation:
    def test_switch_affects_new_instances_only(self, factory: RecordingFactory):
        switcher = VectorStoreSwitcher(registry=synthetic_registry(), factory=factory)
        switcher.switch(v2_payload("full_local", [FEATURE_FILTERS], collection_name="v1"))
        running = switcher.create_store()  # the "already running" instance
        assert running.provider == "full_local" and running.config["collection_name"] == "v1"

        # Switch the active choice; the running instance must not be mutated.
        switcher.switch(v2_payload("filter_only", [FEATURE_FILTERS], collection_name="v2"))
        assert running.config["collection_name"] == "v1"
        assert running.provider == "full_local"
        assert running.closed is False

        new_instance = switcher.create_store()
        assert new_instance is not running
        assert new_instance.provider == "filter_only"
        assert new_instance.config["collection_name"] == "v2"
        assert len(factory.stores) == 2

    def test_create_store_requires_a_selection_or_config(self, switcher: VectorStoreSwitcher):
        with pytest.raises(VectorStoreSwitchError):
            switcher.create_store()

    def test_create_store_with_explicit_config_bypasses_active(
        self, switcher: VectorStoreSwitcher, factory: RecordingFactory
    ):
        switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]))
        store = switcher.create_store(
            {"provider": "lone_store", "config": {"x": 1}, "version": 2, "required_features": [FEATURE_FILTERS]}
        )
        assert store.provider == "lone_store"
        assert factory.calls[-1] == ("lone_store", {"x": 1})

    def test_stores_are_not_cached_by_switcher(self, switcher: VectorStoreSwitcher):
        switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]))
        first = switcher.create_store()
        second = switcher.create_store()
        assert first is not second


# ---------------------------------------------------------------------------
# Resource hygiene and lifecycle
# ---------------------------------------------------------------------------


class TestResourceHygiene:
    def test_live_probe_closes_every_temporary_store(self, factory: RecordingFactory):
        switcher = VectorStoreSwitcher(registry=synthetic_registry(), factory=factory)
        outcome = switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]), live_probe=True)
        assert outcome.success and outcome.live_probe is True
        assert switcher.stats.live_probes == 1
        assert switcher.stats.probe_clients_opened == 1
        assert switcher.stats.probe_clients_closed == 1
        probe_store = factory.stores[0]
        assert probe_store.closed is True  # released by the switcher

    def test_repeated_success_failure_cancel_cycles_accumulate_nothing(self, factory: RecordingFactory):
        switcher = VectorStoreSwitcher(registry=synthetic_registry(), factory=factory)
        threads_before = threading.active_count()
        for i in range(25):
            ok = switcher.switch(
                v2_payload("full_local", [FEATURE_FILTERS], collection_name=f"c{i}"),
                live_probe=(i % 2 == 0),
            )
            assert ok.status == SwitchStatus.SUCCESS
            bad = switcher.switch(v2_payload("lone_store", [FEATURE_FILTERS]))
            assert bad.status == SwitchStatus.FAILED
            cancelled = switcher.switch(v2_payload("full_local"), cancel_token=CancellationToken.pre_cancelled())
            assert cancelled.status == SwitchStatus.CANCELLED
            # Repeat the same successful selection: must stay idempotent.
            repeat = switcher.switch(v2_payload("full_local", [FEATURE_FILTERS], collection_name=f"c{i}"))
            assert repeat.idempotent is True

        # Every probe-created store was released; no probe client lingers open.
        assert switcher.stats.probe_clients_opened == switcher.stats.probe_clients_closed
        assert all(store.closed for store in factory.stores)
        # The switcher starts no threads of its own.
        assert threading.active_count() == threads_before
        # History is bounded by max_history; counters are the only growing state.
        assert len(switcher.history) <= switcher._max_history  # noqa: SLF001

    def test_close_is_idempotent_and_rejects_further_use(self, switcher: VectorStoreSwitcher):
        switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]))
        switcher.close()
        switcher.close()  # idempotent
        assert switcher.closed is True
        with pytest.raises(SwitcherClosedError):
            switcher.switch(v2_payload("full_local"))
        with pytest.raises(SwitcherClosedError):
            switcher.create_store()
        with pytest.raises(SwitcherClosedError):
            switcher.rollback()

    def test_history_is_bounded(self, factory: RecordingFactory):
        switcher = VectorStoreSwitcher(registry=synthetic_registry(), factory=factory, max_history=3)
        for i in range(10):
            switcher.switch(v2_payload("full_local", [FEATURE_FILTERS], collection_name=f"h{i}"))
        assert len(switcher.history) == 3


# ---------------------------------------------------------------------------
# Version migration, coexistence and rollback
# ---------------------------------------------------------------------------


class TestVersionMigration:
    def test_version_less_payload_is_legacy_path(self, switcher: VectorStoreSwitcher, factory: RecordingFactory):
        outcome = switcher.switch({"provider": "qdrant", "config": {"collection_name": "old", "path": "/tmp/old"}})
        assert outcome.success
        assert outcome.config_version == CONFIG_VERSION_LEGACY
        assert outcome.mode == "v1-legacy"
        assert outcome.version_known is True
        # Legacy selections are committed without the v2 gate/substitution.
        assert outcome.degraded is False
        assert any("legacy selection path" in w.lower() for w in outcome.warnings)
        store = switcher.create_store()
        assert store.provider == "qdrant"
        assert factory.calls[-1] == ("qdrant", {"collection_name": "old", "path": "/tmp/old"})

    def test_explicit_v2_uses_gated_path(self, switcher: VectorStoreSwitcher):
        outcome = switcher.switch(v2_payload("full_local", [FEATURE_FILTERS]))
        assert outcome.config_version == CONFIG_VERSION_CURRENT
        assert outcome.mode == "v2-gated"

    def test_unknown_version_enters_explicit_degradation(self, switcher: VectorStoreSwitcher):
        outcome = switcher.switch({"version": 99, "provider": "full_local", "config": {}})
        assert outcome.status == SwitchStatus.SUCCESS
        assert outcome.version_known is False
        assert outcome.version_degraded is True
        assert outcome.mode == "unknown-version-degraded"
        assert any("Unknown vector-store switch config version 99" in w for w in outcome.warnings)
        assert switcher.current.provider == "full_local"

    def test_unknown_version_strict_policy_fails_clearly(self, switcher: VectorStoreSwitcher):
        outcome = switcher.switch({"version": 3, "provider": "full_local"}, unknown_version_policy="reject")
        assert outcome.status == SwitchStatus.FAILED
        assert outcome.error_type == UnsupportedSwitchConfigVersion.__name__
        assert "supported" in (outcome.error or "")
        assert switcher.current is None
        with pytest.raises(UnsupportedSwitchConfigVersion):
            switcher.switch(
                {"version": 3, "provider": "full_local"}, unknown_version_policy="reject", raise_on_terminal=True
            )

    def test_version_string_forms_are_accepted(self, switcher: VectorStoreSwitcher):
        assert (
            switcher.switch(
                {"version": "v2", "provider": "full_local", "required_features": ["filters"]}
            ).config_version
            == 2
        )
        assert switcher.switch({"version": "1", "provider": "qdrant"}).config_version == 1

    def test_rollback_restores_legacy_behavior(self, factory: RecordingFactory):
        switcher = VectorStoreSwitcher(registry=synthetic_registry(), factory=factory)
        old = switcher.switch({"provider": "qdrant", "config": {"collection_name": "legacy", "path": "/tmp/legacy"}})
        assert old.mode == "v1-legacy" and old.generation == 1
        new = switcher.switch(v2_payload("filter_only", [FEATURE_FILTERS], collection_name="new"))
        assert new.generation == 2 and switcher.current.provider == "filter_only"

        rolled = switcher.rollback()
        assert rolled.status == SwitchStatus.SUCCESS
        assert rolled.effective_provider == "qdrant"
        assert rolled.mode == "v1-legacy"
        assert switcher.current.provider == "qdrant"
        assert switcher.current.config["collection_name"] == "legacy"

        # Old behaviour is usable again through the factory.
        store = switcher.create_store()
        assert store.provider == "qdrant"
        assert factory.calls[-1][0] == "qdrant"
        assert factory.calls[-1][1]["collection_name"] == "legacy"

        # The restored configuration is the active fingerprint again.
        repeat = switcher.switch({"provider": "qdrant", "config": {"collection_name": "legacy", "path": "/tmp/legacy"}})
        assert repeat.idempotent is True

    def test_rollback_without_history_is_failed_terminal(self, switcher: VectorStoreSwitcher):
        outcome = switcher.rollback()
        assert outcome.status == SwitchStatus.FAILED
        assert "No previous selection" in (outcome.error or "")

    def test_coerce_accepts_upstream_config_objects(self):
        from mem0.configs.base import MemoryConfig
        from mem0.vector_stores.configs import VectorStoreConfig

        vs_config = VectorStoreConfig(provider="faiss", config={"collection_name": "c", "path": "/tmp/faiss-case"})
        parsed = coerce_switch_config(vs_config)
        assert parsed.version == CONFIG_VERSION_LEGACY
        assert parsed.provider == "faiss"
        assert parsed.config["collection_name"] == "c"

        memory_config = MemoryConfig()
        parsed_memory = coerce_switch_config(memory_config)
        assert parsed_memory.version == CONFIG_VERSION_LEGACY
        assert parsed_memory.provider == memory_config.vector_store.provider

    def test_coerce_rejects_missing_provider(self):
        with pytest.raises(ValueError, match="provider"):
            coerce_switch_config({"config": {}})


# ---------------------------------------------------------------------------
# Stability of existing errors and factory semantics
# ---------------------------------------------------------------------------


class TestExternalErrorStability:
    def test_factory_unsupported_provider_message_is_unchanged(self):
        with pytest.raises(ValueError, match="Unsupported VectorStore provider: does_not_exist"):
            VectorStoreFactory.create("does_not_exist", {})

    def test_vector_store_config_unknown_provider_error_is_unchanged(self):
        from mem0.vector_stores.configs import VectorStoreConfig

        with pytest.raises(Exception, match="Unsupported vector store provider: does_not_exist"):
            VectorStoreConfig(provider="does_not_exist")

    def test_live_probe_factory_error_becomes_failed_outcome_with_stable_message(self, factory: RecordingFactory):
        factory.fail = ValueError("Unsupported VectorStore provider: gone")
        switcher = VectorStoreSwitcher(registry=synthetic_registry(), factory=factory)
        outcome = switcher.switch(
            v2_payload("full_local", []),  # no required features -> gate passes
            live_probe=True,
        )
        assert outcome.status == SwitchStatus.FAILED
        assert outcome.error_type == "ValueError"
        assert "Unsupported VectorStore provider: gone" in (outcome.error or "")
        assert switcher.current is None

    def test_module_level_convenience_api(self):
        outcome = switch_vector_store_config({"version": 2, "provider": "qdrant", "required_features": ["filters"]})
        assert outcome.status == SwitchStatus.SUCCESS
        assert outcome.effective_provider == "qdrant"
        assert probe_vector_store("faiss", ["filters"]).satisfied is True


# ---------------------------------------------------------------------------
# Real local Chroma / FAISS / Qdrant compatibility paths
# ---------------------------------------------------------------------------


class TestRealLocalBackends:
    def test_real_qdrant_local_selected_and_used(self, tmp_path):
        switcher = VectorStoreSwitcher()  # default registry + real VectorStoreFactory
        collection = f"switch_qdrant_{uuid.uuid4().hex[:8]}"
        outcome = switcher.switch(
            {
                "version": 2,
                "provider": "qdrant",
                "config": {
                    "collection_name": collection,
                    "path": str(tmp_path / "qdrant"),
                    "embedding_model_dims": 8,
                },
                "required_features": [FEATURE_FILTERS, FEATURE_BATCH_UPDATE, FEATURE_EMBEDDING_DIMENSIONS],
            }
        )
        assert outcome.success and outcome.degraded is False
        store = switcher.create_store()
        try:
            assert isinstance(store, VectorStoreBase)
            vec = [0.1] * 8
            id1, id2 = str(uuid.uuid4()), str(uuid.uuid4())
            store.insert(
                vectors=[vec, [0.2] * 8],
                payloads=[{"user_id": "u1", "data": "a"}, {"user_id": "u2", "data": "b"}],
                ids=[id1, id2],
            )
            results = store.search(query="", vectors=vec, top_k=2)
            assert len(results) >= 1
            assert str(results[0].id) in {id1, id2}
        finally:
            store.client.close()

    def test_real_faiss_local_selected_and_filtered(self, tmp_path):
        pytest.importorskip("faiss")
        switcher = VectorStoreSwitcher()
        collection = f"switch_faiss_{uuid.uuid4().hex[:8]}"
        outcome = switcher.switch(
            {
                "version": 2,
                "provider": "faiss",
                "config": {
                    "collection_name": collection,
                    "path": str(tmp_path / "faiss_store"),
                    "embedding_model_dims": 8,
                },
                "required_features": [FEATURE_FILTERS, FEATURE_EMBEDDING_DIMENSIONS],
            }
        )
        assert outcome.success and outcome.effective_provider == "faiss"
        store = switcher.create_store()
        store.insert(
            vectors=[[0.1] * 8, [0.9] * 8],
            payloads=[{"user_id": "u1"}, {"user_id": "u2"}],
            ids=["f1", "f2"],
        )
        results = store.search(query="", vectors=[[0.1] * 8], top_k=5, filters={"user_id": "u1"})
        assert [r.id for r in results] == ["f1"]

    def test_real_chroma_local_selected_with_filter_requirement(self, tmp_path):
        pytest.importorskip("chromadb")
        switcher = VectorStoreSwitcher()
        collection = f"switch_chroma_{uuid.uuid4().hex[:8]}"
        outcome = switcher.switch(
            {
                "version": 2,
                "provider": "chroma",
                "config": {
                    "collection_name": collection,
                    "path": str(tmp_path / "chroma_store"),
                },
                # Chroma's mem0 profile declares filters but not batch-update/explicit dims.
                "required_features": [FEATURE_FILTERS],
            }
        )
        assert outcome.success and outcome.degraded is False
        store = switcher.create_store()
        store.insert(
            vectors=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            payloads=[{"user_id": "u1"}, {"user_id": "u2"}],
            ids=["c1", "c2"],
        )
        results = store.search(query="", vectors=[[0.1, 0.2, 0.3]], top_k=5, filters={"user_id": "u1"})
        assert [r.id for r in results] == ["c1"]

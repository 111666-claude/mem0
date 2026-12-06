import importlib.metadata

__version__ = importlib.metadata.version("mem0ai")

from mem0.client.main import AsyncMemoryClient, MemoryClient  # noqa
from mem0.memory.main import AsyncMemory, Memory  # noqa
from mem0.vector_stores.switching import (  # noqa
    CancellationToken,
    CapabilityRegistry,
    CapabilityRequirements,
    SwitchOutcome,
    SwitchStatus,
    StoreCapabilities,
    UnsupportedSwitchConfigVersion,
    VectorStoreSwitcher,
    probe_vector_store,
    switch_vector_store_config,
)

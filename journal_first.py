"""Compatibility shim for the standalone journal-first contract module.

The journal-first transaction core lives in :mod:`mem0.memory.journal_first`
and is integrated into :mod:`mem0.memory.main`. This root-level re-export
allows the reference contract suite (which imports ``journal_first`` directly,
as published with mem0 issue #7982) to run against the in-package port.
"""

from mem0.memory.journal_first import (  # noqa: F401
    APPLIED,
    CANCELLED,
    FAILED,
    PENDING,
    JournalFirstMemory,
    ScopeLocks,
)

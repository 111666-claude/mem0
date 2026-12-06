"""Runtime authentication pipeline mode.

The default auth path is switched *only* after the legacy-key migration has
fully validated and committed its data changes (see ``key_migration``). The
mode is stored in the existing ``settings`` key-value table and read on every
authentication decision, so flipping it — including a rollback — takes effect
on the next request without restarting the process or redeploying.

Modes:

* ``legacy``         — the pre-migration pipeline: ``m0sk_`` keys resolve to
                      their owner User and authorization is role-based. This is
                      also the rollback target; old clients keep working.
* ``compatibility`` — the unified project/scope pipeline. New ``m0pk_`` keys
                      and migrated keys use their binding/scopes; unmigrated
                      legacy keys get an explicit, bounded degraded grant
                      (``LEGACY_COMPAT_SCOPES``) and are flagged in logs.
* ``enforced``      — only keys with a valid project binding and explicit
                      scopes authenticate through the new pipeline; unmigrated
                      legacy keys and unknown key versions are rejected.
"""

from __future__ import annotations

import logging

from models import Settings

logger = logging.getLogger("server.auth_mode")

AUTH_MODE_SETTING_KEY = "api_key_auth_mode"

MODE_LEGACY = "legacy"
MODE_COMPATIBILITY = "compatibility"
MODE_ENFORCED = "enforced"

VALID_MODES: tuple[str, ...] = (MODE_LEGACY, MODE_COMPATIBILITY, MODE_ENFORCED)

#: Shipped default for a database with no explicit setting: preserve the old
#: behavior until the migration is validated and committed.
DEFAULT_AUTH_MODE = MODE_LEGACY


def normalize_mode(mode: str | None) -> str | None:
    if mode is None:
        return None
    normalized = mode.strip().lower()
    return normalized if normalized in VALID_MODES else None


def get_auth_mode(db) -> str:
    """Return the current mode for a session. Unknown/corrupt values fall back
    to ``legacy`` (the safe rollback behavior) and are logged."""
    try:
        row = db.get(Settings, AUTH_MODE_SETTING_KEY)
    except Exception:  # pragma: no cover - defensive against partial schemas
        logger.warning("Unable to read auth mode from settings; defaulting to legacy.", exc_info=True)
        return DEFAULT_AUTH_MODE
    if row is None or not row.value:
        return DEFAULT_AUTH_MODE
    mode = normalize_mode(row.value)
    if mode is None:
        logger.warning("Unknown auth mode %r in settings; falling back to legacy.", row.value)
        return DEFAULT_AUTH_MODE
    return mode


def set_auth_mode(db, mode: str, *, commit: bool = True) -> str:
    """Upsert the mode setting. Caller controls the transaction when the mode
    flip must be atomic with a migration commit."""
    normalized = normalize_mode(mode)
    if normalized is None:
        raise ValueError(f"Invalid auth mode {mode!r}; expected one of {VALID_MODES}")
    row = db.get(Settings, AUTH_MODE_SETTING_KEY)
    if row is None:
        row = Settings(key=AUTH_MODE_SETTING_KEY, value=normalized)
        db.add(row)
    else:
        row.value = normalized
    if commit:
        db.commit()
    return normalized

"""Project/scope model for API-key authorization.

A project-bound API key carries an explicit set of scopes (see ``SCOPE_*``).
Authorization is always decided by the single authentication pipeline in
``auth.authenticate``: key parsing -> row resolution -> project binding ->
scope attachment. Route dependencies then only ask "does the published
principal hold this scope?".

Two special principals are deliberately *not* modelled as scoped keys:

* the ``ADMIN_API_KEY`` environment escape hatch and ``AUTH_DISABLED`` mode
  publish the wildcard scope (operator bootstrap / local development);
* a User with the ``admin`` role (dashboard JWT) receives the wildcard scope.

Legacy ``m0sk_`` keys that predate projects are migrated into a bounded
agent scope bundle (``LEGACY_COMPAT_SCOPES``); they never inherit the
control-plane scopes, so migration and rotation cannot widen their access.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

# --- Data plane -----------------------------------------------------------
SCOPE_MEMORIES_READ = "memories:read"  # list/get/history of memories
SCOPE_MEMORIES_WRITE = "memories:write"  # create/update memories
SCOPE_MEMORIES_DELETE = "memories:delete"  # delete one or all memories
SCOPE_SEARCH_EXECUTE = "search:execute"  # POST /search
SCOPE_ENTITIES_READ = "entities:read"  # GET /entities
SCOPE_ENTITIES_DELETE = "entities:delete"  # DELETE /entities/{type}/{id}

# --- Configuration / observability ---------------------------------------
SCOPE_CONFIG_READ = "config:read"  # GET /configure*, /configure/providers
SCOPE_CONFIG_WRITE = "config:write"  # POST /configure
SCOPE_REQUESTS_READ = "requests:read"  # GET /requests (audit log)

# --- Management plane ------------------------------------------------------
SCOPE_API_KEYS_MANAGE = "api-keys:manage"  # /api-keys CRUD + rotation
SCOPE_PROJECTS_READ = "projects:read"  # list/read projects
SCOPE_PROJECTS_MANAGE = "projects:manage"  # create/delete projects
SCOPE_MIGRATION_MANAGE = "migration:manage"  # /migration/* runtime switch

#: Explicit administrative scope. Held by wildcard principals; a scoped key
#: may only receive it if an administrator explicitly grants it.
SCOPE_ADMIN = "admin"

#: Wildcard. ``Principal.has_scope`` treats it as holding every scope.
WILDCARD_SCOPE = "*"

#: Every concrete scope a project key may be granted through the API.
KNOWN_SCOPES: frozenset[str] = frozenset(
    {
        SCOPE_MEMORIES_READ,
        SCOPE_MEMORIES_WRITE,
        SCOPE_MEMORIES_DELETE,
        SCOPE_SEARCH_EXECUTE,
        SCOPE_ENTITIES_READ,
        SCOPE_ENTITIES_DELETE,
        SCOPE_CONFIG_READ,
        SCOPE_CONFIG_WRITE,
        SCOPE_REQUESTS_READ,
        SCOPE_API_KEYS_MANAGE,
        SCOPE_PROJECTS_READ,
        SCOPE_PROJECTS_MANAGE,
        SCOPE_MIGRATION_MANAGE,
        SCOPE_ADMIN,
    }
)

#: Scopes granted to legacy keys after (or during) migration. This is the
#: ordinary agent data-plane surface: memory CRUD/search plus entity and
#: redacted-config reads. It deliberately excludes every control-plane scope
#: (configuration writes, request logs, entity deletion, key/project/migration
#: management) so a migrated old key cannot reach routes it could not safely
#: use through the new pipeline.
LEGACY_COMPAT_SCOPES: frozenset[str] = frozenset(
    {
        SCOPE_MEMORIES_READ,
        SCOPE_MEMORIES_WRITE,
        SCOPE_MEMORIES_DELETE,
        SCOPE_SEARCH_EXECUTE,
        SCOPE_ENTITIES_READ,
        SCOPE_CONFIG_READ,
        SCOPE_PROJECTS_READ,
    }
)

#: Default scopes for newly created project keys when the caller does not
#: specify an explicit set.
DEFAULT_PROJECT_KEY_SCOPES: frozenset[str] = LEGACY_COMPAT_SCOPES

#: Scopes implied by a dashboard user's role. Only the admin role exists in
#: the self-hosted product (registration closes after the first admin and a
#: partial unique index allows exactly one admin); members get the agent bundle.
ROLE_SCOPES: dict[str, frozenset[str]] = {
    "admin": frozenset({WILDCARD_SCOPE}),
    "member": LEGACY_COMPAT_SCOPES,
}


def scopes_for_role(role: str | None) -> frozenset[str]:
    return ROLE_SCOPES.get((role or "member").lower(), LEGACY_COMPAT_SCOPES)


def normalize_scopes(raw: Sequence[str] | Iterable[str] | None) -> list[str]:
    """Validate and dedupe a scope list for storage.

    Unknown scope names are dropped (they can never authorize anything) while
    ``*`` is preserved as the explicit wildcard. Order is stable so stored
    JSON and test assertions are predictable.
    """
    if not raw:
        return []
    seen: set[str] = set()
    normalized: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        scope = item.strip().lower()
        if not scope or scope in seen:
            continue
        if scope == WILDCARD_SCOPE or scope in KNOWN_SCOPES:
            seen.add(scope)
            normalized.append(scope)
    return normalized


def encode_scopes(scopes: Sequence[str] | None) -> str | None:
    normalized = normalize_scopes(scopes)
    return json.dumps(normalized, separators=(",", ":")) if normalized else None


def decode_scopes(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    return normalize_scopes([str(item) for item in parsed])


def scope_label(scopes: Sequence[str]) -> str:
    return ", ".join(scopes) if scopes else "(none)"

import hashlib
import logging
import os
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from auth_mode import MODE_LEGACY, get_auth_mode
from db import SessionLocal
from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from models import APIKey, Project, RefreshTokenJti, User
from passlib.context import CryptContext
from scopes import (
    LEGACY_COMPAT_SCOPES,
    WILDCARD_SCOPE,
    decode_scopes,
    scopes_for_role,
)
from sqlalchemy import select, update
from sqlalchemy.orm import Session

JWT_SECRET = os.environ.get("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
REFRESH_TOKEN_EXPIRE_DAYS = 30
ADMIN_API_KEY = os.environ.get("ADMIN_API_KEY", "")
AUTH_DISABLED = os.environ.get("AUTH_DISABLED", "").lower() in {"1", "true", "yes", "on"}

#: Rotation grace window for a superseded key. Short by design: long enough
#: for in-flight clients to pick up the replacement, short enough that a
#: leaked old credential stops working quickly. Override with
#: KEY_ROTATION_GRACE_SECONDS (tests and operators can pass grace_seconds per
#: rotation as well).
ROTATION_GRACE_SECONDS = int(os.environ.get("KEY_ROTATION_GRACE_SECONDS", "300"))

#: Key scheme tags. The first five characters identify the key generation and
#: therefore the key version; the stored ``key_version`` column is the
#: authoritative record for rows.
KEY_SCHEME_V1 = "m0sk_"  # legacy per-user key
KEY_SCHEME_V2 = "m0pk_"  # project-bound, scope-managed key
KEY_VERSION_V1 = "v1"
KEY_VERSION_V2 = "v2"
KEY_VERSION_UNKNOWN = "unknown"

logger = logging.getLogger("server.auth")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)


def dummy_verify_password() -> None:
    """Burn the same bcrypt cycles as a real verify so login timing doesn't leak whether an email exists."""
    pwd_context.dummy_verify()


def generate_api_key() -> tuple[str, str, str]:
    """Generate a legacy v1 key. Returns (full_key, prefix, key_hash).

    The plaintext is returned exactly once to the caller (shown in the
    creation response); only the bcrypt hash and the 12-char lookup prefix are
    persisted.
    """
    raw = secrets.token_urlsafe(32)
    full_key = f"{KEY_SCHEME_V1}{raw}"
    prefix = full_key[:12]
    key_hash = pwd_context.hash(full_key)
    return full_key, prefix, key_hash


def generate_key_material(version: str = KEY_VERSION_V2) -> "KeyMaterial":
    """Generate key material for either scheme.

    Returns the plaintext (for the one-time creation response), the lookup
    prefix, the bcrypt hash, and the SHA-256 fingerprint used by logs.
    """
    scheme = KEY_SCHEME_V2 if version == KEY_VERSION_V2 else KEY_SCHEME_V1
    raw = secrets.token_urlsafe(32)
    full_key = f"{scheme}{raw}"
    return KeyMaterial(
        full_key=full_key,
        prefix=full_key[:12],
        key_hash=pwd_context.hash(full_key),
        fingerprint=key_fingerprint(full_key),
        key_version=version if version == KEY_VERSION_V2 else KEY_VERSION_V1,
    )


@dataclass(frozen=True)
class KeyMaterial:
    full_key: str
    prefix: str
    key_hash: str
    fingerprint: str
    key_version: str


def key_fingerprint(plain_key: str) -> str:
    """Irreversible identifier for a credential: SHA-256 hex.

    Safe to write to request logs and audit rows; it cannot be reversed into
    the key and is stable across logs for the same credential.
    """
    return hashlib.sha256(plain_key.encode("utf-8")).hexdigest()


def classify_key_version(plain_key: str) -> str:
    """Classify a presented key by its scheme tag."""
    if plain_key.startswith(KEY_SCHEME_V2):
        return KEY_VERSION_V2
    if plain_key.startswith(KEY_SCHEME_V1):
        return KEY_VERSION_V1
    return KEY_VERSION_UNKNOWN


def verify_api_key_hash(plain_key: str, hashed: str) -> bool:
    return pwd_context.verify(plain_key, hashed)


def _get_secret() -> str:
    if not JWT_SECRET:
        raise HTTPException(status_code=500, detail="JWT_SECRET is not configured.")
    return JWT_SECRET


def create_access_token(user_id: str, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {"sub": user_id, "role": role, "exp": expire, "type": "access"}
    return jwt.encode(payload, _get_secret(), algorithm=JWT_ALGORITHM)


def create_refresh_token(user_id: str, db: Session) -> str:
    expire = datetime.now(timezone.utc) + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    jti = uuid.uuid4()
    db.add(RefreshTokenJti(jti=jti, user_id=uuid.UUID(user_id), expires_at=expire))
    db.commit()
    payload = {"sub": user_id, "exp": expire, "jti": str(jti), "type": "refresh"}
    return jwt.encode(payload, _get_secret(), algorithm=JWT_ALGORITHM)


def consume_refresh_jti(jti: str, db: Session) -> None:
    """Atomically mark a refresh token's jti as used. Raises 401 if missing, already used, or expired.

    The conditional UPDATE closes the read-check-write race: concurrent replays of the same
    token race on a single row, so at most one update affects a row and the rest see rowcount 0.
    """
    try:
        jti_uuid = uuid.UUID(jti)
    except (TypeError, ValueError):
        raise HTTPException(status_code=401, detail="Refresh token is no longer valid.")
    now = datetime.now(timezone.utc)
    result = db.execute(
        update(RefreshTokenJti)
        .where(
            RefreshTokenJti.jti == jti_uuid,
            RefreshTokenJti.used_at.is_(None),
            RefreshTokenJti.expires_at > now,
        )
        .values(used_at=now)
    )
    if result.rowcount == 0:
        raise HTTPException(status_code=401, detail="Refresh token is no longer valid.")
    db.commit()


def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, _get_secret(), algorithms=[JWT_ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")


bearer_scheme = HTTPBearer(auto_error=False)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _mark_auth_type(request: Request, auth_type: str) -> None:
    request.state.auth_type = auth_type


@dataclass(frozen=True)
class Principal:
    """The authenticated request identity published on ``request.state``.

    A Principal is constructed only after the full key parsing -> resolution ->
    project binding -> scope attachment chain succeeds for a currently valid
    credential. Route guards and handlers must treat this as the sole identity
    authority for scope decisions.
    """

    auth_type: str
    scopes: frozenset[str]
    user: User | None = None
    key_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    key_version: str | None = None
    fingerprint: str | None = None
    mode: str = MODE_LEGACY
    degraded: bool = False
    rotation_grace: bool = False

    @property
    def is_wildcard(self) -> bool:
        return WILDCARD_SCOPE in self.scopes

    def has_scope(self, scope: str) -> bool:
        return self.is_wildcard or scope in self.scopes

    def has_all_scopes(self, scopes) -> bool:
        return all(self.has_scope(scope) for scope in scopes)


def publish_principal(request: Request, principal: Principal) -> None:
    """Publish the validated identity on the request state.

    Only this function writes identity fields; it is called once, at the end of
    successful authentication. The request-log middleware reads the irreversible
    identifiers from here.
    """
    request.state.principal = principal
    request.state.auth_type = principal.auth_type
    request.state.api_key_id = principal.key_id
    request.state.key_fingerprint = principal.fingerprint
    request.state.project_id = principal.project_id
    request.state.auth_degraded = principal.degraded
    request.state.rotation_grace = principal.rotation_grace


def principal_for_request(request: Request, user: User | None = None) -> Principal:
    """Return the published principal, deriving a fallback from an injected User.

    The fallback exists for unit tests that override ``require_auth``/
    ``verify_auth`` on a standalone router without running the full pipeline.
    """
    principal = getattr(request.state, "principal", None)
    if isinstance(principal, Principal):
        return principal
    auth_type = getattr(request.state, "auth_type", "none")
    if user is not None:
        return Principal(
            auth_type=auth_type or "bearer",
            user=user,
            scopes=scopes_for_role(getattr(user, "role", None)),
        )
    if auth_type in {"admin_api_key", "disabled"}:
        return Principal(auth_type=auth_type, scopes=frozenset({WILDCARD_SCOPE}))
    return Principal(auth_type=auth_type, scopes=frozenset())


def ensure_scopes(principal: Principal, *required: str) -> None:
    """Raise 403 (existing ``{"detail": ...}`` shape) if any scope is missing."""
    missing = [scope for scope in required if not principal.has_scope(scope)]
    if missing:
        logger.warning(
            "Scope denial auth_type=%s key_fp=%s required=%s missing=%s degraded=%s",
            principal.auth_type,
            (principal.fingerprint or "-")[:16],
            ",".join(required),
            ",".join(missing),
            principal.degraded,
        )
        raise HTTPException(
            status_code=403,
            detail=f"Insufficient permissions. Required scope(s): {', '.join(missing)}.",
        )


def require_scope(*scopes: str):
    """FastAPI dependency factory: run the single authentication pipeline and
    enforce that the published principal holds every required scope."""

    async def _dependency(
        request: Request,
        user: User | None = Depends(verify_auth),
    ) -> Principal:
        principal = principal_for_request(request, user)
        ensure_scopes(principal, *scopes)
        return principal

    return _dependency


def _get_default_user(db: Session) -> User | None:
    return db.scalar(select(User).order_by(User.created_at.asc()))


def _resolve_user_from_jwt(token: str, db: Session) -> User:
    payload = decode_token(token)
    if payload.get("type") != "access":
        raise HTTPException(status_code=401, detail="Invalid token type.")
    user = db.get(User, payload.get("sub"))
    if user is None:
        raise HTTPException(status_code=401, detail="User not found.")
    return user


def _as_utc(value: datetime | None) -> datetime | None:
    """Normalize a stored datetime to timezone-aware UTC.

    Production Postgres ``timestamptz`` returns aware values; SQLite (used by
    tests) returns naive values that represent UTC because every write uses
    ``datetime.now(timezone.utc)``. Treating naive as UTC keeps comparisons
    correct on both backends.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _key_currently_valid(candidate: APIKey, now: datetime) -> tuple[bool, bool]:
    """Return (valid, in_rotation_grace) for a matched key row.

    A revoked key, an expired key, or a rotated key whose grace window has
    elapsed is not a currently valid credential.
    """
    if candidate.revoked_at is not None:
        return False, False
    expires_at = _as_utc(candidate.expires_at)
    if expires_at is not None and expires_at <= now:
        return False, False
    if candidate.rotated_at is not None:
        grace_until = _as_utc(candidate.grace_until)
        if grace_until is None or grace_until <= now:
            return False, False
        return True, True
    return True, False


def _scopes_for_key_row(row: APIKey, mode: str, owner_role: str, *, degraded_binding: bool) -> tuple[frozenset[str], bool]:
    """Resolve the effective scopes for an authorized key row under ``mode``.

    Returns (scopes, degraded). The key *scheme* decides the path:

    * ``v2`` project keys (``m0pk_``) are always scope-driven, even in legacy
      mode — they are new-client credentials with no old-behavior equivalent;
    * ``v1`` legacy keys (``m0sk_``) follow the mode: ``legacy`` restores the
      exact role-based behavior (rollback), ``compatibility`` applies migrated
      scopes or the bounded degraded grant, and ``enforced`` requires binding.
    """
    if row.key_version == KEY_VERSION_V2:
        if row.project_id is None:
            # Defensive: a v2 row without binding cannot happen via the API but
            # can exist in a partially migrated database.
            if mode == "enforced":
                raise HTTPException(
                    status_code=401,
                    detail="API key is not bound to a project. Run the API key migration.",
                )
            return LEGACY_COMPAT_SCOPES, True
        scopes = frozenset(decode_scopes(row.scopes)) or LEGACY_COMPAT_SCOPES
        return scopes, degraded_binding or row.migration_status == "degraded"

    # Legacy v1 credential.
    if mode == MODE_LEGACY:
        # Exact pre-migration behavior: the key acts as its owner user and
        # authorization is role-based, regardless of migration columns left on
        # the row. This is what makes rollback immediate and complete.
        return scopes_for_role(owner_role), False

    if mode == "compatibility":
        if row.project_id is not None and row.scopes:
            scopes = frozenset(decode_scopes(row.scopes)) or LEGACY_COMPAT_SCOPES
            return scopes, row.migration_status == "degraded"
        # Unconverted legacy key during the migration window: keep the old
        # client working on the bounded agent surface, explicitly degraded.
        return LEGACY_COMPAT_SCOPES, True

    # enforced: no implicit legacy grant.
    if row.project_id is not None and row.scopes and row.migration_status != "degraded":
        return frozenset(decode_scopes(row.scopes)), False
    raise HTTPException(
        status_code=401,
        detail="Legacy API key is not bound to a project. Run the API key migration or rotate the key.",
    )


def _resolve_api_key_principal(key: str, fingerprint: str, db: Session) -> Principal:
    """Parse -> match -> validate -> bind project -> attach scopes.

    This is the key half of the single authentication decision. It raises
    401/403 on any failure and never returns a principal for a credential that
    is not currently valid.
    """
    version_scheme = classify_key_version(key)
    prefix = key[:12] if len(key) >= 12 else key
    candidates = (
        db.execute(select(APIKey).where(APIKey.key_prefix == prefix)).scalars().all()
    )

    matched: APIKey | None = None
    for candidate in candidates:
        if verify_api_key_hash(key, candidate.key_hash):
            matched = candidate
            break

    if matched is None:
        if version_scheme == KEY_VERSION_UNKNOWN:
            # Unknown key version/scheme: reject explicitly with a stable,
            # searchable message and log only the irreversible fingerprint.
            logger.warning(
                "Rejected API key with unknown version scheme (fingerprint=%s)",
                fingerprint[:16],
            )
            raise HTTPException(
                status_code=401,
                detail=(
                    "Invalid API key: unsupported key version. "
                    "Use a current m0sk_ (legacy) or m0pk_ (project) key."
                ),
            )
        raise HTTPException(status_code=401, detail="Invalid API key.")

    now = datetime.now(timezone.utc)
    valid, in_grace = _key_currently_valid(matched, now)
    if not valid:
        # Generic failure: do not reveal whether the key was rotated/revoked.
        logger.info(
            "Rejected inactive API key id=%s fingerprint=%s",
            matched.id,
            fingerprint[:16],
        )
        raise HTTPException(status_code=401, detail="Invalid API key.")

    owner = db.get(User, matched.created_by)
    if owner is None:
        raise HTTPException(status_code=401, detail="API key owner not found.")

    # Record usage on the presented credential (not the grace successor).
    matched.last_used_at = now
    db.commit()

    # Rotation compatibility: during the short grace window the old key is
    # authorized with its active successor's project/scopes. It can therefore
    # never exercise authority the replacement does not have. If the successor
    # is missing/revoked, fall back to the old row's own (mode-bounded) grant.
    auth_row = matched
    rotation_grace = False
    if in_grace and matched.rotated_to_id is not None:
        successor = db.get(APIKey, matched.rotated_to_id)
        if (
            successor is not None
            and successor.revoked_at is None
            and (_as_utc(successor.expires_at) is None or _as_utc(successor.expires_at) > now)
        ):
            auth_row = successor
            rotation_grace = True

    mode = get_auth_mode(db)

    # Project binding validation for the row that drives authorization.
    degraded_binding = False
    project_id = auth_row.project_id
    if project_id is not None:
        project = db.get(Project, project_id)
        if project is None:
            if mode == "enforced":
                raise HTTPException(status_code=401, detail="API key project binding is invalid.")
            degraded_binding = True
            project_id = None
    elif auth_row.key_version == KEY_VERSION_V2:
        # v2 keys must be bound; the scope resolver below handles the fallback.
        degraded_binding = True

    scopes, degraded = _scopes_for_key_row(
        auth_row, mode, owner.role, degraded_binding=degraded_binding
    )
    if rotation_grace:
        # The grace credential inherits the successor's authority exactly;
        # mark degradation only if the successor itself is degraded.
        degraded = degraded or auth_row.migration_status == "degraded"

    return Principal(
        auth_type="api_key",
        scopes=scopes,
        user=owner,
        key_id=matched.id,
        project_id=project_id,
        key_version=matched.key_version,
        fingerprint=fingerprint,
        mode=mode,
        degraded=degraded,
        rotation_grace=rotation_grace,
    )


async def authenticate(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_api_key: str | None = Depends(api_key_header),
) -> Principal:
    """The single authentication decision for every protected request.

    Runs the appropriate credential branch and publishes exactly one
    :class:`Principal` on ``request.state`` after full validation. Returns the
    principal; ``verify_auth`` adapts it to the historical ``User | None``
    contract used by existing route handlers.
    """
    if credentials is not None:
        _mark_auth_type(request, "bearer")
        with SessionLocal() as db:
            user = _resolve_user_from_jwt(credentials.credentials, db)
            principal = Principal(
                auth_type="bearer",
                user=user,
                scopes=scopes_for_role(user.role),
                mode=MODE_LEGACY,
            )
        publish_principal(request, principal)
        return principal

    if x_api_key is not None:
        fingerprint = key_fingerprint(x_api_key)
        # Publish the irreversible identifier early so failed-attempt logs can
        # correlate without ever touching the plaintext.
        request.state.key_fingerprint = fingerprint

        if ADMIN_API_KEY and secrets.compare_digest(x_api_key, ADMIN_API_KEY):
            _mark_auth_type(request, "admin_api_key")
            principal = Principal(
                auth_type="admin_api_key",
                scopes=frozenset({WILDCARD_SCOPE}),
                fingerprint=fingerprint,
                mode=MODE_LEGACY,
            )
            publish_principal(request, principal)
            return principal

        _mark_auth_type(request, "api_key")
        with SessionLocal() as db:
            principal = _resolve_api_key_principal(x_api_key, fingerprint, db)
        publish_principal(request, principal)
        return principal

    if AUTH_DISABLED:
        _mark_auth_type(request, "disabled")
        principal = Principal(
            auth_type="disabled",
            scopes=frozenset({WILDCARD_SCOPE}),
            mode=MODE_LEGACY,
        )
        publish_principal(request, principal)
        return principal

    raise HTTPException(
        status_code=401,
        detail="Authentication required. Provide a Bearer token or X-API-Key header.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def verify_auth(
    request: Request,
    principal: Principal = Depends(authenticate),
) -> User | None:
    """Historical contract: authenticate and return the resolved User (or None
    for the env-admin / auth-disabled bootstrap branches)."""
    return principal.user


def _resolve_user_from_api_key(key: str, db: Session) -> User:
    """Backward-compatible wrapper around the unified key pipeline.

    Older callers and tests used this helper directly. It runs the same
    parse -> validate -> bind -> scope chain and returns the owning User;
    authorization beyond identity is decided by the published Principal.
    """
    principal = _resolve_api_key_principal(key, key_fingerprint(key), db)
    return principal.user


async def require_auth(
    request: Request,
    user: User | None = Depends(verify_auth),
) -> User:
    """Like verify_auth but guarantees a non-None User. Use for endpoints that require auth."""
    if user is None:
        if getattr(request.state, "auth_type", "none") in {"admin_api_key", "disabled"}:
            with SessionLocal() as db:
                default_user = _get_default_user(db)
            if default_user is not None:
                return default_user
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


_BOOTSTRAP_ADMIN = User(
    id=uuid.UUID(int=0), name="admin_api_key", email="", password_hash="", role="admin", created_at=datetime.min.replace(tzinfo=timezone.utc),
)


async def require_admin(
    request: Request,
    user: User | None = Depends(verify_auth),
) -> User:
    """Require administrative authority.

    The unified principal is authoritative: wildcard principals (admin JWT,
    ``ADMIN_API_KEY``, ``AUTH_DISABLED``) and keys explicitly granted the
    ``admin`` scope pass. A project key with narrow scopes owned by an admin
    user does *not* pass merely because of the owner's role — scope checks are
    enforced at the shared guard. The legacy role-based path remains as a
    fallback for standalone-router tests that override ``verify_auth``.

    ``ADMIN_API_KEY`` and ``AUTH_DISABLED`` callers are treated as admin even
    when the users table is empty (fresh-deploy bootstrap).
    """
    auth_type = getattr(request.state, "auth_type", "none")
    principal = getattr(request.state, "principal", None)

    if isinstance(principal, Principal):
        if principal.is_wildcard or principal.has_scope("admin"):
            if user is not None:
                return user
            if auth_type in {"admin_api_key", "disabled"}:
                with SessionLocal() as db:
                    default_user = _get_default_user(db)
                if default_user is not None:
                    if default_user.role != "admin":
                        raise HTTPException(status_code=403, detail="Admin role required.")
                    return default_user
                return _BOOTSTRAP_ADMIN
            raise HTTPException(status_code=403, detail="Admin role required.")
        raise HTTPException(status_code=403, detail="Admin role required.")

    # Fallback: authentication was replaced by a dependency override.
    if user is None:
        if auth_type in {"admin_api_key", "disabled"}:
            with SessionLocal() as db:
                default_user = _get_default_user(db)
            if default_user is not None:
                if default_user.role != "admin":
                    raise HTTPException(status_code=403, detail="Admin role required.")
                return default_user
            return _BOOTSTRAP_ADMIN
        raise HTTPException(status_code=401, detail="Authentication required.")
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin role required.")
    return user

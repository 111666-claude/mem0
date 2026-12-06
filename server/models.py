import uuid
from datetime import datetime, timezone

from db import Base
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> uuid.UUID:
    return uuid.uuid4()


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=_new_uuid)
    name: Mapped[str] = mapped_column(String(255))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(String(20), default="admin")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Project(Base):
    """A trust boundary that owns a set of scoped API keys.

    Legacy ``m0sk_`` keys are bound to a project during migration; new keys are
    created against a project explicitly. Memories themselves remain addressed
    by user/agent/run identifiers inside the vector store; the project is the
    authorization and auditing unit for API credentials.
    """

    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=_new_uuid)
    name: Mapped[str] = mapped_column(String(255))
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    created_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )

    api_keys: Mapped[list["APIKey"]] = relationship(back_populates="project")


class APIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=_new_uuid)
    key_prefix: Mapped[str] = mapped_column(String(12))
    key_hash: Mapped[str] = mapped_column(Text)
    #: SHA-256 hex of the full plaintext key. Irreversible and safe to write
    #: into request logs / audit trails; the plaintext key is never persisted
    #: or logged.
    key_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    label: Mapped[str] = mapped_column(String(255))
    created_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # --- Project/scope migration (revision 007) ---------------------------
    #: Key format/schema version. "v1" is the legacy ``m0sk_`` per-user key;
    #: "v2" is a project-bound ``m0pk_`` key with an explicit scope list.
    key_version: Mapped[str] = mapped_column(String(8), nullable=False, default="v1", server_default="v1")
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), nullable=True, index=True
    )
    #: JSON-encoded list of scope strings (see scopes.py). NULL for legacy
    #: rows that have not been migrated yet.
    scopes: Mapped[str | None] = mapped_column(Text, nullable=True)
    #: Migration outcome for v1 rows processed by the migration service:
    #: "converted" (bound to a project with a validated scope set) or
    #: "degraded" (could not be safely converted; runtime uses the bounded
    #: legacy compatibility grant instead of guessing a binding).
    migration_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    #: Optional absolute expiry for the credential.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # --- Rotation grace window --------------------------------------------
    #: Set when this key was superseded by a rotation. The key remains valid
    #: until ``grace_until`` so old clients can finish rolling over.
    rotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    grace_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    #: The new key that replaced this one. During the grace window the old key
    #: is authorized with the successor's project/scopes so rotation can never
    #: widen permissions.
    rotated_to_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL"), nullable=True
    )

    project: Mapped["Project | None"] = relationship(back_populates="api_keys", foreign_keys=[project_id])


class RequestLog(Base):
    __tablename__ = "request_logs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=_new_uuid)
    method: Mapped[str] = mapped_column(String(16))
    path: Mapped[str] = mapped_column(String(512))
    status_code: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)
    auth_type: Mapped[str] = mapped_column(String(32), default="none")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    # --- Irreversible identity only (revision 007) ------------------------
    #: Primary key of the API key that authenticated the request, when the
    #: caller used a database key. A UUID is an identifier, not a secret.
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("api_keys.id", ondelete="SET NULL"), nullable=True
    )
    #: SHA-256 fingerprint of the presented credential. Used for audit
    #: correlation when the key row is absent (e.g. legacy env key attempts
    #: or rejected credentials); never the raw key.
    key_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    project_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("projects.id", ondelete="SET NULL"), nullable=True
    )
    #: True when the request was served through an explicit degradation path
    #: (unconverted legacy key, unknown client version, etc.).
    degraded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")


class RefreshTokenJti(Base):
    __tablename__ = "refresh_token_jtis"

    jti: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=_new_uuid)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Settings(Base):
    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(255), primary_key=True)
    value: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
    )

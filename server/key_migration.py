"""Legacy API-key -> project/scope migration and key rotation.

The migration is a deliberate, validated transaction:

1. Every legacy ``v1`` key row is inspected. Rows whose owner User exists are
   bound to a per-owner "Legacy keys" project and receive the bounded
   ``LEGACY_COMPAT_SCOPES`` bundle. Rows that cannot be safely converted (owner
   missing, unknown key version) are recorded as ``degraded`` and left
   unbound; the runtime then applies the explicit degraded grant instead of
   guessing a binding.
2. All row changes and the auth-mode flip are committed together. The default
   authentication path switches to the unified pipeline only after that
   commit succeeds.
3. Rollback is ``set_auth_mode(MODE_LEGACY)`` — a settings row read on every
   request, so it takes effect immediately without a restart.

Rotation creates a successor ``v2`` project key and puts the old key into a
short grace window linked to the successor; authorization during the window is
derived from the successor (see ``auth._resolve_api_key_principal``), so the
old credential can never outlive or out-scope its replacement.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from auth import (
    KEY_VERSION_V1,
    KEY_VERSION_V2,
    ROTATION_GRACE_SECONDS,
    KeyMaterial,
    generate_key_material,
)
from auth_mode import (
    MODE_COMPATIBILITY,
    MODE_ENFORCED,
    MODE_LEGACY,
    get_auth_mode,
    set_auth_mode,
)
from models import APIKey, Project, User
from scopes import (
    DEFAULT_PROJECT_KEY_SCOPES,
    LEGACY_COMPAT_SCOPES,
    decode_scopes,
    encode_scopes,
    normalize_scopes,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

logger = logging.getLogger("server.key_migration")

STATUS_CONVERTED = "converted"
STATUS_DEGRADED = "degraded"
STATUS_SKIPPED = "skipped"
STATUS_ALREADY_BOUND = "already_bound"


class MigrationError(RuntimeError):
    """Raised when migration cannot be validated/committed safely."""


@dataclass
class MigrationItem:
    key_id: str
    key_prefix: str
    status: str
    reason: str | None = None
    project_id: str | None = None
    scopes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MigrationReport:
    mode_before: str
    mode_after: str | None
    dry_run: bool
    total_keys: int = 0
    converted: int = 0
    already_bound: int = 0
    degraded: int = 0
    skipped: int = 0
    projects_created: int = 0
    committed: bool = False
    items: list[MigrationItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_before": self.mode_before,
            "mode_after": self.mode_after,
            "dry_run": self.dry_run,
            "total_keys": self.total_keys,
            "converted": self.converted,
            "already_bound": self.already_bound,
            "degraded": self.degraded,
            "skipped": self.skipped,
            "projects_created": self.projects_created,
            "committed": self.committed,
            "items": [item.to_dict() for item in self.items],
        }


def slugify(name: str) -> str:
    out = []
    for ch in name.strip().lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in {" ", "-", "_"}:
            out.append("-")
    slug = "".join(out).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return slug[:64] or "project"


def get_or_create_legacy_project(db: Session, owner: User) -> tuple[Project, bool]:
    """Return the stable per-owner legacy project and whether it was created."""
    slug = f"legacy-{owner.id.hex[:12]}"
    existing = db.scalar(select(Project).where(Project.slug == slug))
    if existing is not None:
        return existing, False
    project = Project(
        name=f"Legacy API keys — {owner.name or owner.email or owner.id.hex[:8]}",
        slug=slug,
        created_by=owner.id,
    )
    db.add(project)
    db.flush()
    return project, True


def ensure_legacy_project(db: Session, owner: User) -> Project:
    project, _created = get_or_create_legacy_project(db, owner)
    return project


def create_project(db: Session, *, name: str, created_by: uuid.UUID, slug: str | None = None) -> Project:
    base = slugify(slug or name)
    candidate = slug or f"{base}-{uuid.uuid4().hex[:8]}"
    candidate = candidate[:128]
    if db.scalar(select(Project).where(Project.slug == candidate)) is not None:
        candidate = f"{base}-{uuid.uuid4().hex[:8]}"[:128]
    project = Project(name=name.strip()[:255], slug=candidate, created_by=created_by)
    db.add(project)
    db.flush()
    return project


def migration_status(db: Session) -> dict[str, Any]:
    """Summarize the migration state for the status endpoint."""
    mode = get_auth_mode(db)
    keys = db.execute(select(APIKey)).scalars().all()
    counts = {
        "total": len(keys),
        "active": 0,
        "revoked": 0,
        "v1_unbound": 0,
        "v1_converted": 0,
        "v2_bound": 0,
        "degraded": 0,
        "rotating": 0,
    }
    for key in keys:
        if key.revoked_at is not None:
            counts["revoked"] += 1
        else:
            counts["active"] += 1
        if key.migration_status == STATUS_DEGRADED:
            counts["degraded"] += 1
        if key.rotated_at is not None:
            grace_until = key.grace_until
            if grace_until is not None and grace_until.tzinfo is None:
                grace_until = grace_until.replace(tzinfo=timezone.utc)
            if grace_until is None or grace_until > datetime.now(timezone.utc):
                counts["rotating"] += 1
        if key.key_version == KEY_VERSION_V2 or (key.key_version != KEY_VERSION_V1 and key.project_id is not None):
            counts["v2_bound"] += 1
        elif key.project_id is not None:
            counts["v1_converted"] += 1
        else:
            counts["v1_unbound"] += 1
    project_count = len(db.execute(select(Project)).scalars().all())
    return {
        "mode": mode,
        "valid_modes": list(("legacy", MODE_COMPATIBILITY, MODE_ENFORCED)),
        "rotation_grace_seconds_default": ROTATION_GRACE_SECONDS,
        "projects": project_count,
        "keys": counts,
    }


def run_migration(
    db: Session,
    *,
    target_mode: str = MODE_COMPATIBILITY,
    dry_run: bool = False,
) -> MigrationReport:
    """Validate and convert legacy keys, then flip the runtime mode.

    The conversion and the mode flip are committed as one transaction. A
    per-key conversion problem produces a ``degraded`` item (explicit
    degradation); an unexpected failure rolls the whole transaction back and
    leaves the mode untouched.
    """
    from auth_mode import normalize_mode

    normalized_target = normalize_mode(target_mode)
    if normalized_target not in {MODE_COMPATIBILITY, MODE_ENFORCED}:
        raise MigrationError(
            f"Migration target mode must be {MODE_COMPATIBILITY!r} or {MODE_ENFORCED!r}, got {target_mode!r}."
        )

    mode_before = get_auth_mode(db)
    report = MigrationReport(mode_before=mode_before, mode_after=None, dry_run=dry_run)

    keys = db.execute(select(APIKey).order_by(APIKey.created_at.asc())).scalars().all()
    report.total_keys = len(keys)
    projects_created = 0
    legacy_projects: dict[uuid.UUID, Project] = {}

    try:
        for key in keys:
            item = MigrationItem(key_id=str(key.id), key_prefix=key.key_prefix, status=STATUS_SKIPPED)

            if key.revoked_at is not None:
                item.reason = "revoked"
                report.skipped += 1
                report.items.append(item)
                continue

            if key.key_version not in {KEY_VERSION_V1, KEY_VERSION_V2}:
                item.status = STATUS_DEGRADED
                item.reason = f"unknown_key_version:{key.key_version!r}"
                report.degraded += 1
                report.items.append(item)
                logger.warning("Migration: key %s has unknown version %r; marked degraded.", key.id, key.key_version)
                continue

            if key.key_version == KEY_VERSION_V2 or key.project_id is not None:
                item.status = STATUS_ALREADY_BOUND
                item.project_id = str(key.project_id) if key.project_id else None
                item.scopes = decode_scopes(key.scopes)
                report.already_bound += 1
                report.items.append(item)
                continue

            # Unbound legacy v1 key: validate the owner before binding.
            owner = db.get(User, key.created_by)
            if owner is None:
                item.status = STATUS_DEGRADED
                item.reason = "owner_missing"
                report.degraded += 1
                report.items.append(item)
                logger.warning("Migration: legacy key %s has no owner user; marked degraded.", key.id)
                continue

            project = legacy_projects.get(owner.id)
            if project is None:
                project, created = get_or_create_legacy_project(db, owner)
                legacy_projects[owner.id] = project
                if created:
                    projects_created += 1

            key.project_id = project.id
            key.scopes = encode_scopes(LEGACY_COMPAT_SCOPES)
            key.migration_status = STATUS_CONVERTED
            item.status = STATUS_CONVERTED
            item.project_id = str(project.id)
            item.scopes = sorted(LEGACY_COMPAT_SCOPES)
            report.converted += 1
            report.items.append(item)

        report.projects_created = projects_created

        if dry_run:
            db.rollback()
            report.mode_after = mode_before
            report.committed = False
            return report

        # Atomic switch: data conversion + default-path mode flip in one commit.
        set_auth_mode(db, normalized_target, commit=False)
        db.commit()
        report.mode_after = normalized_target
        report.committed = True
        logger.info(
            "API-key migration committed: converted=%d already_bound=%d degraded=%d skipped=%d mode=%s",
            report.converted,
            report.already_bound,
            report.degraded,
            report.skipped,
            normalized_target,
        )
        return report
    except MigrationError:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        logger.exception("API-key migration failed; transaction rolled back; mode unchanged.")
        raise MigrationError(f"Migration failed and was rolled back: {exc}") from exc


def rollback_auth_mode(db: Session) -> str:
    """Flip the pipeline back to legacy behavior immediately (no restart)."""
    mode = set_auth_mode(db, MODE_LEGACY, commit=True)
    logger.warning("API-key auth mode rolled back to %s; old key behavior is active immediately.", mode)
    return mode


@dataclass
class RotationResult:
    old_key_id: uuid.UUID
    new_key: APIKey
    full_key: str
    key_material: KeyMaterial
    grace_until: datetime
    scopes: list[str]
    project_id: uuid.UUID


def rotate_api_key(
    db: Session,
    old_key: APIKey,
    *,
    grace_seconds: int | None = None,
    scopes: list[str] | None = None,
    project_id: uuid.UUID | None = None,
) -> RotationResult:
    """Create a successor project key and arm the old key's short grace window.

    The caller (router) has already authorized the actor and loaded ``old_key``.
    Rotation keeps the same project unless an explicit ``project_id`` is given;
    the successor's scopes default to the old key's scopes or the agent bundle.
    """
    if grace_seconds is None:
        grace_seconds = ROTATION_GRACE_SECONDS
    if grace_seconds < 0:
        raise ValueError("grace_seconds must be non-negative")

    target_project_id = project_id or old_key.project_id
    if target_project_id is not None:
        project = db.get(Project, target_project_id)
        if project is None:
            raise MigrationError("Target project does not exist.")
    else:
        owner = db.get(User, old_key.created_by)
        if owner is None:
            raise MigrationError("Cannot rotate a key whose owner user no longer exists.")
        project = ensure_legacy_project(db, owner)
        target_project_id = project.id

    if scopes is not None:
        target_scopes = normalize_scopes(scopes)
    elif old_key.scopes:
        target_scopes = decode_scopes(old_key.scopes)
    else:
        target_scopes = sorted(DEFAULT_PROJECT_KEY_SCOPES)
    if not target_scopes:
        target_scopes = sorted(DEFAULT_PROJECT_KEY_SCOPES)

    material = generate_key_material(KEY_VERSION_V2)
    new_key = APIKey(
        key_prefix=material.prefix,
        key_hash=material.key_hash,
        key_fingerprint=material.fingerprint,
        label=f"{old_key.label} (rotated)",
        created_by=old_key.created_by,
        key_version=KEY_VERSION_V2,
        project_id=target_project_id,
        scopes=encode_scopes(target_scopes),
    )
    db.add(new_key)
    db.flush()

    now = datetime.now(timezone.utc)
    grace_until = now + timedelta(seconds=grace_seconds)
    old_key.rotated_at = now
    old_key.grace_until = grace_until
    old_key.rotated_to_id = new_key.id

    db.commit()
    db.refresh(new_key)

    logger.info(
        "Rotated API key old_id=%s new_id=%s grace_seconds=%d project=%s",
        old_key.id,
        new_key.id,
        grace_seconds,
        target_project_id,
    )

    return RotationResult(
        old_key_id=old_key.id,
        new_key=new_key,
        full_key=material.full_key,
        key_material=material,
        grace_until=grace_until,
        scopes=target_scopes,
        project_id=target_project_id,
    )

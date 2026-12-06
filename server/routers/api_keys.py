import uuid
from datetime import datetime, timezone

from auth import (
    ensure_scopes,
    generate_key_material,
    principal_for_request,
    require_auth,
)
from db import get_db
from fastapi import APIRouter, Depends, HTTPException, Request
from key_migration import rotate_api_key
from models import APIKey, Project, User
from pydantic import BaseModel, Field
from schemas import MessageResponse
from scopes import (
    DEFAULT_PROJECT_KEY_SCOPES,
    SCOPE_API_KEYS_MANAGE,
    decode_scopes,
    encode_scopes,
    normalize_scopes,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

router = APIRouter(prefix="/api-keys", tags=["api-keys"])


class CreateKeyRequest(BaseModel):
    label: str
    #: When provided (with a project), the created credential is a v2
    #: project-scoped key (``m0pk_``). When omitted the endpoint keeps the
    #: legacy ``m0sk_`` per-user key shape so old clients keep working.
    project_id: str | None = None
    scopes: list[str] | None = None


class RotateKeyRequest(BaseModel):
    #: Short compatibility window for the old key, in seconds. Defaults to the
    #: server-wide KEY_ROTATION_GRACE_SECONDS (300). 0 revokes the old key's
    #: access immediately at the auth boundary.
    grace_seconds: int | None = Field(default=None, ge=0, le=86400)
    scopes: list[str] | None = None
    project_id: str | None = None


class CreateKeyResponse(BaseModel):
    id: str
    key: str
    label: str
    key_prefix: str
    key_version: str = "v1"
    project_id: str | None = None
    scopes: list[str] = []
    created_at: datetime


class RotateKeyResponse(CreateKeyResponse):
    old_key_id: str
    grace_until: datetime


class KeyListItem(BaseModel):
    id: str
    label: str
    key_prefix: str
    key_version: str = "v1"
    project_id: str | None = None
    scopes: list[str] = []
    migration_status: str | None = None
    rotated_at: datetime | None = None
    grace_until: datetime | None = None
    created_at: datetime
    last_used_at: datetime | None

    model_config = {"from_attributes": True}


def _enforce_key_management(request: Request, user: User) -> None:
    """The /api-keys surface is a management capability: the published
    principal must hold api-keys:manage (admin JWT/env/disabled principals
    are wildcards). The injected ``user`` keeps the existing
    ``require_auth`` override seam used by standalone router tests."""
    principal = principal_for_request(request, user)
    ensure_scopes(principal, SCOPE_API_KEYS_MANAGE)


def _parse_uuid(value: str, *, what: str = "API key") -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=404, detail=f"{what} not found.")


def _key_list_item(k: APIKey) -> KeyListItem:
    return KeyListItem(
        id=str(k.id),
        label=k.label,
        key_prefix=k.key_prefix,
        key_version=k.key_version or "v1",
        project_id=str(k.project_id) if k.project_id else None,
        scopes=decode_scopes(k.scopes),
        migration_status=k.migration_status,
        rotated_at=k.rotated_at,
        grace_until=k.grace_until,
        created_at=k.created_at,
        last_used_at=k.last_used_at,
    )


@router.get("", response_model=list[KeyListItem])
def list_keys(request: Request, user: User = Depends(require_auth), db: Session = Depends(get_db)):
    _enforce_key_management(request, user)
    keys = (
        db.execute(
            select(APIKey)
            .where(APIKey.created_by == user.id, APIKey.revoked_at.is_(None))
            .order_by(APIKey.created_at.desc())
        )
        .scalars()
        .all()
    )
    return [_key_list_item(k) for k in keys]


@router.post("", response_model=CreateKeyResponse, status_code=201)
def create_key(
    body: CreateKeyRequest,
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    _enforce_key_management(request, user)

    project_uuid: uuid.UUID | None = None
    scopes: list[str] = []
    key_version = "v1"

    if body.project_id is not None or body.scopes is not None:
        if body.project_id is None:
            raise HTTPException(
                status_code=400,
                detail="Scoped keys require a project_id. Create a project first or omit scopes for a legacy key.",
            )
        project_uuid = _parse_uuid(body.project_id, what="Project")
        project = db.get(Project, project_uuid)
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found.")
        if project.created_by != user.id and user.role != "admin":
            # Avoid leaking project existence to unrelated callers.
            raise HTTPException(status_code=404, detail="Project not found.")
        key_version = "v2"
        scopes = normalize_scopes(body.scopes) if body.scopes is not None else sorted(DEFAULT_PROJECT_KEY_SCOPES)
        if not scopes:
            raise HTTPException(status_code=400, detail="At least one valid scope is required.")

    material = generate_key_material(key_version)
    api_key = APIKey(
        key_prefix=material.prefix,
        key_hash=material.key_hash,
        key_fingerprint=material.fingerprint,
        label=body.label,
        created_by=user.id,
        key_version=material.key_version,
        project_id=project_uuid,
        scopes=encode_scopes(scopes) if scopes else None,
    )
    db.add(api_key)
    db.commit()
    db.refresh(api_key)

    return CreateKeyResponse(
        id=str(api_key.id),
        key=material.full_key,
        label=api_key.label,
        key_prefix=material.prefix,
        key_version=api_key.key_version,
        project_id=str(api_key.project_id) if api_key.project_id else None,
        scopes=decode_scopes(api_key.scopes),
        created_at=api_key.created_at,
    )


@router.delete("/{key_id}", response_model=MessageResponse)
def revoke_key(
    key_id: str,
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    _enforce_key_management(request, user)
    key_uuid = _parse_uuid(key_id)
    api_key = db.get(APIKey, key_uuid)
    if api_key is None or api_key.created_by != user.id:
        raise HTTPException(status_code=404, detail="API key not found.")
    if api_key.revoked_at is not None:
        raise HTTPException(status_code=400, detail="API key is already revoked.")

    api_key.revoked_at = datetime.now(timezone.utc)
    db.commit()
    return MessageResponse(message="API key revoked.")


@router.post("/{key_id}/rotate", response_model=RotateKeyResponse, status_code=201)
def rotate_key(
    key_id: str,
    body: RotateKeyRequest,
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    """Rotate a key: issue a new project-scoped successor and keep the old key
    valid for a short, bounded grace window. The old key's authority during
    the window is derived from the successor (see auth pipeline)."""
    _enforce_key_management(request, user)
    key_uuid = _parse_uuid(key_id)
    old_key = db.get(APIKey, key_uuid)
    if old_key is None or old_key.created_by != user.id:
        raise HTTPException(status_code=404, detail="API key not found.")
    if old_key.revoked_at is not None:
        raise HTTPException(status_code=400, detail="Revoked API keys cannot be rotated.")

    project_uuid = None
    if body.project_id is not None:
        project_uuid = _parse_uuid(body.project_id, what="Project")

    try:
        result = rotate_api_key(
            db,
            old_key,
            grace_seconds=body.grace_seconds,
            scopes=body.scopes,
            project_id=project_uuid,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # MigrationError / missing project etc.
        detail = str(getattr(exc, "message", exc)) or "Rotation failed."
        status = 404 if "does not exist" in detail else 400
        raise HTTPException(status_code=status, detail=detail) from exc

    return RotateKeyResponse(
        id=str(result.new_key.id),
        key=result.full_key,
        label=result.new_key.label,
        key_prefix=result.key_material.prefix,
        key_version=result.new_key.key_version,
        project_id=str(result.new_key.project_id) if result.new_key.project_id else None,
        scopes=result.scopes,
        created_at=result.new_key.created_at,
        old_key_id=str(result.old_key_id),
        grace_until=result.grace_until,
    )

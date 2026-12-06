"""Runtime migration control plane.

These endpoints drive the legacy-key -> project/scope migration and the
restart-free mode switch / rollback. All require administrative authority
(admin JWT, the legacy ADMIN_API_KEY, or AUTH_DISABLED).
"""

from auth import require_admin
from auth_mode import VALID_MODES, normalize_mode, set_auth_mode
from db import get_db
from fastapi import APIRouter, Depends, HTTPException
from key_migration import (
    MigrationError,
    migration_status,
    rollback_auth_mode,
    run_migration,
)
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

router = APIRouter(prefix="/migration", tags=["migration"])


class RunMigrationRequest(BaseModel):
    target_mode: str = Field(default="compatibility", description="Mode to switch to after commit.")
    dry_run: bool = Field(default=False, description="Validate and return the plan without writing.")


class SetModeRequest(BaseModel):
    mode: str = Field(..., description=f"One of {', '.join(VALID_MODES)}.")


@router.get("/status")
def get_migration_status(_admin=Depends(require_admin), db: Session = Depends(get_db)):
    return migration_status(db)


@router.post("/run")
def run_key_migration(body: RunMigrationRequest, _admin=Depends(require_admin), db: Session = Depends(get_db)):
    target = normalize_mode(body.target_mode)
    if target is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid target_mode {body.target_mode!r}. Expected one of: legacy, compatibility, enforced.",
        )
    if target == "legacy":
        raise HTTPException(
            status_code=400,
            detail="target_mode 'legacy' is the rollback target; use POST /migration/rollback.",
        )
    try:
        report = run_migration(db, target_mode=target, dry_run=body.dry_run)
    except MigrationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return report.to_dict()


@router.post("/rollback")
def rollback_migration(_admin=Depends(require_admin), db: Session = Depends(get_db)):
    """Switch the authentication pipeline back to legacy behavior immediately."""
    mode = rollback_auth_mode(db)
    return {"mode": mode, "message": "Authentication rolled back to legacy key behavior."}


@router.put("/mode")
def set_auth_pipeline_mode(body: SetModeRequest, _admin=Depends(require_admin), db: Session = Depends(get_db)):
    mode = normalize_mode(body.mode)
    if mode is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mode {body.mode!r}. Expected one of: {', '.join(VALID_MODES)}.",
        )
    set_auth_mode(db, mode, commit=True)
    return {"mode": mode, "message": f"Authentication mode set to {mode}."}

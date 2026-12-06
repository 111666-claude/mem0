import uuid
from datetime import datetime

from auth import ensure_scopes, principal_for_request, require_auth
from db import get_db
from fastapi import APIRouter, Depends, HTTPException, Request
from key_migration import create_project
from models import APIKey, Project, User
from pydantic import BaseModel, Field
from scopes import SCOPE_PROJECTS_MANAGE, SCOPE_PROJECTS_READ
from sqlalchemy import select
from sqlalchemy.orm import Session

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    slug: str | None = Field(default=None, max_length=128)


class ProjectResponse(BaseModel):
    id: str
    name: str
    slug: str
    created_by: str
    created_at: datetime

    model_config = {"from_attributes": True}


def _project_response(project: Project) -> ProjectResponse:
    return ProjectResponse(
        id=str(project.id),
        name=project.name,
        slug=project.slug,
        created_by=str(project.created_by),
        created_at=project.created_at,
    )


@router.get("", response_model=list[ProjectResponse])
def list_projects(
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    principal = principal_for_request(request, user)
    ensure_scopes(principal, SCOPE_PROJECTS_READ)

    stmt = select(Project).order_by(Project.created_at.asc())
    if not principal.is_wildcard and principal.project_id is not None:
        # A project-scoped key only sees its own project unless it holds the
        # management scope (which implies listing all projects).
        if not principal.has_scope(SCOPE_PROJECTS_MANAGE):
            stmt = stmt.where(Project.id == principal.project_id)
    return [_project_response(p) for p in db.execute(stmt).scalars().all()]


@router.post("", response_model=ProjectResponse, status_code=201)
def create_project_endpoint(
    body: ProjectCreateRequest,
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    principal = principal_for_request(request, user)
    ensure_scopes(principal, SCOPE_PROJECTS_MANAGE)

    try:
        project = create_project(db, name=body.name, slug=body.slug, created_by=user.id)
        db.commit()
        db.refresh(project)
    except Exception as exc:
        db.rollback()
        detail = str(getattr(exc, "orig", exc)) or "Failed to create project."
        if "unique" in detail.lower() or "duplicate" in detail.lower():
            raise HTTPException(status_code=409, detail="A project with this slug already exists.") from exc
        raise HTTPException(status_code=400, detail="Failed to create project.") from exc
    return _project_response(project)


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(
    project_id: str,
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    principal = principal_for_request(request, user)
    ensure_scopes(principal, SCOPE_PROJECTS_READ)
    try:
        project_uuid = uuid.UUID(project_id)
    except (TypeError, ValueError):
        raise HTTPException(status_code=404, detail="Project not found.")
    project = db.get(Project, project_uuid)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    if (
        not principal.is_wildcard
        and not principal.has_scope(SCOPE_PROJECTS_MANAGE)
        and principal.project_id != project.id
    ):
        raise HTTPException(status_code=404, detail="Project not found.")
    return _project_response(project)


@router.delete("/{project_id}", response_model=dict)
def delete_project(
    project_id: str,
    request: Request,
    user: User = Depends(require_auth),
    db: Session = Depends(get_db),
):
    principal = principal_for_request(request, user)
    ensure_scopes(principal, SCOPE_PROJECTS_MANAGE)
    try:
        project_uuid = uuid.UUID(project_id)
    except (TypeError, ValueError):
        raise HTTPException(status_code=404, detail="Project not found.")
    project = db.get(Project, project_uuid)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")

    # Explicitly remove the project's keys so the operation is well-defined on
    # databases without enforced FK cascades; request logs keep their rows
    # with project_id set NULL by the FK ondelete SET NULL in Postgres.
    for key in db.execute(select(APIKey).where(APIKey.project_id == project_uuid)).scalars().all():
        db.delete(key)
    db.delete(project)
    db.commit()
    return {"message": "Project deleted."}

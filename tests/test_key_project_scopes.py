"""Tests for the project/scope API-key migration and unified authentication.

Covers the task requirements end-to-end through the real FastAPI app
(TestClient + SQLite in-memory):

* key parsing -> project binding -> scope check is one authentication decision;
  only currently valid keys publish the request identity;
* project-scoped ``m0pk_`` keys are limited to their granted scopes;
* legacy ``m0sk_`` keys in ``compatibility`` mode get a bounded, explicitly
  degraded grant and never reach control-plane routes;
* migration validates/converts atomically, flips the runtime mode after commit,
  reports unconvertible keys as degraded, and rollback restores legacy behavior
  immediately (no restart);
* rotation keeps a short grace window during which the old key inherits the
  successor's authority (never wider) and is rejected after grace;
* request logs persist only key id + SHA-256 fingerprint (never the plaintext);
* public health/login and the existing ``{"detail": ...}`` error shape hold.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("fastapi", reason="fastapi not installed")

# The server package uses bare imports (from auth import ...), mirroring its
# Docker WORKDIR=/app layout. Make server/ importable before importing it.
_SERVER_DIR = Path(__file__).resolve().parent.parent / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

# Test environment must be set before server.auth reads its module constants.
os.environ.setdefault("JWT_SECRET", "test-secret-do-not-use-in-prod-" + "x" * 32)
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402
from sqlalchemy.sql import sqltypes  # noqa: E402

# SQLite's generic Uuid bind processor rejects str values; JWT sub is a str.
# Coerce str -> UUID at the bind layer for the test session (Postgres handles
# both natively in production).
_orig_uuid_bind_processor = sqltypes.Uuid.bind_processor


def _patched_uuid_bind_processor(self, dialect):
    proc = _orig_uuid_bind_processor(self, dialect)
    if proc is None:
        return proc

    def wrapper(value):
        if isinstance(value, str):
            value = uuid.UUID(value)
        return proc(value)

    return wrapper


sqltypes.Uuid.bind_processor = _patched_uuid_bind_processor

# The server imports the SDK at module import and builds a Memory instance;
# replace the factory before main is imported so no vector/LLM backend is
# needed. The patch is reverted in teardown_module so a full-repo pytest
# session is not affected after this module finishes.
_from_config_patcher = patch("mem0.Memory.from_config", return_value=MagicMock())
_from_config_patcher.start()


def teardown_module(_module):
    _from_config_patcher.stop()


import auth as auth_module  # noqa: E402
import db as db_module  # noqa: E402
import main as main_module  # noqa: E402
import server_state  # noqa: E402
from auth import (  # noqa: E402
    create_access_token,
    generate_api_key,
    generate_key_material,
    hash_password,
    key_fingerprint,
)
from auth_mode import (  # noqa: E402
    MODE_COMPATIBILITY,
    MODE_ENFORCED,
    MODE_LEGACY,
    set_auth_mode,
)
from models import APIKey, Base, Project, RequestLog, User  # noqa: E402
from redaction import redact_text  # noqa: E402
from routers import entities as entities_router  # noqa: E402
from scopes import (  # noqa: E402
    LEGACY_COMPAT_SCOPES,
    SCOPE_API_KEYS_MANAGE,
    SCOPE_MEMORIES_READ,
    SCOPE_MEMORIES_WRITE,
    encode_scopes,
)

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


class Harness:
    def __init__(self, client, db, factory, engine, mock_memory):
        self.client = client
        self.db = db
        self.factory = factory
        self.engine = engine
        self.mock = mock_memory

    def wait_logs(self, timeout: float = 2.0, **filters) -> list[RequestLog]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            session = self.factory()
            try:
                stmt = select(RequestLog)
                for column, value in filters.items():
                    stmt = stmt.where(getattr(RequestLog, column) == value)
                rows = list(session.execute(stmt).scalars().all())
                if rows:
                    # Detach-safe: copy the scalar attributes we assert on.
                    return rows
            finally:
                session.close()
            time.sleep(0.05)
        return []


@pytest.fixture
def harness(monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    db = factory()

    # The auth pipeline and the request-log middleware open their own sessions
    # via the SessionLocal names imported into their modules; point them at the
    # in-memory SQLite factory.
    monkeypatch.setattr(auth_module, "SessionLocal", factory)
    monkeypatch.setattr(main_module, "SessionLocal", factory)
    monkeypatch.setattr(db_module, "SessionLocal", factory)
    # This suite exercises the enabled-auth pipeline; ignore an ambient
    # AUTH_DISABLED (some legacy server tests run with it set).
    monkeypatch.setattr(auth_module, "AUTH_DISABLED", False)
    server_state.set_session_factory(factory)

    mock_memory = MagicMock()
    mock_memory.get.return_value = {"id": "mem-1", "memory": "stub", "user_id": "alice"}
    mock_memory.get_all.return_value = {"results": [{"id": "mem-1", "memory": "stub"}]}
    mock_memory.add.return_value = {"results": [{"id": "mem-1", "event": "ADD"}]}
    mock_memory.search.return_value = {"results": [{"id": "mem-1", "score": 0.9}]}
    mock_memory.update.return_value = {"message": "Memory updated"}
    mock_memory.history.return_value = []
    mock_memory.delete.return_value = None
    mock_memory.delete_all.return_value = {"message": "Memories deleted"}
    mock_memory.reset.return_value = None
    mock_memory.vector_store.list.return_value = [[]]

    monkeypatch.setattr(server_state, "get_memory_instance", lambda: mock_memory)
    monkeypatch.setattr(main_module, "get_memory_instance", lambda: mock_memory)
    monkeypatch.setattr(entities_router, "get_memory_instance", lambda: mock_memory)

    def _override_get_db():
        session = factory()
        try:
            yield session
        finally:
            session.close()

    main_module.app.dependency_overrides[db_module.get_db] = _override_get_db

    client = TestClient(main_module.app)
    try:
        yield Harness(client, db, factory, engine, mock_memory)
    finally:
        main_module.app.dependency_overrides.clear()
        db.close()
        engine.dispose()


def make_user(db, *, role: str = "admin", email: str | None = None, name: str | None = None) -> User:
    user = User(
        id=uuid.uuid4(),
        name=name or f"{role}-user",
        email=email or f"{role}-{uuid.uuid4().hex[:10]}@example.com",
        password_hash=hash_password("password-12345"),
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def admin_headers(user: User) -> dict:
    return {"Authorization": f"Bearer {create_access_token(str(user.id), user.role)}"}


def make_project(db, user: User, *, name: str = "Acme", slug: str | None = None) -> Project:
    project = Project(
        id=uuid.uuid4(),
        name=name,
        slug=slug or f"acme-{uuid.uuid4().hex[:8]}",
        created_by=user.id,
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


def insert_key(
    db,
    *,
    user: User,
    version: str = "v1",
    project: Project | None = None,
    scopes: list[str] | None = None,
    label: str = "test-key",
    raw: str | None = None,
    revoked: bool = False,
    rotated_at: datetime | None = None,
    grace_until: datetime | None = None,
    rotated_to_id: uuid.UUID | None = None,
    expires_at: datetime | None = None,
    migration_status: str | None = None,
    created_by_override: uuid.UUID | None = None,
) -> tuple[str, APIKey]:
    if raw is not None:
        material = auth_module.KeyMaterial(
            full_key=raw,
            prefix=raw[:12],
            key_hash=hash_password(raw),
            fingerprint=key_fingerprint(raw),
            key_version=version,
        )
    elif version == "v2":
        material = generate_key_material("v2")
    else:
        full, prefix, key_hash = generate_api_key()
        material = auth_module.KeyMaterial(full, prefix, key_hash, key_fingerprint(full), "v1")

    row = APIKey(
        key_prefix=material.prefix,
        key_hash=material.key_hash,
        key_fingerprint=material.fingerprint,
        label=label,
        created_by=created_by_override or user.id,
        key_version=material.key_version,
        project_id=project.id if project is not None else None,
        scopes=encode_scopes(scopes) if scopes else None,
        revoked_at=datetime.now(timezone.utc) if revoked else None,
        rotated_at=rotated_at,
        grace_until=grace_until,
        rotated_to_id=rotated_to_id,
        expires_at=expires_at,
        migration_status=migration_status,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return material.full_key, row


def set_mode(harness: Harness, mode: str) -> None:
    set_auth_mode(harness.db, mode, commit=True)


# ---------------------------------------------------------------------------
# 1. Public surfaces and error-shape compatibility
# ---------------------------------------------------------------------------


class TestPublicCompatibility:
    def test_health_is_public_and_stable_shape(self, harness):
        resp = harness.client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

        # Health is excluded from request-log persistence.
        time.sleep(0.1)
        session = harness.factory()
        try:
            health_logs = session.execute(select(RequestLog).where(RequestLog.path == "/api/health")).scalars().all()
            assert health_logs == []
        finally:
            session.close()

    def test_setup_status_is_public(self, harness):
        resp = harness.client.get("/auth/setup-status")
        assert resp.status_code == 200
        assert "needsSetup" in resp.json()

    def test_login_success_and_existing_error_shape(self, harness):
        make_user(harness.db, email="admin@example.com")
        resp = harness.client.post(
            "/auth/login", json={"email": "admin@example.com", "password": "password-12345"}
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["token_type"] == "bearer"
        assert body["access_token"] and body["refresh_token"]

        bad = harness.client.post(
            "/auth/login", json={"email": "admin@example.com", "password": "wrong-password"}
        )
        assert bad.status_code == 401
        # Existing error shape is exactly {"detail": "..."}.
        assert bad.json() == {"detail": "Invalid email or password."}

    def test_openapi_and_docs_remain_public(self, harness):
        schema = harness.client.get("/openapi.json")
        assert schema.status_code == 200
        assert "Authentication" in schema.json()["info"]["description"]
        assert harness.client.get("/docs").status_code == 200

    def test_missing_credentials_401_uses_detail_shape(self, harness):
        resp = harness.client.get("/memories/mem-1")
        assert resp.status_code == 401
        assert isinstance(resp.json()["detail"], str)

    def test_unknown_key_version_is_explicitly_rejected(self, harness):
        weird = "m0xk_" + "a" * 40
        resp = harness.client.get("/memories/mem-1", headers={"X-API-Key": weird})
        assert resp.status_code == 401
        detail = resp.json()["detail"]
        assert "version" in detail.lower()
        # The response must not echo the credential.
        assert weird not in resp.text

    def test_redaction_helper_masks_all_credential_shapes(self):
        raw = "m0sk_" + "b" * 40
        jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def-ghi"
        text = f"auth header X-API-Key: {raw}; bearer {jwt}; api_key={raw}"
        redacted = redact_text(text)
        assert raw not in redacted
        assert jwt not in redacted
        assert "[redacted]" in redacted
        # Fingerprints/hashes are irreversible identifiers and stay correlatable.
        fp = hashlib.sha256(raw.encode()).hexdigest()
        assert fp in redact_text(f"key_fingerprint={fp}")

    def test_child_logger_output_is_redacted_globally(self, caplog):
        """The record-factory redaction covers child loggers and any handler."""
        import logging

        raw = "m0sk_" + "c" * 40
        child = logging.getLogger("server.auth.redaction_probe")
        with caplog.at_level(logging.INFO, logger="server.auth.redaction_probe"):
            child.info("debug line with credential %s", raw)
        rendered = "\n".join(record.getMessage() for record in caplog.records)
        assert raw not in rendered
        assert "[redacted]" in rendered


# ---------------------------------------------------------------------------
# 2. Unified authentication + scope enforcement
# ---------------------------------------------------------------------------


class TestScopeEnforcement:
    def test_read_scoped_key_allows_read_denies_write_and_control(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        raw, key_row = insert_key(harness.db, user=admin, version="v2", project=project,
                                 scopes=[SCOPE_MEMORIES_READ])
        headers = {"X-API-Key": raw}
        set_mode(harness, MODE_COMPATIBILITY)

        # Read surface allowed.
        ok = harness.client.get("/memories", params={"user_id": "alice"}, headers=headers)
        assert ok.status_code == 200, ok.text
        assert harness.mock.get_all.called

        one = harness.client.get("/memories/mem-1", headers=headers)
        assert one.status_code == 200

        entities = harness.client.get("/entities", headers=headers)
        assert entities.status_code == 403  # entities:read not granted

        configure = harness.client.get("/configure", headers=headers)
        assert configure.status_code == 403  # config:read not granted

        search = harness.client.post("/search", json={"query": "pizza", "user_id": "alice"}, headers=headers)
        assert search.status_code == 403  # search:execute not granted

        write = harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "hi"}], "user_id": "alice"},
            headers=headers,
        )
        assert write.status_code == 403  # memories:write not granted
        harness.mock.add.assert_not_called()

        delete_one = harness.client.delete("/memories/mem-1", headers=headers)
        assert delete_one.status_code == 403  # memories:delete not granted

        requests_logs = harness.client.get("/requests", headers=headers)
        assert requests_logs.status_code == 403

    def test_write_scoped_key_can_create_but_not_read(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        raw, _ = insert_key(harness.db, user=admin, version="v2", project=project,
                            scopes=[SCOPE_MEMORIES_WRITE, "search:execute"])
        headers = {"X-API-Key": raw}

        created = harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "I like pizza"}], "user_id": "alice"},
            headers=headers,
        )
        assert created.status_code == 200, created.text
        harness.mock.add.assert_called_once()

        searched = harness.client.post("/search", json={"query": "pizza", "user_id": "alice"}, headers=headers)
        assert searched.status_code == 200

        assert harness.client.get("/memories/mem-1", headers=headers).status_code == 403

    def test_admin_jwt_is_wildcard_and_reaches_control_plane(self, harness):
        admin = make_user(harness.db, email="boss@example.com")
        headers = admin_headers(admin)

        assert harness.client.get("/requests", headers=headers).status_code == 200
        assert harness.client.post("/reset", headers=headers).status_code == 200
        harness.mock.reset.assert_called_once()

        cfg = harness.client.post("/configure", json={"version": "v1.1"}, headers=headers)
        assert cfg.status_code == 200, cfg.text

        bulk = harness.client.delete("/memories", params={"user_id": "alice"}, headers=headers)
        assert bulk.status_code == 200

    def test_scoped_key_owner_admin_role_does_not_bypass_scopes(self, harness):
        """The owner's admin role must not grant routes the key's scopes omit."""
        admin = make_user(harness.db, role="admin")
        project = make_project(harness.db, admin)
        raw, _ = insert_key(harness.db, user=admin, version="v2", project=project,
                            scopes=[SCOPE_MEMORIES_READ])
        headers = {"X-API-Key": raw}

        assert harness.client.get("/requests", headers=headers).status_code == 403
        assert harness.client.post("/reset", headers=headers).status_code == 403
        assert harness.client.get("/projects", headers=headers).status_code == 403
        assert harness.client.post("/configure", json={"version": "v1.1"}, headers=headers).status_code == 403

        # Unfiltered listing is an admin capability even for an admin-owned key.
        assert harness.client.get("/memories", headers=headers).status_code == 403

    def test_disabled_auth_publishes_wildcard(self, harness, monkeypatch):
        monkeypatch.setattr(auth_module, "AUTH_DISABLED", True)
        resp = harness.client.get("/requests")
        assert resp.status_code == 200
        resp2 = harness.client.post("/reset")
        assert resp2.status_code == 200


# ---------------------------------------------------------------------------
# 3. Legacy key coexistence, migration commit, degraded mode, rollback
# ---------------------------------------------------------------------------


class TestMigrationLifecycle:
    def test_legacy_key_uses_old_behavior_in_legacy_mode(self, harness):
        admin = make_user(harness.db)
        raw, row = insert_key(harness.db, user=admin, version="v1", label="old-client")
        headers = {"X-API-Key": raw}
        # No settings row -> default mode is legacy.

        assert harness.client.get("/requests", headers=headers).status_code == 200
        assert harness.client.post("/reset", headers=headers).status_code == 200
        created = harness.client.post("/api-keys", json={"label": "another-old"}, headers=headers)
        assert created.status_code == 201
        assert created.json()["key"].startswith("m0sk_")
        assert created.json()["key_version"] == "v1"

    def test_migration_run_converts_commits_and_switches_mode(self, harness):
        admin = make_user(harness.db, email="migrate@example.com")
        legacy_raw, legacy_row = insert_key(harness.db, user=admin, version="v1", label="legacy-1")
        # A second legacy key whose owner is missing -> degraded, not guessed.
        orphan_raw, orphan_row = insert_key(
            harness.db, user=admin, version="v1", label="orphan",
            created_by_override=uuid.uuid4(),
        )
        admin_headers_ = admin_headers(admin)

        # Dry run changes nothing.
        dry = harness.client.post("/migration/run", json={"dry_run": True}, headers=admin_headers_)
        assert dry.status_code == 200
        dry_report = dry.json()
        assert dry_report["dry_run"] is True
        assert dry_report["converted"] == 1
        assert dry_report["degraded"] == 1
        assert dry_report["committed"] is False

        session = harness.factory()
        try:
            untouched = session.get(APIKey, legacy_row.id)
            assert untouched.project_id is None
            assert auth_module_auth_mode(session) == MODE_LEGACY
        finally:
            session.close()

        # Real run: one conversion + one explicit degradation, atomic commit.
        run = harness.client.post("/migration/run", json={}, headers=admin_headers_)
        assert run.status_code == 200, run.text
        report = run.json()
        assert report["committed"] is True
        assert report["mode_after"] == MODE_COMPATIBILITY
        assert report["converted"] == 1
        assert report["degraded"] == 1
        assert report["projects_created"] == 1
        converted_item = next(i for i in report["items"] if i["key_id"] == str(legacy_row.id))
        assert converted_item["status"] == "converted"
        assert converted_item["project_id"]
        assert set(converted_item["scopes"]) == set(LEGACY_COMPAT_SCOPES)
        degraded_item = next(i for i in report["items"] if i["key_id"] == str(orphan_row.id))
        assert degraded_item["status"] == "degraded"
        assert degraded_item["reason"] == "owner_missing"

        status = harness.client.get("/migration/status", headers=admin_headers_)
        assert status.status_code == 200
        assert status.json()["mode"] == MODE_COMPATIBILITY
        assert status.json()["keys"]["v1_converted"] == 1

        # Idempotent second run: everything already bound.
        again = harness.client.post("/migration/run", json={}, headers=admin_headers_)
        assert again.json()["converted"] == 0
        assert again.json()["already_bound"] == 1

    def test_converted_legacy_key_is_bounded_and_rollback_restores_old_behavior(self, harness):
        admin = make_user(harness.db, email="rollback@example.com")
        legacy_raw, legacy_row = insert_key(harness.db, user=admin, version="v1", label="agent")
        headers = {"X-API-Key": legacy_raw}
        admin_headers_ = admin_headers(admin)

        harness.client.post("/migration/run", json={}, headers=admin_headers_)

        # Converted key keeps the agent data plane...
        assert harness.client.get("/memories", params={"user_id": "alice"}, headers=headers).status_code == 200
        assert harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "hi"}], "user_id": "alice"},
            headers=headers,
        ).status_code == 200
        assert harness.client.get("/configure", headers=headers).status_code == 200

        # ...but cannot reach control-plane or key-management routes.
        assert harness.client.get("/requests", headers=headers).status_code == 403
        assert harness.client.post("/reset", headers=headers).status_code == 403
        assert harness.client.post("/api-keys", json={"label": "x"}, headers=headers).status_code == 403

        # An old client that still has an unbound key during the window gets
        # the explicit degraded grant + observable header.
        late_raw, late_row = insert_key(harness.db, user=admin, version="v1", label="late-old-client")
        late_resp = harness.client.get("/memories", params={"user_id": "alice"},
                                       headers={"X-API-Key": late_raw})
        assert late_resp.status_code == 200
        assert late_resp.headers.get("X-Auth-Compatibility") == "degraded"
        assert harness.client.get("/requests", headers={"X-API-Key": late_raw}).status_code == 403

        # Rollback is a runtime setting flip: immediate, no restart/reload.
        rb = harness.client.post("/migration/rollback", headers=admin_headers_)
        assert rb.status_code == 200
        assert rb.json()["mode"] == MODE_LEGACY

        assert harness.client.get("/requests", headers=headers).status_code == 200
        assert harness.client.post("/reset", headers=headers).status_code == 200
        late_after = harness.client.get("/requests", headers={"X-API-Key": late_raw})
        assert late_after.status_code == 200

    def test_enforced_mode_rejects_unbound_legacy_key(self, harness):
        admin = make_user(harness.db)
        raw, _ = insert_key(harness.db, user=admin, version="v1", label="unbound")
        set_mode(harness, MODE_ENFORCED)
        resp = harness.client.get("/memories/mem-1", headers={"X-API-Key": raw})
        assert resp.status_code == 401
        assert "project" in resp.json()["detail"].lower()

    def test_invalid_mode_rejected(self, harness):
        admin = make_user(harness.db)
        headers = admin_headers(admin)
        resp = harness.client.put("/migration/mode", json={"mode": "ninja"}, headers=headers)
        assert resp.status_code == 400
        run_bad = harness.client.post("/migration/run", json={"target_mode": "legacy"}, headers=headers)
        assert run_bad.status_code == 400

    def test_migration_endpoints_require_admin(self, harness):
        resp = harness.client.get("/migration/status")
        assert resp.status_code == 401
        user = make_user(harness.db, role="member")
        member_headers = admin_headers(user)
        # A member JWT gets the bounded role scopes and is not admin.
        assert harness.client.get("/migration/status", headers=member_headers).status_code == 403

    def test_migration_control_plane_accepts_legacy_admin_env_key(self, harness, monkeypatch):
        admin_key = "legacy-admin-key-" + "z" * 24
        monkeypatch.setattr(auth_module, "ADMIN_API_KEY", admin_key)
        resp = harness.client.get("/migration/status", headers={"X-API-Key": admin_key})
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == MODE_LEGACY
        assert "keys" in body


def auth_module_auth_mode(session) -> str:
    from auth_mode import get_auth_mode

    return get_auth_mode(session)


# ---------------------------------------------------------------------------
# 4. Rotation: short compatibility, no privilege escalation, expiry
# ---------------------------------------------------------------------------


class TestRotation:
    def test_grace_old_key_inherits_successor_scopes_no_escalation(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        # Old key is broad (write + delete + read).
        old_raw, old_row = insert_key(
            harness.db, user=admin, version="v2", project=project,
            scopes=[SCOPE_MEMORIES_READ, SCOPE_MEMORIES_WRITE, "memories:delete"],
            label="broad-key",
        )
        admin_headers_ = admin_headers(admin)

        # Rotate, narrowing the successor to read-only.
        resp = harness.client.post(
            f"/api-keys/{old_row.id}/rotate",
            json={"grace_seconds": 300, "scopes": [SCOPE_MEMORIES_READ]},
            headers=admin_headers_,
        )
        assert resp.status_code == 201, resp.text
        rotation = resp.json()
        new_raw = rotation["key"]
        assert new_raw.startswith("m0pk_")
        assert rotation["old_key_id"] == str(old_row.id)
        assert rotation["grace_until"]

        # New key is read-only.
        new_headers = {"X-API-Key": new_raw}
        assert harness.client.get("/memories", params={"user_id": "alice"}, headers=new_headers).status_code == 200
        assert harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "x"}], "user_id": "alice"},
            headers=new_headers,
        ).status_code == 403

        # Old key is still accepted inside the grace window...
        old_headers = {"X-API-Key": old_raw}
        grace_get = harness.client.get("/memories", params={"user_id": "alice"}, headers=old_headers)
        assert grace_get.status_code == 200
        assert grace_get.headers.get("X-Auth-Rotation-Grace") == "true"
        # ...but its authority is the successor's read-only set: the old broad
        # scopes must not leak through the grace window.
        grace_write = harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "x"}], "user_id": "alice"},
            headers=old_headers,
        )
        assert grace_write.status_code == 403
        assert harness.client.delete("/memories/mem-1", headers=old_headers).status_code == 403

    def test_zero_grace_immediately_rejects_old_key(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        old_raw, old_row = insert_key(harness.db, user=admin, version="v2", project=project,
                                      scopes=[SCOPE_MEMORIES_READ])
        resp = harness.client.post(
            f"/api-keys/{old_row.id}/rotate",
            json={"grace_seconds": 0},
            headers=admin_headers(admin),
        )
        assert resp.status_code == 201, resp.text
        old_resp = harness.client.get("/memories/mem-1", headers={"X-API-Key": old_raw})
        assert old_resp.status_code == 401
        # The successor works.
        assert harness.client.get("/memories/mem-1", headers={"X-API-Key": resp.json()["key"]}).status_code == 200

    def test_expired_grace_window_rejects_old_key(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        old_raw, old_row = insert_key(harness.db, user=admin, version="v2", project=project,
                                      scopes=[SCOPE_MEMORIES_READ])
        resp = harness.client.post(
            f"/api-keys/{old_row.id}/rotate",
            json={"grace_seconds": 60},
            headers=admin_headers(admin),
        )
        assert resp.status_code == 201
        # Simulate the grace window having elapsed.
        session = harness.factory()
        try:
            row = session.get(APIKey, old_row.id)
            row.grace_until = datetime.now(timezone.utc) - timedelta(seconds=1)
            session.commit()
        finally:
            session.close()
        assert harness.client.get("/memories/mem-1", headers={"X-API-Key": old_raw}).status_code == 401

    def test_rotate_legacy_key_binds_project_and_uses_successor(self, harness):
        admin = make_user(harness.db)
        legacy_raw, legacy_row = insert_key(harness.db, user=admin, version="v1", label="legacy-to-rotate")
        resp = harness.client.post(
            f"/api-keys/{legacy_row.id}/rotate",
            json={"grace_seconds": 120},
            headers=admin_headers(admin),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["key_version"] == "v2"
        assert body["project_id"]
        # During grace the legacy credential is authorized via the new project key.
        old = harness.client.get("/memories", params={"user_id": "alice"},
                                 headers={"X-API-Key": legacy_raw})
        assert old.status_code == 200
        assert old.headers.get("X-Auth-Rotation-Grace") == "true"


# ---------------------------------------------------------------------------
# 5. Logging: irreversible identifiers only
# ---------------------------------------------------------------------------


class TestRequestLogIdentity:
    def test_log_row_records_key_id_and_fingerprint_not_plaintext(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        raw, key_row = insert_key(harness.db, user=admin, version="v2", project=project,
                                  scopes=[SCOPE_MEMORIES_READ])

        resp = harness.client.get("/memories", params={"user_id": "alice"},
                                  headers={"X-API-Key": raw})
        assert resp.status_code == 200

        rows = harness.wait_logs(auth_type="api_key")
        assert rows, "expected a persisted request log row"
        row = rows[0]
        assert row.key_fingerprint == hashlib.sha256(raw.encode("utf-8")).hexdigest()
        assert row.api_key_id == key_row.id
        assert row.project_id == project.id
        assert raw not in row.path
        # No string column may contain the raw credential.
        for column in ("path", "auth_type", "key_fingerprint"):
            value = getattr(row, column)
            if isinstance(value, str):
                assert raw not in value

    def test_failed_scope_request_logs_fingerprint_and_degraded_flag(self, harness):
        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        raw, key_row = insert_key(harness.db, user=admin, version="v2", project=project,
                                  scopes=[SCOPE_MEMORIES_READ])
        resp = harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "x"}], "user_id": "alice"},
            headers={"X-API-Key": raw},
        )
        assert resp.status_code == 403
        rows = harness.wait_logs(status_code=403)
        assert rows
        assert rows[0].key_fingerprint == key_fingerprint(raw)
        assert rows[0].api_key_id == key_row.id

    def test_plaintext_key_never_appears_in_log_output(self, harness, caplog):
        import logging

        admin = make_user(harness.db)
        project = make_project(harness.db, admin)
        raw, _ = insert_key(harness.db, user=admin, version="v2", project=project,
                            scopes=[SCOPE_MEMORIES_READ])
        weird = "m0xk_" + "z" * 40

        with caplog.at_level(logging.DEBUG):
            harness.client.post(
                "/memories", json={"messages": [{"role": "user", "content": "x"}], "user_id": "alice"},
                headers={"X-API-Key": raw},
            )
            harness.client.get("/memories/mem-1", headers={"X-API-Key": weird})

        rendered = "\n".join(record.getMessage() for record in caplog.records)
        assert raw not in rendered
        assert weird not in rendered


# ---------------------------------------------------------------------------
# 6. Management API: projects and keys over HTTP
# ---------------------------------------------------------------------------


class TestManagementAPI:
    def test_project_and_scoped_key_crud_flow(self, harness):
        admin = make_user(harness.db)
        headers = admin_headers(admin)

        project_resp = harness.client.post("/projects", json={"name": "Team Alpha"}, headers=headers)
        assert project_resp.status_code == 201, project_resp.text
        project = project_resp.json()
        assert project["name"] == "Team Alpha"
        project_id = project["id"]

        key_resp = harness.client.post(
            "/api-keys",
            json={"label": "ci", "project_id": project_id, "scopes": ["memories:read", "memories:write"]},
            headers=headers,
        )
        assert key_resp.status_code == 201, key_resp.text
        key_body = key_resp.json()
        assert key_body["key"].startswith("m0pk_")
        assert key_body["key_version"] == "v2"
        assert key_body["project_id"] == project_id
        assert set(key_body["scopes"]) == {"memories:read", "memories:write"}

        key_headers = {"X-API-Key": key_body["key"]}
        assert harness.client.get("/memories", params={"user_id": "alice"}, headers=key_headers).status_code == 200
        assert harness.client.post(
            "/memories", json={"messages": [{"role": "user", "content": "hi"}], "user_id": "alice"},
            headers=key_headers,
        ).status_code == 200
        # No delete scope.
        assert harness.client.delete("/memories/mem-1", headers=key_headers).status_code == 403

        listed = harness.client.get("/api-keys", headers=headers)
        assert listed.status_code == 200
        assert any(k["id"] == key_body["id"] for k in listed.json())

        # Deleting the project removes its keys; the credential stops working.
        deleted = harness.client.delete(f"/projects/{project_id}", headers=headers)
        assert deleted.status_code == 200
        assert harness.client.get("/memories/mem-1", headers=key_headers).status_code == 401

    def test_create_scoped_key_without_project_rejected(self, harness):
        admin = make_user(harness.db)
        resp = harness.client.post(
            "/api-keys", json={"label": "bad", "scopes": ["memories:read"]},
            headers=admin_headers(admin),
        )
        assert resp.status_code == 400

    def test_project_scoped_key_only_sees_own_project(self, harness):
        admin = make_user(harness.db)
        p1 = make_project(harness.db, admin, name="P1")
        p2 = make_project(harness.db, admin, name="P2")
        raw, _ = insert_key(harness.db, user=admin, version="v2", project=p1,
                            scopes=["projects:read"])
        resp = harness.client.get("/projects", headers={"X-API-Key": raw})
        assert resp.status_code == 200
        ids = {p["id"] for p in resp.json()}
        assert ids == {str(p1.id)}
        assert str(p2.id) not in ids

    def test_api_key_revoke_still_works(self, harness):
        admin = make_user(harness.db)
        raw, row = insert_key(harness.db, user=admin, version="v2",
                              project=make_project(harness.db, admin),
                              scopes=[SCOPE_MEMORIES_READ, SCOPE_API_KEYS_MANAGE])
        # A key holding api-keys:manage can revoke itself via the management API.
        resp = harness.client.delete(f"/api-keys/{row.id}", headers={"X-API-Key": raw})
        assert resp.status_code == 200
        assert harness.client.get("/memories/mem-1", headers={"X-API-Key": raw}).status_code == 401

    def test_malformed_key_id_returns_404(self, harness):
        admin = make_user(harness.db)
        resp = harness.client.delete("/api-keys/not-a-uuid", headers=admin_headers(admin))
        assert resp.status_code == 404

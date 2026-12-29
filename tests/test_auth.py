from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.testclient import TestClient
from jwt import PyJWKClientConnectionError, PyJWKClientError

from app.core.auth import (
    parse_byok_header,
    require_authenticated_client,
    resolve_owner_sub,
)
from app.core.config import Settings, get_settings
from app.core.crypto import sha256_text
from app.main import app, get_rag_service
from app.research.dependencies import get_research_repository
from app.research.models import ResearchSource, ResearchSourceKind, SourceAccessLevel
from app.research.store import ResearchRepository


@pytest.fixture
def entra_rsa_key(monkeypatch):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    class FakeJwksClient:
        def get_signing_key_from_jwt(self, token: str):
            return SimpleNamespace(key=public_key)

    monkeypatch.setattr(
        "app.core.auth._entra_jwks_client",
        lambda tenant_id: FakeJwksClient(),
    )
    return private_key


def _entra_settings(**overrides) -> Settings:
    defaults = {
        "identity_provider": "entra_id",
        "entra_tenant_id": "test-tenant-001",
        "entra_api_audience": "api://synqra-scholar-api",
        "allow_visitor_byok": True,
        "_env_file": None,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _entra_token(private_key, **overrides) -> str:
    now = datetime.now(UTC)
    claims = {
        "iss": "https://login.microsoftonline.com/test-tenant-001/v2.0",
        "sub": "entra-user-123",
        "tid": "test-tenant-001",
        "aud": "api://synqra-scholar-api",
        "iat": now,
        "exp": now + timedelta(minutes=10),
        **overrides,
    }
    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "entra-kid-1"},
    )


def _credentials(token: str) -> HTTPAuthorizationCredentials:
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)


def _valid_production_kwargs() -> dict:
    return {
        "APP_ENV": "production",
        "identity_provider": "entra_id",
        "entra_tenant_id": "prod-tenant-uuid",
        "entra_api_audience": "api://prod-synqra-scholar",
        "gemini_api_keys": ["AIzaSyProdGeminiKey000000000001"],
        "byok_master_key": "prod-random-master-secret-at-least-32-chars!!",
        "document_storage_backend": "r2",
        "r2_account_id": "cf-account-123",
        "r2_bucket": "synqra-prod-pdfs",
        "r2_access_key_id": "r2-access-key",
        "r2_secret_access_key": "r2-secret-key",
        "research_database_url": (
            "postgresql+psycopg://scholar:secret@ep-cool-sky.us-east-2.aws.neon.tech/neondb"
        ),
        "cors_allowed_origins": ["https://scholar.synqra.example"],
        "_env_file": None,
    }


# =========================================================================
# 1. Production Configuration & Guardrails
# =========================================================================


def test_production_settings_fail_closed_without_required_integrations():
    with pytest.raises(ValueError, match="Production configuration is incomplete"):
        Settings(APP_ENV="production", _env_file=None)


def test_production_settings_accept_complete_remote_configuration():
    settings = Settings(**_valid_production_kwargs())
    assert settings.app_environment == "production"
    assert settings.identity_provider == "entra_id"
    assert settings.effective_gemini_keys == ["AIzaSyProdGeminiKey000000000001"]


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"identity_provider": "local_dev"}, "IDENTITY_PROVIDER=entra_id"),
        ({"entra_tenant_id": ""}, "ENTRA_TENANT_ID"),
        ({"entra_api_audience": ""}, "ENTRA_API_AUDIENCE"),
        ({"gemini_api_keys": [], "gemini_api_key": ""}, "GEMINI_API_KEYS or GEMINI_API_KEY"),
        (
            {"byok_master_key": "local-dev-insecure-master-key-change-in-prod"},
            "BYOK_MASTER_KEY",
        ),
        ({"byok_master_key": "too-short-secret"}, "BYOK_MASTER_KEY"),
        ({"document_storage_backend": "local"}, "DOCUMENT_STORAGE_BACKEND=r2"),
        ({"r2_secret_access_key": ""}, "DOCUMENT_STORAGE_BACKEND=r2"),
        (
            {"research_database_url": "sqlite:///./data/research.db"},
            "remote PostgreSQL RESEARCH_DATABASE_URL",
        ),
        (
            {"research_database_url": "postgresql+psycopg://u:p@localhost:5432/research"},
            "remote PostgreSQL RESEARCH_DATABASE_URL",
        ),
        (
            {"research_database_url": "postgresql://u:p@127.0.0.1:5432/research"},
            "remote PostgreSQL RESEARCH_DATABASE_URL",
        ),
    ],
)
def test_production_settings_reject_each_missing_or_local_dependency(
    overrides: dict,
    expected_fragment: str,
):
    kwargs = _valid_production_kwargs()
    kwargs.update(overrides)
    with pytest.raises(ValueError, match=expected_fragment):
        Settings(**kwargs)


def test_wildcard_cors_origin_is_rejected():
    with pytest.raises(ValueError, match="explicit origins"):
        Settings(cors_allowed_origins=["*"], _env_file=None)


# =========================================================================
# 2. Microsoft Entra ID RS256 Verification & Local Dev Mode
# =========================================================================


def test_local_dev_authentication_allows_anonymous_and_dev_user_tokens():
    settings = Settings(identity_provider="local_dev", _env_file=None)

    assert require_authenticated_client(None, settings, {}) is None
    assert resolve_owner_sub(None, settings) == "local-development"

    dev_principal = require_authenticated_client(
        _credentials("dev-user:researcher-42"),
        settings,
        {},
    )
    assert dev_principal == {"sub": "dev:researcher-42"}
    assert resolve_owner_sub(dev_principal, settings) == "dev:researcher-42"


def test_entra_id_valid_rs256_access_token_is_accepted(entra_rsa_key):
    settings = _entra_settings()
    token = _entra_token(entra_rsa_key)

    claims = require_authenticated_client(_credentials(token), settings, {})

    assert claims is not None
    assert claims["sub"] == "entra-user-123"
    assert claims["tid"] == "test-tenant-001"
    assert claims["aud"] == "api://synqra-scholar-api"


@pytest.mark.parametrize(
    "claim_overrides",
    [
        {"tid": "wrong-tenant"},
        {"iss": "https://login.microsoftonline.com/wrong-tenant/v2.0"},
        {"aud": "api://wrong-audience"},
        {"sub": "   "},
    ],
)
def test_entra_id_rejects_wrong_tenant_audience_or_empty_sub(
    entra_rsa_key,
    claim_overrides: dict,
):
    settings = _entra_settings()
    token = _entra_token(entra_rsa_key, **claim_overrides)

    with pytest.raises(HTTPException) as exc_info:
        require_authenticated_client(_credentials(token), settings, {})

    assert exc_info.value.status_code == 401
    assert exc_info.value.headers == {"WWW-Authenticate": "Bearer"}


def test_entra_id_rejects_expired_token(entra_rsa_key):
    settings = _entra_settings()
    past = datetime.now(UTC) - timedelta(minutes=10)
    token = _entra_token(
        entra_rsa_key,
        iat=past - timedelta(minutes=5),
        exp=past,
    )

    with pytest.raises(HTTPException) as exc_info:
        require_authenticated_client(_credentials(token), settings, {})

    assert exc_info.value.status_code == 401


def test_entra_id_rejects_invalid_rsa_signature(entra_rsa_key):
    rogue_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    settings = _entra_settings()

    with pytest.raises(HTTPException) as exc_info:
        require_authenticated_client(
            _credentials(_entra_token(rogue_key)),
            settings,
            {},
        )

    assert exc_info.value.status_code == 401


def test_entra_id_jwks_connection_failure_returns_503(monkeypatch, entra_rsa_key):
    class UnreachableJwksClient:
        def get_signing_key_from_jwt(self, token: str):
            raise PyJWKClientConnectionError("JWKS endpoint unreachable")

    monkeypatch.setattr(
        "app.core.auth._entra_jwks_client",
        lambda tenant_id: UnreachableJwksClient(),
    )
    settings = _entra_settings()

    with pytest.raises(HTTPException) as exc_info:
        require_authenticated_client(
            _credentials(_entra_token(entra_rsa_key)),
            settings,
            {},
        )

    assert exc_info.value.status_code == 503
    assert "Unable to verify identity provider keys" in exc_info.value.detail


def test_entra_id_unknown_kid_error_returns_401(monkeypatch, entra_rsa_key):
    class FailingJwksClient:
        def get_signing_key_from_jwt(self, token: str):
            raise PyJWKClientError("Unable to find a signing key matching kid")

    monkeypatch.setattr(
        "app.core.auth._entra_jwks_client",
        lambda tenant_id: FailingJwksClient(),
    )
    settings = _entra_settings()

    with pytest.raises(HTTPException) as exc_info:
        require_authenticated_client(
            _credentials(_entra_token(entra_rsa_key)),
            settings,
            {},
        )

    assert exc_info.value.status_code == 401


# =========================================================================
# 3. Unauthenticated Visitor Browser-Only BYOK
# =========================================================================


def test_visitor_byok_grants_isolated_deterministic_ownership_when_allowed():
    settings = _entra_settings(allow_visitor_byok=True)
    raw_key_a = "gsk_visitor_alpha_secret_key_123456"
    raw_key_b = "gsk_visitor_bravo_secret_key_654321"

    byok_a = parse_byok_header(json.dumps({"groq": [raw_key_a], "strict_byok": True}))
    byok_b = parse_byok_header(json.dumps({"groq": [raw_key_b]}))

    principal_a = require_authenticated_client(None, settings, byok_a)
    principal_b = require_authenticated_client(None, settings, byok_b)

    expected_sub_a = f"visitor-byok:{sha256_text(raw_key_a)[:24]}"
    assert principal_a == {"sub": expected_sub_a, "is_visitor_byok": True}
    assert principal_b is not None
    assert principal_b["sub"] != principal_a["sub"]
    assert raw_key_a not in principal_a["sub"]


def test_visitor_byok_rejected_with_401_when_disabled_or_missing_keys():
    disabled_settings = _entra_settings(allow_visitor_byok=False)
    byok = parse_byok_header(json.dumps({"gemini": ["AIzaVisitorKey1234567890"]}))

    with pytest.raises(HTTPException) as disabled_exc:
        require_authenticated_client(None, disabled_settings, byok)
    assert disabled_exc.value.status_code == 401
    assert disabled_exc.value.headers == {"WWW-Authenticate": "Bearer"}

    enabled_settings = _entra_settings(allow_visitor_byok=True)
    empty_byok = parse_byok_header(json.dumps({"strict_byok": True}))
    with pytest.raises(HTTPException) as missing_exc:
        require_authenticated_client(None, enabled_settings, empty_byok)
    assert missing_exc.value.status_code == 401


@pytest.mark.parametrize(
    ("raw_header", "expected_detail"),
    [
        ("{not-valid-json", "must be valid JSON"),
        (json.dumps(["not", "an", "object"]), "must be a JSON object"),
        ("x" * 16_385, "exceeds maximum allowed size"),
    ],
)
def test_malformed_byok_header_returns_400(raw_header: str, expected_detail: str):
    app.dependency_overrides[get_settings] = lambda: _entra_settings(allow_visitor_byok=True)
    try:
        response = TestClient(app).post(
            "/questions",
            headers={"X-SYNQRA-BYOK": raw_header},
            json={"question": "Test malformed header"},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


def test_question_endpoint_requires_auth_or_byok_under_entra_id():
    rag = Mock()
    rag.answer.return_value = {"answer": "Visitor BYOK answer.", "citations": []}
    app.dependency_overrides[get_settings] = lambda: _entra_settings(allow_visitor_byok=True)
    app.dependency_overrides[get_rag_service] = lambda: rag
    try:
        client = TestClient(app)
        unauth = client.post("/questions", json={"question": "hello"})
        assert unauth.status_code == 401
        assert unauth.headers["www-authenticate"] == "Bearer"

        visitor_resp = client.post(
            "/questions",
            headers={
                "X-SYNQRA-BYOK": json.dumps({"gemini": ["AIzaSyVisitorKey000000123"]})
            },
            json={"question": "hello"},
        )
        assert visitor_resp.status_code == 200
        assert visitor_resp.json()["answer"] == "Visitor BYOK answer."
        passed_owner = rag.answer.call_args.kwargs["owner_id"]
        assert passed_owner.startswith("visitor-byok:")
    finally:
        app.dependency_overrides.clear()


# =========================================================================
# 4. Cross-User Tenant Isolation (/documents/{job_id} & /workspaces)
# =========================================================================


def test_cross_user_isolation_on_document_jobs_and_workspaces(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'tenant-isolation.db'}"
    repository = ResearchRepository(db_url)
    repository.create_schema()
    settings = Settings(
        _env_file=None,
        research_database_url=db_url,
    )

    # User A creates a PDF ingestion job in the unified ResearchRepository
    ws_a = repository.get_or_create_default_workspace("user-alpha")
    src_a = repository.add_source(
        ResearchSource(
            source_id=uuid4(),
            workspace_id=ws_a.workspace_id,
            kind=ResearchSourceKind.UPLOADED_PDF,
            title="alpha-private.pdf",
            access_level=SourceAccessLevel.USER_PROVIDED,
            ingestion_status="queued",
        ),
        "user-alpha",
    )
    job_a = repository.enqueue_pdf_job(
        "user-alpha",
        ws_a.workspace_id,
        src_a.source_id,
        "alpha-private.pdf",
    )
    job_id = str(job_a["job_id"])

    active_user = {"sub": "user-alpha"}
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_research_repository] = lambda: repository
    app.dependency_overrides[require_authenticated_client] = lambda: active_user
    try:
        with TestClient(app) as client:
            # User A creates a dedicated research workspace and can read their PDF job
            create_ws = client.post(
                "/api/v1/research/workspaces",
                json={"title": "Alpha Confidential Workspace"},
            )
            assert create_ws.status_code == 201
            workspace_id = create_ws.json()["workspace_id"]

            own_job = client.get(f"/documents/{job_id}")
            assert own_job.status_code == 200
            assert own_job.json()["filename"] == "alpha-private.pdf"

            # Switch to User B: cannot read User A's job, read User A's workspace, or delete it
            active_user = {"sub": "user-bravo"}

            other_job = client.get(f"/documents/{job_id}")
            assert other_job.status_code == 404

            bravo_list = client.get("/api/v1/research/workspaces")
            assert bravo_list.status_code == 200
            assert bravo_list.json() == []

            bravo_get_ws = client.get(f"/api/v1/research/workspaces/{workspace_id}")
            assert bravo_get_ws.status_code == 404

            bravo_delete_ws = client.delete(f"/api/v1/research/workspaces/{workspace_id}")
            assert bravo_delete_ws.status_code == 404

            # Switch back to User A: workspace is still intact
            active_user = {"sub": "user-alpha"}
            alpha_get_ws = client.get(f"/api/v1/research/workspaces/{workspace_id}")
            assert alpha_get_ws.status_code == 200
            assert alpha_get_ws.json()["title"] == "Alpha Confidential Workspace"
    finally:
        app.dependency_overrides.clear()
        repository.close()


def test_cors_preflight_allows_flutter_web_ports_and_w3c_traceparent_headers():
    with TestClient(app) as client:
        for origin in (
            "http://localhost:7357",
            "http://localhost:8080",
            "http://localhost:58412",
            "http://127.0.0.1:8080",
            "http://localhost:5173",
        ):
            preflight = client.options(
                "/api/v1/research/workspaces",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": (
                        "authorization,content-type,idempotency-key,"
                        "x-synqra-byok,traceparent,tracestate"
                    ),
                },
            )
            assert preflight.status_code == 200, f"Preflight failed for {origin}"
            assert preflight.headers.get("access-control-allow-origin") == origin
            allowed = {
                h.strip().lower()
                for h in preflight.headers.get("access-control-allow-headers", "").split(",")
            }
            assert {
                "authorization",
                "content-type",
                "idempotency-key",
                "x-synqra-byok",
                "traceparent",
                "tracestate",
            }.issubset(allowed)

        blocked = client.options(
            "/api/v1/research/workspaces",
            headers={
                "Origin": "https://untrusted.example.org",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,traceparent",
            },
        )
        assert "access-control-allow-origin" not in blocked.headers


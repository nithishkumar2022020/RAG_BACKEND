import json
from functools import lru_cache
from typing import Annotated, Any

import httpx
import jwt
from fastapi import Depends, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient, PyJWKClientConnectionError, PyJWKClientError
from jwt.exceptions import InvalidTokenError

from app.core.config import Settings, get_settings
from app.core.crypto import sha256_text

bearer_scheme = HTTPBearer(auto_error=False)

ALLOWED_BYOK_PROVIDERS = {
    "gemini",
    "groq",
    "cerebras",
    "github_models",
    "mistral",
    "sambanova",
    "openrouter",
    "cloudflare_ai",
    "voyage",
    "jina",
    "cohere",
    "openai",
}


@lru_cache(maxsize=4)
def _entra_jwks_client(tenant_id: str) -> PyJWKClient:
    return PyJWKClient(
        f"https://login.microsoftonline.com/{tenant_id}/discovery/v2.0/keys",
        cache_jwk_set=True,
        timeout=5,
    )


@lru_cache(maxsize=8)
def _oidc_jwks_client(jwks_uri: str) -> PyJWKClient:
    return PyJWKClient(jwks_uri, cache_jwk_set=True, timeout=5)


def parse_byok_header(raw_header: str | None) -> dict[str, Any]:
    """Parse optional X-SYNQRA-BYOK JSON header containing browser-session API keys."""
    if not raw_header or not raw_header.strip():
        return {}
    if len(raw_header) > 16_384:
        raise HTTPException(400, "X-SYNQRA-BYOK header exceeds maximum allowed size")
    try:
        parsed = json.loads(raw_header)
    except json.JSONDecodeError as error:
        raise HTTPException(400, "X-SYNQRA-BYOK header must be valid JSON") from error
    if not isinstance(parsed, dict):
        raise HTTPException(400, "X-SYNQRA-BYOK header must be a JSON object")

    normalized: dict[str, Any] = {"strict_byok": bool(parsed.get("strict_byok", False))}
    keys_by_provider: dict[str, list[str]] = {}
    for provider in ALLOWED_BYOK_PROVIDERS:
        val = parsed.get(provider)
        if val is None:
            continue
        if isinstance(val, str) and val.strip():
            keys_by_provider[provider] = [val.strip()]
        elif isinstance(val, list):
            cleaned = [str(item).strip() for item in val if isinstance(item, str) and item.strip()]
            if cleaned:
                keys_by_provider[provider] = cleaned[:5]
    if keys_by_provider:
        normalized["keys"] = keys_by_provider
    return normalized


def get_request_byok(
    x_synqra_byok: Annotated[str | None, Header(alias="X-SYNQRA-BYOK")] = None,
) -> dict[str, Any]:
    return parse_byok_header(x_synqra_byok)


def require_authenticated_client(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
    settings: Annotated[Settings, Depends(get_settings)],
    byok: Annotated[dict[str, Any], Depends(get_request_byok)],
) -> dict[str, Any] | None:
    if settings.identity_provider in {"entra_id", "multi_oidc"}:
        if credentials is not None:
            if settings.identity_provider == "multi_oidc":
                return _authenticate_multi_oidc(credentials, settings)
            return _authenticate_entra(credentials, settings)
        # Allow unauthenticated website visitors ONLY when they explicitly supply their own BYOK key
        if settings.allow_visitor_byok and byok.get("keys"):
            first_provider = min(byok["keys"].keys())
            first_key = byok["keys"][first_provider][0]
            visitor_sub = f"visitor-byok:{sha256_text(first_key)[:24]}"
            return {"sub": visitor_sub, "is_visitor_byok": True}
        raise HTTPException(
            401,
            "A valid access token (or Browser BYOK key) is required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Local development mode
    if credentials is not None and credentials.scheme.lower() == "bearer":
        token_val = credentials.credentials.strip()
        if token_val.startswith("dev-user:"):
            user_id = token_val.partition(":")[2].strip()
            if user_id:
                return {"sub": f"dev:{user_id}"}
    return None


def resolve_owner_sub(
    principal: Annotated[dict[str, Any] | None, Depends(require_authenticated_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    if principal is not None:
        subject = principal.get("sub")
        if isinstance(subject, str) and subject.strip():
            return subject.strip()
        raise HTTPException(401, "Authenticated identity is missing a subject")
    if settings.app_environment == "production":
        raise HTTPException(401, "Authentication is required")
    return "local-development"


def _authenticate_entra(
    credentials: HTTPAuthorizationCredentials | None,
    settings: Settings,
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            401,
            "A valid Entra ID access token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    issuer = f"https://login.microsoftonline.com/{settings.entra_tenant_id}/v2.0"
    try:
        signing_key = _entra_jwks_client(settings.entra_tenant_id).get_signing_key_from_jwt(
            credentials.credentials
        )
    except PyJWKClientConnectionError as error:
        raise HTTPException(503, "Unable to verify identity provider keys") from error
    except PyJWKClientError as error:
        raise HTTPException(
            401,
            "Invalid Entra ID access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    try:
        claims = jwt.decode(
            credentials.credentials,
            signing_key.key,
            algorithms=["RS256"],
            issuer=issuer,
            audience=settings.entra_api_audience,
            options={
                "require": ["exp", "iat", "sub", "iss", "aud", "tid"],
            },
        )
    except InvalidTokenError as error:
        raise HTTPException(
            401,
            "Invalid Entra ID access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    if (
        claims.get("tid") != settings.entra_tenant_id
        or not isinstance(claims.get("sub"), str)
        or not claims["sub"].strip()
    ):
        raise HTTPException(
            401,
            "Entra ID access token is not authorized for this tenant",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return claims


def _authenticate_multi_oidc(
    credentials: HTTPAuthorizationCredentials | None,
    settings: Settings,
) -> dict[str, Any]:
    """Verify Researcher-Native OIDC / OAuth tokens (ORCID iD, Google, GitHub, or Entra ID)."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            401,
            "A valid ORCID, Google, GitHub, or Entra bearer token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = credentials.credentials.strip()

    # GitHub OAuth user access token (`gho_...` / `ghu_...`)
    if settings.github_oauth_enabled and token.startswith(("gho_", "ghu_")):
        return _verify_github_user_token(token)

    try:
        unverified = jwt.decode(token, options={"verify_signature": False})
    except InvalidTokenError as error:
        raise HTTPException(
            401,
            "Malformed OIDC bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    issuer = str(unverified.get("iss", "")).rstrip("/")

    # 1. ORCID iD Researcher OIDC (`https://orcid.org`)
    if issuer == "https://orcid.org" and settings.orcid_client_id:
        return _verify_standard_oidc_jwt(
            token,
            jwks_uri="https://orcid.org/oauth/jwks",
            expected_issuers=["https://orcid.org"],
            expected_audience=settings.orcid_client_id,
            provider_prefix="orcid",
        )

    # 2. Google OIDC (`https://accounts.google.com`)
    if issuer in {"https://accounts.google.com", "accounts.google.com"} and settings.google_oidc_client_id:
        return _verify_standard_oidc_jwt(
            token,
            jwks_uri="https://www.googleapis.com/oauth2/v3/certs",
            expected_issuers=["https://accounts.google.com", "accounts.google.com"],
            expected_audience=settings.google_oidc_client_id,
            provider_prefix="google",
        )

    # 3. Microsoft Entra ID
    if settings.entra_tenant_id and settings.entra_api_audience and "microsoftonline.com" in issuer:
        entra_claims = _authenticate_entra(credentials, settings)
        return {**entra_claims, "sub": f"entra:{entra_claims['sub']}"}

    raise HTTPException(
        401,
        "Unsupported or unconfigured OIDC token issuer",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _verify_standard_oidc_jwt(
    token: str,
    *,
    jwks_uri: str,
    expected_issuers: list[str],
    expected_audience: str,
    provider_prefix: str,
) -> dict[str, Any]:
    try:
        signing_key = _oidc_jwks_client(jwks_uri).get_signing_key_from_jwt(token)
    except PyJWKClientConnectionError as error:
        raise HTTPException(503, "Unable to verify OIDC provider keys") from error
    except PyJWKClientError as error:
        raise HTTPException(
            401,
            f"Invalid {provider_prefix} OIDC token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from error

    last_err: Exception | None = None
    claims: dict[str, Any] | None = None
    for iss in expected_issuers:
        try:
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256"],
                issuer=iss,
                audience=expected_audience,
                options={"require": ["exp", "iat", "sub", "iss", "aud"]},
            )
            break
        except InvalidTokenError as error:
            last_err = error
    if claims is None:
        raise HTTPException(
            401,
            f"Invalid {provider_prefix} OIDC token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from last_err

    raw_sub = claims.get("sub")
    if not isinstance(raw_sub, str) or not raw_sub.strip():
        raise HTTPException(
            401,
            f"{provider_prefix} OIDC token missing subject",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {**claims, "sub": f"{provider_prefix}:{raw_sub.strip()}", "idp": provider_prefix}


def _verify_github_user_token(token: str) -> dict[str, Any]:
    try:
        resp = httpx.get(
            "https://api.github.com/user",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "SYNQRA-Scholar-Auth",
            },
            timeout=5.0,
        )
    except httpx.RequestError as error:
        raise HTTPException(503, "Unable to contact GitHub identity API") from error

    if resp.status_code != 200:
        raise HTTPException(
            401,
            "Invalid GitHub OAuth access token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    profile = resp.json()
    gh_id = profile.get("id")
    if not gh_id:
        raise HTTPException(401, "GitHub profile did not return a stable user ID")
    return {
        "sub": f"github:{gh_id}",
        "login": profile.get("login"),
        "name": profile.get("name"),
        "idp": "github",
    }

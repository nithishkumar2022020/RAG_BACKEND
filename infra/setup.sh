#!/usr/bin/env bash
# ==============================================================================
# SYNQRA Scholar — Idempotent Forever-$0 Cloud Provisioning Script
# ==============================================================================
# Provisions and reconciles:
#   1. Azure Resource Group in `southeastasia`
#   2. Microsoft Entra ID API + SPA PKCE App Registrations (50k MAU Always-Free)
#   3. Neon Serverless PostgreSQL (`ap-southeast-1`) `vector` extension check
#   4. Cloudflare R2 bucket (10 GB Always-Free) & Cloudflare Pages project
#   5. Azure Container Apps (`minReplicas: 0`) + Manual Jobs via `main.bicep`
#
# SECURITY: Never enables `set -x` and never prints secret values to stdout/stderr.
# ==============================================================================

# Fail immediately on unhandled command errors, unset variables, or pipeline failures.
set -euo pipefail

# Resolve the absolute directory containing this script regardless of caller cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Resolve the repository root directory for Bicep and Python helper paths.
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Point to the Forever-$0 Azure Resource Group Bicep template.
BICEP_FILE="${SCRIPT_DIR}/azure/main.bicep"

# Default dry-run and Cloudflare-skip flags to false unless passed on the command line.
DRY_RUN=false
SKIP_CLOUDFLARE=false

# Print usage instructions without exposing any environment variable values.
usage() {
  cat <<'EOF'
Usage: ./infra/setup.sh [--dry-run] [--skip-cloudflare] [--help]

Options:
  --dry-run          Validate required inputs and print planned idempotent steps (secrets redacted) without mutating cloud resources.
  --skip-cloudflare  Skip Wrangler R2/Pages reconciliation when those resources already exist.
  --help             Show this help message and exit.

Required Environment Variables:
  AZURE_SUBSCRIPTION_ID    Azure subscription GUID
  RESEARCH_DATABASE_URL    Neon Singapore PostgreSQL URL (postgresql+psycopg://...?sslmode=require)
  GEMINI_API_KEYS          Comma-separated Google AI Studio free API keys
  R2_ACCOUNT_ID            Cloudflare Account ID
  R2_ACCESS_KEY_ID         Cloudflare R2 S3 Access Key ID
  R2_SECRET_ACCESS_KEY     Cloudflare R2 S3 Secret Access Key

Optional Environment Variables:
  BYOK_MASTER_KEY          >=32-char master key (auto-generated via openssl if omitted)
  AZURE_RESOURCE_GROUP     Defaults to rg-synqra-scholar
  AZURE_LOCATION           Defaults to southeastasia
  ENVIRONMENT_NAME         Defaults to synqra
  CONTAINER_IMAGE          Defaults to ghcr.io/nithishkumar2022020/rag_backend:latest
  GHCR_USERNAME            Optional GHCR username for private image pulls
  GHCR_READ_TOKEN          Optional GHCR read:packages token for private image pulls
  CF_PAGES_PROJECT         Defaults to synqra-scholar
  R2_BUCKET                Defaults to synqra-documents
  R2_PREFIX                Defaults to documents
  GROQ_API_KEYS            Optional comma-separated Groq API keys
  CEREBRAS_API_KEYS        Optional comma-separated Cerebras API keys
  OPENROUTER_API_KEYS      Optional comma-separated OpenRouter API keys
  RESEARCH_CONTACT_EMAIL   Optional polite-pool scholarly API contact email
  BUDGET_ALERT_EMAIL       Optional email for the $1.00 ($0.01 at 1%) Azure budget alert
  CORS_ALLOWED_ORIGINS     Optional comma-separated list of explicit frontend origins
EOF
}

# Parse command-line flags strictly.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    --skip-cloudflare)
      SKIP_CLOUDFLARE=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# Emit structured progress logs to stderr/stdout without echoing sensitive values.
log() {
  printf '[synqra-setup] %s\n' "$*"
}

# Load `.env.deploy` if present so operators can keep deployment config out of shell history.
if [[ -f "${REPO_ROOT}/.env.deploy" ]]; then
  log "Loading deployment variables from .env.deploy (values hidden)."
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env.deploy"
  set +a
fi

# Assign safe defaults for non-secret infrastructure identifiers.
AZURE_RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-rg-synqra-scholar}"
AZURE_LOCATION="${AZURE_LOCATION:-southeastasia}"
ENVIRONMENT_NAME="${ENVIRONMENT_NAME:-synqra}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-ghcr.io/nithishkumar2022020/rag_backend:latest}"
GHCR_USERNAME="${GHCR_USERNAME:-}"
GHCR_READ_TOKEN="${GHCR_READ_TOKEN:-}"
CF_PAGES_PROJECT="${CF_PAGES_PROJECT:-synqra-scholar}"
R2_BUCKET="${R2_BUCKET:-synqra-documents}"
R2_PREFIX="${R2_PREFIX:-documents}"
GROQ_API_KEYS="${GROQ_API_KEYS:-}"
CEREBRAS_API_KEYS="${CEREBRAS_API_KEYS:-}"
OPENROUTER_API_KEYS="${OPENROUTER_API_KEYS:-}"
RESEARCH_CONTACT_EMAIL="${RESEARCH_CONTACT_EMAIL:-}"
BUDGET_ALERT_EMAIL="${BUDGET_ALERT_EMAIL:-}"
ENTRA_TENANT_ID="${ENTRA_TENANT_ID:-}"
ENTRA_API_AUDIENCE="${ENTRA_API_AUDIENCE:-}"
ENTRA_SPA_CLIENT_ID="${ENTRA_SPA_CLIENT_ID:-}"
CORS_ALLOWED_ORIGINS="${CORS_ALLOWED_ORIGINS:-https://${CF_PAGES_PROJECT}.pages.dev}"

# Verify all required secret/account environment variables are non-empty by variable name only.
REQUIRED_VARS=(
  AZURE_SUBSCRIPTION_ID
  RESEARCH_DATABASE_URL
  GEMINI_API_KEYS
  R2_ACCOUNT_ID
  R2_ACCESS_KEY_ID
  R2_SECRET_ACCESS_KEY
)
MISSING_VARS=()
for var_name in "${REQUIRED_VARS[@]}"; do
  if [[ -z "${!var_name:-}" ]]; then
    MISSING_VARS+=("${var_name}")
  fi
done
if [[ ${#MISSING_VARS[@]} -gt 0 ]]; then
  echo "ERROR: Missing required environment variables: ${MISSING_VARS[*]}" >&2
  exit 1
fi

# Generate a cryptographically strong 36-byte base64 BYOK master key when not pre-supplied.
if [[ -z "${BYOK_MASTER_KEY:-}" || "${#BYOK_MASTER_KEY}" -lt 32 ]]; then
  log "Generating random >=32-char BYOK_MASTER_KEY in memory via openssl (not printed)."
  BYOK_MASTER_KEY="$(openssl rand -base64 36 | tr -d '\n')"
fi

# Verify that the Forever-$0 Bicep template exists before touching any cloud APIs.
if [[ ! -f "${BICEP_FILE}" ]]; then
  echo "ERROR: Bicep template not found at ${BICEP_FILE}" >&2
  exit 1
fi

# Check required CLI binaries; fail in live mode or warn in `--dry-run` mode on stripped hosts.
check_cli() {
  local cmd="$1"
  local install_hint="$2"
  if command -v "${cmd}" >/dev/null 2>&1; then
    log "Verified CLI dependency: ${cmd}"
  elif [[ "${DRY_RUN}" == "true" ]]; then
    log "[DRY-RUN] CLI '${cmd}' not installed locally (${install_hint}); continuing dry-run plan."
  else
    echo "ERROR: Required CLI '${cmd}' is not installed. ${install_hint}" >&2
    exit 1
  fi
}

# Check Azure CLI availability for resource group, Entra ID, and Bicep deployments.
check_cli "az" "Install via 'brew install azure-cli'."
# Check npx availability for executing Cloudflare Wrangler without global root installs.
if [[ "${SKIP_CLOUDFLARE}" == "false" ]]; then
  check_cli "npx" "Install Node.js LTS via 'brew install node'."
else
  log "Skipping Cloudflare Wrangler check (--skip-cloudflare); reusing existing R2/Pages resources."
fi
# Check psql or python3 availability for verifying Neon Postgres connectivity and pgvector.
if command -v psql >/dev/null 2>&1; then
  DB_CHECK_TOOL="psql"
  log "Verified database check tool: psql"
elif command -v python3 >/dev/null 2>&1; then
  DB_CHECK_TOOL="python3"
  log "Verified database check tool: python3"
elif [[ "${DRY_RUN}" == "true" ]]; then
  DB_CHECK_TOOL="psql"
  log "[DRY-RUN] Neither psql nor python3 found; continuing dry-run plan."
else
  echo "ERROR: Install 'psql' (libpq) or 'python3' (with psycopg) to verify Neon Postgres." >&2
  exit 1
fi

# Convert comma-separated CORS_ALLOWED_ORIGINS into a compact JSON array for Bicep array parameter binding.
CORS_ORIGINS_JSON="$(python3 -c '
import json, os
raw = os.environ.get("CORS_ALLOWED_ORIGINS", "")
items = [part.strip() for part in raw.split(",") if part.strip()]
print(json.dumps(items))
' 2>/dev/null || printf '["https://%s.pages.dev"]' "${CF_PAGES_PROJECT}")"

# Compute the first day of the current UTC month required by Azure Consumption Budgets.
BUDGET_START_DATE="$(date -u +%Y-%m-01T00:00:00Z)"

# Short-circuit mutating commands cleanly when `--dry-run` is active, printing redacted steps.
if [[ "${DRY_RUN}" == "true" ]]; then
  log "[DRY-RUN] 1/6 Set active Azure subscription: az account set --subscription ${AZURE_SUBSCRIPTION_ID}"
  log "[DRY-RUN] 2/6 Ensure resource group '${AZURE_RESOURCE_GROUP}' exists in '${AZURE_LOCATION}'."
  log "[DRY-RUN] 3/6 Reconcile Entra ID API ('${ENVIRONMENT_NAME}-scholar-api') + SPA PKCE ('${ENVIRONMENT_NAME}-scholar-spa') registrations."
  log "[DRY-RUN] 4/6 Verify Neon PostgreSQL TLS connection (<REDACTED>) and run 'CREATE EXTENSION IF NOT EXISTS vector;' via ${DB_CHECK_TOOL}."
  log "[DRY-RUN] 5/6 Ensure Cloudflare R2 bucket '${R2_BUCKET}' and Pages project '${CF_PAGES_PROJECT}' exist via npx wrangler."
  log "[DRY-RUN] 6/6 Run 'az deployment group what-if' + 'az deployment group create' on ${BICEP_FILE} (all secrets <REDACTED>) and trigger migration job."
  log "[DRY-RUN] Completed validation with zero cloud mutations."
  exit 0
fi

# Select the target Azure subscription explicitly so resources never land in the wrong tenant/sub.
az account set --subscription "${AZURE_SUBSCRIPTION_ID}"

# Resolve the active Entra tenant ID from the authenticated Azure CLI session when not pre-set.
if [[ -z "${ENTRA_TENANT_ID}" ]]; then
  ENTRA_TENANT_ID="$(az account show --query tenantId -o tsv)"
fi

# Idempotently create or update the Forever-$0 Azure Resource Group in `southeastasia`.
log "Ensuring Azure Resource Group '${AZURE_RESOURCE_GROUP}' exists in '${AZURE_LOCATION}'..."
az group create \
  --name "${AZURE_RESOURCE_GROUP}" \
  --location "${AZURE_LOCATION}" \
  --tags project=synqra-scholar tier=forever-free \
  --output none

# Reconcile Microsoft Entra ID API + SPA PKCE registrations when audience/client IDs are not pre-supplied.
API_APP_DISPLAY_NAME="${ENVIRONMENT_NAME}-scholar-api"
SPA_APP_DISPLAY_NAME="${ENVIRONMENT_NAME}-scholar-spa"

if [[ -z "${ENTRA_API_AUDIENCE}" ]]; then
  log "Reconciling Microsoft Entra ID API registration '${API_APP_DISPLAY_NAME}'..."
  # Look up an existing Entra application registration by display name for idempotency.
  API_APP_ID="$(az ad app list --display-name "${API_APP_DISPLAY_NAME}" --query "[0].appId" -o tsv)"
  if [[ -z "${API_APP_ID}" ]]; then
    # Create the Entra API application registration requesting v2.0 access tokens.
    API_APP_ID="$(az ad app create \
      --display-name "${API_APP_DISPLAY_NAME}" \
      --sign-in-audience AzureADMyOrg \
      --enable-access-token-issuance false \
      --query appId -o tsv)"
  fi
  # Set the deterministic Application ID URI (`api://<appId>`) used as ENTRA_API_AUDIENCE.
  ENTRA_API_AUDIENCE="api://${API_APP_ID}"
  az ad app update --id "${API_APP_ID}" --identifier-uris "${ENTRA_API_AUDIENCE}"
  # Expose the `access_as_user` delegated OAuth2 permission scope expected by MSAL (`web/src/lib/auth.tsx`).
  API_OBJECT_ID="$(az ad app show --id "${API_APP_ID}" --query id -o tsv)"
  EXISTING_SCOPE="$(az rest --method GET --uri "https://graph.microsoft.com/v1.0/applications/${API_OBJECT_ID}?\$select=api" --query "api.oauth2PermissionScopes[?value=='access_as_user'].id | [0]" -o tsv)"
  if [[ -z "${EXISTING_SCOPE}" ]]; then
    SCOPE_ID="$(python3 -c 'import uuid; print(uuid.uuid4())')"
    az rest \
      --method PATCH \
      --uri "https://graph.microsoft.com/v1.0/applications/${API_OBJECT_ID}" \
      --headers "Content-Type=application/json" \
      --body "{\"api\":{\"requestedAccessTokenVersion\":2,\"oauth2PermissionScopes\":[{\"id\":\"${SCOPE_ID}\",\"value\":\"access_as_user\",\"type\":\"User\",\"isEnabled\":true,\"adminConsentDisplayName\":\"Access SYNQRA Scholar API\",\"adminConsentDescription\":\"Allows the app to access SYNQRA Scholar on behalf of the signed-in user.\",\"userConsentDisplayName\":\"Access SYNQRA Scholar\",\"userConsentDescription\":\"Allows SYNQRA Scholar to access your research workspaces.\"}]}}" \
      --output none
  fi
  # Ensure a corresponding Enterprise Application service principal exists in the tenant.
  az ad sp create --id "${API_APP_ID}" --output none 2>/dev/null || true
fi

if [[ -z "${ENTRA_SPA_CLIENT_ID}" ]]; then
  log "Reconciling Microsoft Entra ID SPA PKCE registration '${SPA_APP_DISPLAY_NAME}'..."
  # Look up an existing SPA public client registration by display name for idempotency.
  ENTRA_SPA_CLIENT_ID="$(az ad app list --display-name "${SPA_APP_DISPLAY_NAME}" --query "[0].appId" -o tsv)"
  if [[ -z "${ENTRA_SPA_CLIENT_ID}" ]]; then
    # Create a secretless SPA registration configured for Authorization Code + PKCE.
    ENTRA_SPA_CLIENT_ID="$(az ad app create \
      --display-name "${SPA_APP_DISPLAY_NAME}" \
      --sign-in-audience AzureADMyOrg \
      --query appId -o tsv)"
  fi
  # Fetch the Microsoft Graph object ID so we can patch `spa.redirectUris` cleanly.
  SPA_OBJECT_ID="$(az ad app show --id "${ENTRA_SPA_CLIENT_ID}" --query id -o tsv)"
  # Patch the SPA redirect URIs for Cloudflare Pages production and localhost Vite dev.
  az rest \
    --method PATCH \
    --uri "https://graph.microsoft.com/v1.0/applications/${SPA_OBJECT_ID}" \
    --headers "Content-Type=application/json" \
    --body "{\"spa\":{\"redirectUris\":[\"https://${CF_PAGES_PROJECT}.pages.dev\",\"http://localhost:5173\"]}}" \
    --output none
  # Ensure a corresponding service principal exists for the SPA registration.
  az ad sp create --id "${ENTRA_SPA_CLIENT_ID}" --output none 2>/dev/null || true
fi

# Verify Neon Serverless PostgreSQL connectivity and idempotently enable the `pgvector` extension.
log "Verifying Neon PostgreSQL connectivity and ensuring 'vector' extension is enabled..."
if [[ "${DB_CHECK_TOOL}" == "psql" ]]; then
  # Normalize SQLAlchemy driver prefix (`postgresql+psycopg://` -> `postgresql://`) inside Python/subshell without echoing URL.
  PSQL_COMPAT_URL="${RESEARCH_DATABASE_URL/postgresql+psycopg:\/\//postgresql:\/\/}"
  psql "${PSQL_COMPAT_URL}" -v ON_ERROR_STOP=1 -q -c "CREATE EXTENSION IF NOT EXISTS vector;" >/dev/null
  unset PSQL_COMPAT_URL
else
  # Use psycopg via stdin script reading `RESEARCH_DATABASE_URL` directly from environment (never CLI args).
  python3 - <<'PY'
import os
import psycopg

raw_url = os.environ["RESEARCH_DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://", 1)
with psycopg.connect(raw_url, autocommit=True) as conn:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
PY
fi

if [[ "${SKIP_CLOUDFLARE}" == "true" ]]; then
  log "Skipping Cloudflare R2/Pages reconciliation (--skip-cloudflare); reusing '${R2_BUCKET}' and '${CF_PAGES_PROJECT}'."
else
  # Reconcile the Forever-Free Cloudflare R2 object storage bucket (`10 GB`, `$0` egress).
  log "Ensuring Cloudflare R2 bucket '${R2_BUCKET}' exists..."
  if ! CLOUDFLARE_ACCOUNT_ID="${R2_ACCOUNT_ID}" npx --yes wrangler r2 bucket list 2>/dev/null | grep -Fq "${R2_BUCKET}"; then
    # Create the R2 bucket hinted to APAC (`apac`) near Singapore (`southeastasia`).
    CLOUDFLARE_ACCOUNT_ID="${R2_ACCOUNT_ID}" npx --yes wrangler r2 bucket create "${R2_BUCKET}" --location apac >/dev/null
  fi

  # Reconcile the Forever-Free Cloudflare Pages project (`synqra-scholar`).
  log "Ensuring Cloudflare Pages project '${CF_PAGES_PROJECT}' exists..."
  if ! CLOUDFLARE_ACCOUNT_ID="${R2_ACCOUNT_ID}" npx --yes wrangler pages project list 2>/dev/null | grep -Fq "${CF_PAGES_PROJECT}"; then
    # Create the Cloudflare Pages static hosting project bound to the `main` production branch.
    CLOUDFLARE_ACCOUNT_ID="${R2_ACCOUNT_ID}" npx --yes wrangler pages project create "${CF_PAGES_PROJECT}" --production-branch main >/dev/null
  fi
fi

# Construct a temporary mode-0600 Bicep parameters JSON file so secrets are never passed on process argv (`ps aux`).
PARAMS_TMP="$(mktemp)"
chmod 600 "${PARAMS_TMP}"
# Guarantee temporary secret parameter file deletion on script exit, interrupt, or error.
trap 'rm -f "${PARAMS_TMP}"' EXIT

# Serialize Bicep parameters from environment variables using Python without printing any values.
CORS_ORIGINS_JSON="${CORS_ORIGINS_JSON}" \
BUDGET_START_DATE="${BUDGET_START_DATE}" \
ENTRA_TENANT_ID="${ENTRA_TENANT_ID}" \
ENTRA_API_AUDIENCE="${ENTRA_API_AUDIENCE}" \
ENTRA_SPA_CLIENT_ID="${ENTRA_SPA_CLIENT_ID}" \
BYOK_MASTER_KEY="${BYOK_MASTER_KEY}" \
PARAMS_TMP="${PARAMS_TMP}" \
python3 - <<'PY'
import json
import os
from pathlib import Path

params = {
    "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#",
    "contentVersion": "1.0.0.0",
    "parameters": {
        "environmentName": {"value": os.environ["ENVIRONMENT_NAME"]},
        "location": {"value": os.environ["AZURE_LOCATION"]},
        "containerImage": {"value": os.environ["CONTAINER_IMAGE"]},
        "ghcrUsername": {"value": os.environ.get("GHCR_USERNAME", "")},
        "ghcrReadToken": {"value": os.environ.get("GHCR_READ_TOKEN", "")},
        "entraTenantId": {"value": os.environ["ENTRA_TENANT_ID"]},
        "entraApiAudience": {"value": os.environ["ENTRA_API_AUDIENCE"]},
        "entraSpaClientId": {"value": os.environ.get("ENTRA_SPA_CLIENT_ID", "")},
        "corsAllowedOrigins": {"value": json.loads(os.environ["CORS_ORIGINS_JSON"])},
        "researchDatabaseUrl": {"value": os.environ["RESEARCH_DATABASE_URL"]},
        "byokMasterKey": {"value": os.environ["BYOK_MASTER_KEY"]},
        "geminiApiKeys": {"value": os.environ["GEMINI_API_KEYS"]},
        "groqApiKeys": {"value": os.environ.get("GROQ_API_KEYS", "")},
        "cerebrasApiKeys": {"value": os.environ.get("CEREBRAS_API_KEYS", "")},
        "openrouterApiKeys": {"value": os.environ.get("OPENROUTER_API_KEYS", "")},
        "r2AccountId": {"value": os.environ["R2_ACCOUNT_ID"]},
        "r2Bucket": {"value": os.environ["R2_BUCKET"]},
        "r2Prefix": {"value": os.environ["R2_PREFIX"]},
        "r2AccessKeyId": {"value": os.environ["R2_ACCESS_KEY_ID"]},
        "r2SecretAccessKey": {"value": os.environ["R2_SECRET_ACCESS_KEY"]},
        "researchContactEmail": {"value": os.environ.get("RESEARCH_CONTACT_EMAIL", "")},
        "budgetAlertEmail": {"value": os.environ.get("BUDGET_ALERT_EMAIL", "")},
        "budgetStartDate": {"value": os.environ["BUDGET_START_DATE"]},
    },
}
Path(os.environ["PARAMS_TMP"]).write_text(json.dumps(params), encoding="utf-8")
PY

# Preview exact Azure ARM infrastructure changes using `what-if` before applying them.
log "Running Azure Bicep what-if preflight against '${AZURE_RESOURCE_GROUP}'..."
az deployment group what-if \
  --resource-group "${AZURE_RESOURCE_GROUP}" \
  --template-file "${BICEP_FILE}" \
  --parameters "@${PARAMS_TMP}" \
  --no-pretty-print >/dev/null

# Apply the Forever-$0 Bicep deployment idempotently and capture non-secret resource outputs.
log "Deploying Forever-\$0 Azure Container Apps + capped Log Analytics infrastructure..."
DEPLOY_OUTPUTS="$(az deployment group create \
  --name "synqra-scholar-$(date -u +%Y%m%d%H%M%S)" \
  --resource-group "${AZURE_RESOURCE_GROUP}" \
  --template-file "${BICEP_FILE}" \
  --parameters "@${PARAMS_TMP}" \
  --query properties.outputs \
  --output json)"

# Extract non-secret deployment outputs (`apiUrl`, `migrationJobName`, `workerJobName`).
API_URL="$(printf '%s' "${DEPLOY_OUTPUTS}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["apiUrl"]["value"])')"
MIGRATION_JOB_NAME="$(printf '%s' "${DEPLOY_OUTPUTS}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["migrationJobName"]["value"])')"
WORKER_JOB_NAME="$(printf '%s' "${DEPLOY_OUTPUTS}" | python3 -c 'import json,sys; print(json.load(sys.stdin)["workerJobName"]["value"])')"

# Trigger the manual Alembic migration ACA job so Neon schema is at `head` before traffic arrives.
log "Triggering one-shot Alembic schema migration job '${MIGRATION_JOB_NAME}'..."
az containerapp job start \
  --resource-group "${AZURE_RESOURCE_GROUP}" \
  --name "${MIGRATION_JOB_NAME}" \
  --output none

# Print non-secret summary endpoints needed to build/deploy the Cloudflare Pages SPA.
log "Provisioning complete!"
log "  API Endpoint       : ${API_URL}"
log "  Worker Job         : ${WORKER_JOB_NAME} (Manual --drain-and-exit, \$0 idle)"
log "  Migration Job      : ${MIGRATION_JOB_NAME}"
log "  Entra Tenant ID    : ${ENTRA_TENANT_ID}"
log "  Entra API Audience : ${ENTRA_API_AUDIENCE}"
log "  Entra SPA ClientID : ${ENTRA_SPA_CLIENT_ID}"
log "  Cloudflare Pages   : https://${CF_PAGES_PROJECT}.pages.dev"

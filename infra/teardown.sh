#!/usr/bin/env bash
# ==============================================================================
# SYNQRA Scholar — Idempotent Teardown & Cleanup Script
# ==============================================================================
# Safely deletes the Forever-$0 Azure Resource Group (`rg-synqra-scholar`),
# optionally cleans up local Docker Compose containers/volumes, and prints exact
# commands for external data stores (Cloudflare Pages/R2, Neon, Entra ID) so
# persistent user corpora are never wiped accidentally without explicit intent.
# ==============================================================================

# Fail immediately on unhandled errors, unset variables, or pipeline failures.
set -euo pipefail

# Default confirmation, dry-run, and local-docker flags to false.
ASSUME_YES=false
DRY_RUN=false
CLEAN_LOCAL_DOCKER=false

# Print CLI usage instructions.
usage() {
  cat <<'EOF'
Usage: ./infra/teardown.sh [--yes] [--local-docker] [--dry-run] [--help]

Options:
  --yes            Skip interactive confirmation prompt and proceed with deletion.
  --local-docker   Also tear down local Docker Compose containers, networks, and named volumes.
  --dry-run        Print planned teardown actions without deleting any resources.
  --help           Show this help message and exit.

Environment Variables:
  AZURE_SUBSCRIPTION_ID   Optional Azure subscription GUID to select before deleting the resource group
  AZURE_RESOURCE_GROUP    Azure resource group to delete (defaults to rg-synqra-scholar)
  CF_PAGES_PROJECT        Cloudflare Pages project name for cleanup hints (defaults to synqra-scholar)
  R2_BUCKET               Cloudflare R2 bucket name for cleanup hints (defaults to synqra-documents)
EOF
}

# Parse command-line options strictly.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --yes|-y)
      ASSUME_YES=true
      shift
      ;;
    --local-docker)
      CLEAN_LOCAL_DOCKER=true
      shift
      ;;
    --dry-run)
      DRY_RUN=true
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

# Emit structured log messages.
log() {
  printf '[synqra-teardown] %s\n' "$*"
}

# Set default resource names matching `infra/setup.sh`.
AZURE_RESOURCE_GROUP="${AZURE_RESOURCE_GROUP:-rg-synqra-scholar}"
CF_PAGES_PROJECT="${CF_PAGES_PROJECT:-synqra-scholar}"
R2_BUCKET="${R2_BUCKET:-synqra-documents}"
AZURE_SUBSCRIPTION_ID="${AZURE_SUBSCRIPTION_ID:-}"

# Require `--yes` or interactive confirmation before executing destructive operations.
if [[ "${DRY_RUN}" == "false" && "${ASSUME_YES}" == "false" ]]; then
  if [[ ! -t 0 ]]; then
    echo "ERROR: Refusing non-interactive teardown without --yes." >&2
    exit 1
  fi
  printf "Confirm permanent deletion of Azure Resource Group '%s' (local-docker=%s)? [y/N]: " \
    "${AZURE_RESOURCE_GROUP}" "${CLEAN_LOCAL_DOCKER}"
  read -r confirmation
  if [[ ! "${confirmation}" =~ ^[Yy]([Ee][Ss])?$ ]]; then
    log "Teardown aborted by user."
    exit 0
  fi
fi

# Handle `--dry-run` cleanly without mutating Azure or Docker state.
if [[ "${DRY_RUN}" == "true" ]]; then
  log "[DRY-RUN] Would check if Azure Resource Group '${AZURE_RESOURCE_GROUP}' exists and run:"
  log "[DRY-RUN]   az group delete --name '${AZURE_RESOURCE_GROUP}' --yes --no-wait"
  if [[ "${CLEAN_LOCAL_DOCKER}" == "true" ]]; then
    log "[DRY-RUN] Would run: docker compose --profile research down -v --remove-orphans"
  fi
  log "[DRY-RUN] Completed teardown preview."
  exit 0
fi

# Delete the Azure Resource Group idempotently if `az` CLI is available.
if command -v az >/dev/null 2>&1; then
  # Select the specified Azure subscription when AZURE_SUBSCRIPTION_ID is provided.
  if [[ -n "${AZURE_SUBSCRIPTION_ID}" ]]; then
    az account set --subscription "${AZURE_SUBSCRIPTION_ID}"
  fi
  # Check resource group existence first so rerunning teardown is idempotent.
  if [[ "$(az group exists --name "${AZURE_RESOURCE_GROUP}")" == "true" ]]; then
    log "Initiating asynchronous deletion of Azure Resource Group '${AZURE_RESOURCE_GROUP}'..."
    az group delete --name "${AZURE_RESOURCE_GROUP}" --yes --no-wait
    log "Azure Resource Group deletion started in background."
  else
    log "Azure Resource Group '${AZURE_RESOURCE_GROUP}' does not exist; nothing to delete."
  fi
else
  log "Warning: 'az' CLI not found locally; skipped Azure Resource Group check."
fi

# Optionally stop and remove local Docker Compose containers and volumes.
if [[ "${CLEAN_LOCAL_DOCKER}" == "true" ]]; then
  if command -v docker >/dev/null 2>&1; then
    log "Stopping local Docker Compose services and removing volumes..."
    docker compose --profile research down -v --remove-orphans
  else
    log "Warning: 'docker' CLI not found locally; skipped Docker Compose cleanup."
  fi
else
  log "Local Docker volumes preserved (pass --local-docker or run 'docker compose --profile research down -v' to remove)."
fi

# Print explicit, non-destructive cleanup commands for external Forever-Free services.
cat <<EOF

[synqra-teardown] External Forever-Free Service Cleanup Hints (run manually if decommissioning data):
  1. Cloudflare Pages project:
       npx wrangler pages project delete ${CF_PAGES_PROJECT}
  2. Cloudflare R2 bucket (empty objects first in dashboard or rclone/aws-cli, then delete bucket):
       npx wrangler r2 bucket delete ${R2_BUCKET}
  3. Microsoft Entra ID app registrations (optional):
       az ad app list --filter "startswith(displayName, 'synqra-scholar-')" --query "[].{name:displayName,appId:appId}" -o table
  4. Neon Serverless PostgreSQL:
       Delete the Neon project or branch in https://console.neon.tech when no longer needed.
EOF

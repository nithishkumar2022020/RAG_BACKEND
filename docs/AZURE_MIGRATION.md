# Forever-$0 Cloud Architecture, Provisioning & Operations Runbook

This guide is the production infrastructure and operations runbook for **SYNQRA Scholar**. It documents the **Forever-$0** cloud topology defined in `infra/azure/main.bicep` and `DECISIONS.md`, idempotent bootstrap via `./infra/setup.sh`, secretless GitHub OIDC releases via `.github/workflows/deploy-azure.yml`, FinOps cost caps, and safe decommissioning via `./infra/teardown.sh`.

---

## 1. Why Forever-$0 (Replacing Legacy Paid Cloud Traps)

Earlier iterations and standard cloud reference templates rely on always-on VMs (EC2), 3-container Milvus stacks, Azure AI Search (`~$73–$250/mo`), Azure Database for PostgreSQL VMs, Azure Container Registry (`~$5+/mo`), Azure Key Vault per-operation secrets, and `minReplicas >= 1` workers. Even with zero active users, those architectures incur recurring monthly charges as soon as trial credits expire.

SYNQRA Scholar replaces every paid bottleneck with **permanent Always-Free** cloud services co-located in **Singapore (`southeastasia` / `ap-southeast-1`)**:

| Architectural Concern | Production Service | Always-Free Allowance | Steady / Idle Cost |
| :--- | :--- | :--- | :--- |
| **Web SPA & Edge CDN** | **Cloudflare Pages** (`synqra-scholar`) | Unlimited static requests & bandwidth | **$0.00/mo** |
| **Identity & OIDC PKCE** | **Microsoft Entra ID** (`entra_id`) | 50,000 Monthly Active Users (MAUs) | **$0.00/mo** |
| **Scale-to-Zero API** | **Azure Container Apps Consumption** (`synqra-api`, `0.5` vCPU / `1.0Gi`, `minReplicas: 0..2`) | 180,000 vCPU-s + 360,000 GiB-s + 2M reqs/mo | **$0.00/mo** |
| **On-Demand Worker** | **ACA Manual Job** (`synqra-worker-job`, `--drain-and-exit`, `replicaTimeout: 1800`) | Shares ACA Consumption Always-Free grant | **$0.00/mo** |
| **Schema Migrations** | **ACA Manual Job** (`synqra-migration-job`, `alembic upgrade head`, `replicaTimeout: 900`) | Runs once per release (~5–15 vCPU-s) | **$0.00/mo** |
| **Container Registry** | **GitHub Container Registry (`ghcr.io`)** | Free public container image hosting & pulls | **$0.00/mo** |
| **SQL + `pgvector` + FTS** | **Neon Serverless PostgreSQL 16** (`ap-southeast-1`, scale-to-zero) | 0.5 GB storage + 100 CU-hours/mo | **$0.00/mo** |
| **PDF Object Storage** | **Cloudflare R2** (`synqra-documents`) | 10 GB storage + **$0 egress** + 1M Class A / 10M Class B ops/mo | **$0.00/mo** |
| **Runtime Secrets** | **Native ACA Encrypted Secrets** (`@secure()` Bicep parameters) | Built into ACA at $0 | **$0.00/mo** |
| **Telemetry & FinOps** | **Log Analytics (`PerGB2018`)** (`dailyQuotaGb: 0.15`, 30d retention) + **$1 Budget (`1%` = $0.01 alert)** | 5 GB/mo Always-Free ingestion (`0.15 * 31 = 4.65 GB` max) | **$0.00/mo** |

---

## 2. Azure Resources Provisioned by `infra/azure/main.bicep`

`infra/azure/main.bicep` deploys strictly at `resourceGroup` scope (`rg-synqra-scholar`, default location `southeastasia`) with **zero** VNets, Private DNS Zones, ACR, Key Vault, Blob Storage, AI Search, or PostgreSQL Flexible Servers:

1. **`synqra-logs-<suffix>` (`Microsoft.OperationalInsights/workspaces`):** `PerGB2018` SKU with `retentionInDays: 30` and `workspaceCapping.dailyQuotaGb: 0.15`, mathematically guaranteeing monthly ingestion stays below the 5.0 GB Always-Free ceiling.
2. **`synqra-insights-<suffix>` (`Microsoft.Insights/components`):** Workspace-backed Application Insights receiving OpenTelemetry traces and stage metrics.
3. **`synqra-aca-env` (`Microsoft.App/managedEnvironments`):** Serverless `Consumption` workload profile streaming container logs to `synqra-logs-<suffix>`.
4. **`synqra-api` (`Microsoft.App/containerApps`):** External HTTPS ingress (`targetPort: 8000`, `allowInsecure: false`), explicit CORS allowlist, `SystemAssigned` Managed Identity, `minReplicas: 0`, `maxReplicas: 2`, HTTP concurrency scaling (`20` concurrent requests/replica), `/health` liveness & readiness probes, and `WORKER_DISPATCH_MODE=aca_job`.
5. **`synqra-worker-job` (`Microsoft.App/jobs`):** `Manual` trigger job executing `python -m app.research.worker --drain-and-exit` (`0.5` vCPU / `1.0Gi`, `replicaTimeout: 1800`, `replicaRetryLimit: 1`).
6. **`synqra-migration-job` (`Microsoft.App/jobs`):** `Manual` trigger job executing `alembic upgrade head` (`0.5` vCPU / `1.0Gi`, `replicaTimeout: 900`, `replicaRetryLimit: 0`).
7. **`apiStartWorkerJobAssignment` (`Microsoft.Authorization/roleAssignments`):** Grants `synqra-api`'s Managed Identity the built-in **Container Apps Jobs Operator** role (`b9a307c4-5aa3-4b52-ba60-2b17c136cd7b`) scoped **strictly** to `scope: workerJob`—so `synqra-api` can start `synqra-worker-job` and has zero permissions over `synqra-migration-job` or any other resource.
8. **`synqra-zero-spend-budget` (`Microsoft.Consumption/budgets`, conditional on `budgetAlertEmail`):** Configures a `$1.00` monthly cost budget firing actual-spend email alerts at **`1%` (`$0.01` zero-spend early warning)**, **`50%` (`$0.50`)**, and **`100%` (`$1.00`)**.

---

## 3. One-Command Idempotent Bootstrap (`./infra/setup.sh`)

### 3.1 Prerequisites

1. **Azure CLI (`az`)** logged into your Azure account (`az login`), **Node.js 22+ (`npx`)** authenticated with Cloudflare (`npx wrangler login` or `CLOUDFLARE_API_TOKEN`), and `psql` or `python3` (with `psycopg`).
2. **Neon Serverless PostgreSQL** project created in **AWS Asia Pacific (Singapore) — `ap-southeast-1`** (`postgresql+psycopg://...?sslmode=require`).
3. **Cloudflare R2** S3 API token (`R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`).
4. **Google AI Studio** free Gemini API key(s) (`GEMINI_API_KEYS`), plus optional free keys for Groq (`GROQ_API_KEYS`), Cerebras (`CEREBRAS_API_KEYS`), and OpenRouter (`OPENROUTER_API_KEYS`).

### 3.2 Configure `.env.deploy` (Gitignored)

Create `.env.deploy` in the repository root (never committed; `infra/setup.sh` loads it automatically without printing secret values):

```dotenv
AZURE_SUBSCRIPTION_ID=<your-azure-subscription-guid>
AZURE_RESOURCE_GROUP=rg-synqra-scholar
AZURE_LOCATION=southeastasia
ENVIRONMENT_NAME=synqra
CONTAINER_IMAGE=ghcr.io/nithishkumar2022020/rag_backend:latest

RESEARCH_DATABASE_URL=postgresql+psycopg://<user>:<pass>@<ep>.ap-southeast-1.aws.neon.tech/<db>?sslmode=require
GEMINI_API_KEYS=<gemini-key-1>,<gemini-key-2>
GROQ_API_KEYS=
CEREBRAS_API_KEYS=
OPENROUTER_API_KEYS=

R2_ACCOUNT_ID=<cloudflare-account-id>
R2_BUCKET=synqra-documents
R2_ACCESS_KEY_ID=<r2-access-key-id>
R2_SECRET_ACCESS_KEY=<r2-secret-access-key>
CF_PAGES_PROJECT=synqra-scholar

RESEARCH_CONTACT_EMAIL=you@example.com
BUDGET_ALERT_EMAIL=you@example.com
```

> `BYOK_MASTER_KEY` is generated automatically in memory via `openssl rand -base64 36` if omitted, or you can pre-supply a `>=32`-character random secret in `.env.deploy` to preserve vault keys across full re-provisionings.

### 3.3 Dry-Run Validation & Live Provisioning

Always preview the execution plan with `--dry-run` first:

```bash
./infra/setup.sh --dry-run
```

Then run the idempotent provisioning script:

```bash
./infra/setup.sh
```

`setup.sh` performs six idempotent steps without ever enabling `set -x` or passing secrets on process `argv`:

1. Selects `AZURE_SUBSCRIPTION_ID` and ensures `rg-synqra-scholar` exists in `southeastasia`.
2. Reconciles Microsoft Entra ID registrations (`synqra-scholar-api` with `api://<appId>` audience + secretless `synqra-scholar-spa` configured with PKCE redirect URIs for `https://synqra-scholar.pages.dev` and `http://localhost:5173`).
3. Connects to Neon PostgreSQL over TLS and executes `CREATE EXTENSION IF NOT EXISTS vector;`.
4. Ensures Cloudflare R2 bucket `synqra-documents` (`--location apac`) and Cloudflare Pages project `synqra-scholar` (`--production-branch main`) exist via Wrangler.
5. Writes a mode-`0600` temporary parameter file (cleaned up via `trap ... EXIT`), runs `az deployment group what-if`, and applies `infra/azure/main.bicep`.
6. Triggers `synqra-migration-job` (`alembic upgrade head`) and prints the non-secret `API Endpoint`, `Worker Job`, `Migration Job`, and `Entra` identifiers needed for GitHub Actions.

---

## 4. GitHub Actions CI & Secretless OIDC Release

### 4.1 Continuous Integration (`.github/workflows/ci.yml`)

On every pull request and push to `main` or `develop`, `ci.yml` executes:

- **`backend-checks`:** `ruff check app tests`, `alembic upgrade head && alembic check`, `pytest`, `python -m app.evaluation --mode offline --compare evaluation/baseline.json`, and `python -m app.evaluation.research_runner`.
- **`frontend-checks`:** `npm ci && npm run build` (`tsc --noEmit && vite build`) in `web/`.
- **`docs-build`:** `mkdocs build --strict` (plus Pages artifact upload on `main`/`develop`).
- **`publish-ghcr` (`main` pushes only):** Builds and pushes `ghcr.io/<owner>/<repo>:<sha>` and `:latest` using the built-in `GITHUB_TOKEN` (`packages: write`) at **$0 registry cost**.

### 4.2 Production Release Workflow (`.github/workflows/deploy-azure.yml`)

Configure a protected GitHub Environment named **`azure-production`** with an Entra ID Federated Identity Credential (`issuer: https://token.actions.githubusercontent.com`, `audience: api://AzureADTokenExchange`, `subject: repo:<owner>/<repo>:environment:azure-production`) granted Contributor/Container Apps operator access on `rg-synqra-scholar`—**no long-lived Azure client secret is stored in GitHub**.

Set these **Environment Variables** in `azure-production`:

| Variable | Example Value |
| :--- | :--- |
| `AZURE_CLIENT_ID` | `<federated-deployment-app-client-id>` |
| `AZURE_TENANT_ID` | `<entra-tenant-id>` |
| `AZURE_SUBSCRIPTION_ID` | `<azure-subscription-id>` |
| `AZURE_RESOURCE_GROUP` | `rg-synqra-scholar` |
| `AZURE_API_CONTAINER_APP` | `synqra-api` |
| `AZURE_WORKER_JOB` | `synqra-worker-job` |
| `AZURE_MIGRATION_JOB` | `synqra-migration-job` |
| `GHCR_IMAGE` | `ghcr.io/nithishkumar2022020/rag_backend` |
| `CLOUDFLARE_ACCOUNT_ID` | `<cloudflare-account-id>` |
| `CLOUDFLARE_PAGES_PROJECT` | `synqra-scholar` (optional; defaults to `synqra-scholar`) |

Set this **Environment Secret** in `azure-production`:

- `CLOUDFLARE_API_TOKEN`: Scoped Cloudflare API token with **Cloudflare Pages: Edit** permission.

When triggered via **Actions -> Deploy Forever-$0 Production (ACA + Cloudflare Pages) -> Run workflow** (optionally specifying an immutable `image_tag`, defaulting to `${{ github.sha }}`):

1. **`deploy-backend`** validates variables, compiles `infra/azure/main.bicep` with `az bicep build` as a safety gate, signs in via `azure/login@v2` OIDC, updates and executes `synqra-migration-job` polling until `Succeeded`, updates `synqra-worker-job` and `synqra-api` (`--min-replicas 0 --max-replicas 2`), verifies `https://<fqdn>/health` and `https://<fqdn>/api/v1/public/orchestrator-health`, and exports `api_url`.
2. **`deploy-website`** builds `web/` with `VITE_API_BASE_URL=${{ needs.deploy-backend.outputs.api_url }}` and deploys `web/dist` to Cloudflare Pages via `npx wrangler pages deploy`.

---

## 5. Safe Teardown & Cleanup (`./infra/teardown.sh`)

To remove all Azure compute and observability resources cleanly:

```bash
# Preview actions without deleting anything
./infra/teardown.sh --dry-run

# Delete Azure Resource Group rg-synqra-scholar asynchronously
./infra/teardown.sh --yes

# Also stop local Docker Compose containers and delete local volumes
./infra/teardown.sh --yes --local-docker
```

By design, `teardown.sh` **does not** automatically wipe persistent external data stores (Neon PostgreSQL databases, Cloudflare R2 PDF buckets, Cloudflare Pages projects, or Entra ID app registrations) so user research corpora cannot be destroyed by a single mistyped flag; instead, it prints the exact Wrangler, Azure CLI, and Neon console commands if full data decommissioning is desired.

---

## 6. Local Template & Script Verification

```bash
bash -n infra/setup.sh infra/teardown.sh
./infra/teardown.sh --dry-run
az bicep build --file infra/azure/main.bicep --outfile /tmp/main.json
```

# SYNQRA Scholar

**Forever-$0 Production Website & Agentic RAG Research Studio** — upload papers, search five open scholarly databases, converse over grounded page-level evidence with streaming citations, and run bounded multi-agent literature syntheses with review-gated **Markdown / DOCX / LaTeX / BibTeX** export at **$0.00/month** steady and idle cloud cost.

> **Architecture & FinOps Rationale:** Read [`DECISIONS.md`](DECISIONS.md) for the five Architecture Decision Records covering our Forever-$0 hybrid cloud topology, unified `pgvector` + `tsvector` Reciprocal Rank Fusion (RRF), multi-key/multi-provider LLM orchestration, dual-mode `AES-256-GCM` BYOK, permissive PDF stack (`pypdf` + `pypdfium2`), and hard cost caps.

---

## Architecture & Forever-$0 Stack

```text
Browser (Visitor / Authenticated Researcher)
  |-- "/"             Landing & live orchestrator telemetry
  |-- "/demo"         Zero-token interactive showcase + 4-format export
  |-- "/architecture" Interactive topology & security breakdown
  +-- "/app/*"        Authenticated Research Studio (Library, Chat, Runs, BYOK)
         |
         |  HTTPS + PKCE Bearer JWT (Microsoft Entra ID) + optional X-SYNQRA-BYOK
         v
Cloudflare Pages ("synqra-scholar" — Unlimited static requests & global CDN, $0/mo)
         |
         v
Azure Container Apps ("synqra-api" — southeastasia, Consumption, 0.5 vCPU / 1.0Gi, minReplicas: 0..2)
  |-- Hybrid Retrieval: Neon Serverless PostgreSQL 16 (ap-southeast-1 Singapore)
  |     +-- Dense HNSW vector(768) [pgvector] + Lexical GIN [tsvector] -> RRF (k = 60)
  |-- Object Storage: Cloudflare R2 ("synqra-documents" — 10 GB, $0 egress, presigned URLs)
  |-- Permissive PDF Engine: pypdf (BSD-3-Clause) + pypdfium2 (Apache-2.0 / BSD-3-Clause)
  |-- Dual-Mode BYOK: Ephemeral Browser Header (X-SYNQRA-BYOK) | HKDF + AES-256-GCM Vault
  |-- Multi-Key $0 LLM Orchestrator (85% headroom rotation + Retry-After cooldowns):
  |     +-- Google Gemini | Groq | Cerebras | OpenRouter (:free) | Custom OpenAI-compatible
  +-- Managed Identity Trigger (Container Apps Jobs Operator scoped strictly to workerJob)
         |
         v
On-Demand ACA Manual Jobs (0 idle replicas -> $0.00/mo idle burn)
  |-- "synqra-worker-job"    : python -m app.research.worker --drain-and-exit
  +-- "synqra-migration-job" : alembic upgrade head
```

| Layer | Production Service | Always-Free Tier | Monthly Cost | Paid Trap Eliminated |
| :--- | :--- | :--- | :--- | :--- |
| **Frontend SPA & CDN** | **Cloudflare Pages** (`synqra-scholar`) | Unlimited static bandwidth & builds | **$0.00** | Paid App Service / SWA Standard |
| **Authentication (OIDC)** | **Microsoft Entra ID** (Auth Code + PKCE) | 50,000 Monthly Active Users | **$0.00** | Paid Auth0 / Cognito tiers |
| **HTTP API Compute** | **Azure Container Apps** (`minReplicas: 0`, `maxReplicas: 2`) | 180k vCPU-s + 360k GiB-s + 2M reqs/mo | **$0.00** | Always-on VMs / `minReplicas >= 1` |
| **Async Research Worker** | **ACA Manual Job** (`--drain-and-exit`) | Shares ACA Consumption free grant | **$0.00** | 24/7 polling container (>2.5M vCPU-s/mo) |
| **Container Registry** | **GitHub Container Registry (`ghcr.io`)** | Free public image hosting & pulls | **$0.00** | Azure Container Registry (~$5+/mo) |
| **Relational + Vector + FTS** | **Neon Serverless PostgreSQL 16** (`ap-southeast-1`) | 0.5 GB storage + 100 CU-hrs/mo (scale-to-zero) | **$0.00** | Azure AI Search (~$73+/mo) + PG VM + Milvus |
| **Document Object Store** | **Cloudflare R2** (`synqra-documents`) | 10 GB storage + **$0 egress** | **$0.00** | Azure Blob + egress bandwidth charges |
| **Secrets & BYOK Encryption** | **Native ACA Encrypted Secrets** + `AES-256-GCM` | Included in ACA | **$0.00** | Azure Key Vault per-operation fees |
| **Observability & FinOps** | **Log Analytics (`PerGB2018`)** (`dailyQuotaGb: 0.15`) + **$1 Budget (`1%` = $0.01 alert)** | 5 GB/mo ingestion + 30-day retention | **$0.00** | Uncapped telemetry ingestion bills |

---

## Quick Start

### Option A: Local Python + Vite Dev Servers (Fastest Loop)

**Prerequisites:** Python `3.11+` (`3.12` recommended), Node.js `22+`, and at least one free Gemini API key from Google AI Studio (optional if exploring `/demo` or supplying BYOK in the UI).

```bash
# 1. Install backend & dev tools
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,docs]"

# 2. Configure local environment (defaults to local_dev auth + SQLite + local disk)
cp .env.example .env
# Edit .env and set GEMINI_API_KEYS=your-free-gemini-key (optional Groq/Cerebras/OpenRouter keys)

# 3. Apply database migrations & launch FastAPI on http://localhost:8000
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

In a second terminal, launch the React + Vite + Tailwind v4 Research Studio:

```bash
cd web
npm ci
npm run dev
```

Open **`http://localhost:5173`** (Swagger OpenAPI docs are available in development at `http://localhost:8000/docs`).

### Option B: Full Local Stack with Docker Compose (`pgvector:pg16` + Worker + Nginx)

```bash
cp .env.example .env
# Populate GEMINI_API_KEYS in .env

docker compose --profile research up --build -d
curl --fail http://localhost/health
```

Docker Compose starts `pgvector/pgvector:pg16`, runs `alembic upgrade head` via the one-shot `migration` container, starts `api` (`http://localhost:8000`) and `nginx` (`http://localhost`), and runs `research-worker` to process async synthesis jobs.

---

## Product & Demo Walkthrough

1. **Zero-Token Public Showcase (`/demo`)** — Explore a complete pre-indexed research synthesis on RAG faithfulness immediately in the browser with **zero sign-in and zero LLM token consumption**. Inspect exact source spans, run deterministic showcase Q&A (`POST /api/v1/public/showcase/ask`), inspect live multi-provider slot health (`GET /api/v1/public/orchestrator-health`), and download the showcase review in **Markdown, DOCX, LaTeX, or BibTeX**.
2. **Ephemeral Browser-Only BYOK (`X-SYNQRA-BYOK`)** — Visitors and researchers can attach personal **Gemini, Groq, Cerebras, or OpenRouter** keys directly in browser memory/`sessionStorage`. Keys are sent per-request over TLS via `X-SYNQRA-BYOK`, redacted from logs/traces, and **never written to disk or PostgreSQL**.
3. **Authenticated Research Studio (`/app`) & Server BYOK Vault** — Sign in with **Microsoft Entra ID** (Authorization Code + PKCE in production; instant `local_dev` principal locally) to manage isolated workspaces. Optionally save keys in the server vault (`POST /api/v1/research/byok/keys`), encrypted at rest with **HKDF-SHA256 + `AES-256-GCM`** bound to your verified owner `sub` as Additional Authenticated Data (AAD), and live-test keys via `POST /api/v1/research/byok/verify`.
4. **5-Provider Scholarly Discovery & Permissive PDF Ingestion** — Search **OpenAlex, Crossref, arXiv, Semantic Scholar, and PubMed** (plus optional self-hosted **SearXNG**) concurrently (`POST /api/v1/research/workspaces/{id}/discover`), or upload PDFs (`POST /api/v1/research/workspaces/{id}/sources/pdf`). `pypdf` extracts structure-aware headings/sections while `pypdfium2` + Gemini optionally describe charts, tables, and scanned pages (`analyze_visuals=true`) with zero AGPL dependencies.
5. **Streaming Multi-Turn Cited Chat** — Create workspace or source-scoped chat threads (`POST /api/v1/research/workspaces/{id}/threads`) and stream grounded answers over SSE (`POST /api/v1/research/threads/{id}/messages/stream`) powered by hybrid `pgvector` + `tsvector`/BM25 Reciprocal Rank Fusion ($k=60$).
6. **Bounded Multi-Agent Research Run** — Submit an idempotent async run (`POST /api/v1/research/workspaces/{id}/runs` with `Idempotency-Key`). The worker decomposes sub-questions, acquires permitted open-access texts through an SSRF- and `robots.txt`-enforcing fetcher, runs up to `RESEARCH_MAX_REFLECTION_ROUNDS` gap-reflection iterations, validates every claim's `evidence_ids` against retrieved context (`supported`, `partial`, `contradicted`, `unsupported`), and saves the draft as `needs_review`.
7. **In-Place Editor, Human Review Gate & 4-Format Export** — Refine the generated title and sections in place (`PATCH /api/v1/research/paper-drafts/{id}`), record explicit human approval (`POST /api/v1/research/paper-drafts/{id}/review`), and export publication-ready **Markdown (`.md`), Word (`.docx`), LaTeX (`.tex`), or BibTeX (`.bib`)** (`GET /api/v1/research/paper-drafts/{id}/export`).

---

## Testing, Linting & Offline Evaluation

All CI checks run deterministically offline without cloud credentials:

```bash
# Backend lint, migration drift check, unit/integration suite
.venv/bin/ruff check app tests
RESEARCH_DATABASE_URL="sqlite:////tmp/synqra_check.db" .venv/bin/alembic upgrade head
RESEARCH_DATABASE_URL="sqlite:////tmp/synqra_check.db" .venv/bin/alembic check
.venv/bin/pytest

# Offline RAG & research retrieval benchmarks
.venv/bin/python -m app.evaluation --mode offline --output eval-results/ci.json --compare evaluation/baseline.json
.venv/bin/python -m app.evaluation.research_runner --dataset evaluation/research_golden_dataset.json --output eval-results/research-ci.json

# Frontend TypeScript check & production bundle
cd web && npm ci && npm run build && cd ..

# Strict MkDocs documentation build (zero broken links or warnings)
.venv/bin/mkdocs build --strict
```

---

## Deployment & Operations

- **Idempotent Cloud Bootstrap (`infra/setup.sh`):** Validates inputs, reconciles Microsoft Entra ID API + SPA PKCE registrations, verifies Neon `pgvector`, ensures the Cloudflare R2 bucket and Pages project exist, previews `infra/azure/main.bicep` with `what-if`, deploys scale-to-zero Azure Container Apps + capped Log Analytics + optional $0.01 budget alert, and runs the Alembic migration job:
  ```bash
  ./infra/setup.sh --dry-run
  ./infra/setup.sh
  ```
- **GitHub Actions CI/CD:**
  - [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs Ruff, Alembic drift checks, Pytest, offline RAG + research evaluations, Vite production build, and `mkdocs build --strict`, then publishes multi-role container images to free **GHCR** (`ghcr.io/<owner>/<repo>`) on `main`.
  - [`.github/workflows/deploy-azure.yml`](.github/workflows/deploy-azure.yml) uses secretless **GitHub OIDC** (`azure/login@v2`) to compile `main.bicep`, run `synqra-migration-job` to completion, roll out `synqra-worker-job` and `synqra-api` (`--min-replicas 0 --max-replicas 2`), verify `/health` and `/api/v1/public/orchestrator-health`, and deploy `web/dist` to **Cloudflare Pages** via Wrangler.
- **Safe Teardown (`infra/teardown.sh`):** Deletes the Azure Resource Group asynchronously (`--dry-run` supported) while printing explicit, non-destructive commands for Cloudflare Pages/R2, Neon, and Entra ID so user corpora are never wiped accidentally:
  ```bash
  ./infra/teardown.sh --dry-run
  ./infra/teardown.sh --yes
  ```

---

## Documentation Map

- [`DECISIONS.md`](DECISIONS.md) — Architecture Decision Records (Forever-$0 cloud, `pgvector`+`tsvector` RRF, Multi-Key Orchestrator + BYOK, permissive PDF stack, FinOps caps)
- [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md) — Full backend/frontend architecture, configuration, security, and API contract reference
- [`docs/RESEARCH_AGENT.md`](docs/RESEARCH_AGENT.md) — Bounded multi-agent research workflow, 5-provider discovery, scale-to-zero worker leases, review gate, and 4-format export
- [`docs/EVALUATION.md`](docs/EVALUATION.md) — Offline & live RAG/research retrieval benchmarks, golden datasets, and baseline regression gates
- [`docs/AZURE_MIGRATION.md`](docs/AZURE_MIGRATION.md) — Forever-$0 cloud infrastructure (`main.bicep`), `setup.sh`/`teardown.sh` runbooks, and OIDC CI/CD operations
- [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) — End-to-end system walkthrough, engineering trade-offs, and technical interview Q&A
- [`docs/LEARNING_ROADMAP.md`](docs/LEARNING_ROADMAP.md) & [`docs/ISSUES_AND_SOLUTIONS.md`](docs/ISSUES_AND_SOLUTIONS.md) — Concept study guide and historical engineering log

## License & Dependency Hygiene

SYNQRA Scholar uses an exclusively permissive PDF & runtime dependency tree (**`pypdf` BSD-3-Clause** and **`pypdfium2` Apache-2.0 / BSD-3-Clause** bindings to BSD-licensed PDFium), eliminating AGPL-3.0 `PyMuPDF` network-copyleft obligations.

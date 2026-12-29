# SYNQRA Scholar Project Documentation

## 1. Overview

**SYNQRA Scholar** is a full-stack, Forever-$0 production website and agentic Retrieval-Augmented Generation (RAG) research studio. It combines a **React 18 + Vite + Tailwind v4** web application (`web/`) with a **FastAPI** backend (`app/`) that ingests PDFs, discovers literature across five open scholarly databases, indexes evidence in **PostgreSQL 16 (`pgvector` + `tsvector`)**, streams cited multi-turn answers, and executes bounded multi-agent research syntheses with human review gates and 4-format export.

Core architectural pillars (documented in root `DECISIONS.md`):

1. **Forever-$0 Hybrid Cloud Topology:** Cloudflare Pages (`synqra-scholar`) + Scale-to-Zero Azure Container Apps (`minReplicas: 0`, `maxReplicas: 2`) + On-Demand ACA Manual Jobs (`--drain-and-exit`) + Neon Serverless PostgreSQL (`ap-southeast-1`) + Cloudflare R2 (`10 GB`, `$0` egress) + Microsoft Entra ID (`50,000` MAUs free) + GitHub Container Registry (`ghcr.io`) + hard-capped `0.15 GB/day` Log Analytics and a `$0.01` budget alert.
2. **Unified Relational + Dense + Lexical Storage:** PostgreSQL 16 stores workspaces, sources, chat threads, runs, drafts, `pgvector` HNSW embeddings (`vector(768)` from `gemini-embedding-001`), and `tsvector` GIN lexical indexes in a single ACID boundary, fused with **Reciprocal Rank Fusion (RRF, `k = 60`)** (with SQLite + in-memory cosine/BM25 fallback for fast local dev and unit tests).
3. **Multi-Key / Multi-Provider $0 LLM Orchestrator:** Pools `1..N` keys across **Google Gemini**, **Groq**, **Cerebras**, **OpenRouter**, and custom OpenAI-compatible slots (`EXTRA_LLM_SLOTS_JSON`), rotating proactively at `85%` sliding-window RPM/TPM/RPD headroom and honoring `Retry-After` cooldowns.
4. **Dual-Mode User BYOK:** Supports ephemeral **Browser-Only** keys via the `X-SYNQRA-BYOK` header (never persisted server-side) alongside an authenticated **Server Vault** encrypted with **HKDF-SHA256 + `AES-256-GCM`** bound to the user's verified token `sub`.
5. **100% Permissive PDF Stack:** Uses **`pypdf` (BSD-3-Clause)** for page/heading extraction and **`pypdfium2` (Apache-2.0 / BSD-3-Clause)** for bounded page rasterization during opt-in Gemini multimodal figure/table analysis—completely replacing AGPL-3.0 `PyMuPDF`.

For deep-dive guides on specific subsystems, see:

- [Research Studio & Agent Guide](RESEARCH_AGENT.md) — 5-provider discovery, safe fetching, bounded reflection/synthesis runs, review gate, and exports
- [Evaluation Guide](EVALUATION.md) — deterministic offline RAG & research benchmarks and optional live evaluation
- [Forever-$0 Cloud & Operations Guide](AZURE_MIGRATION.md) — `infra/azure/main.bicep`, `infra/setup.sh`, `infra/teardown.sh`, and GitHub OIDC CI/CD
- [Interview Guide](INTERVIEW_GUIDE.md) — end-to-end code walkthrough, engineering trade-offs, and Q&A bank

---

## 2. Architecture at a Glance

```text
React + Vite SPA (Cloudflare Pages: /, /demo, /architecture, /app/*)
        |
        | HTTPS + Entra ID PKCE Access Token + optional X-SYNQRA-BYOK
        v
FastAPI Service (app/main.py + app/research/routes.py)
  |-- /api/v1/public/*   : Zero-token showcase, live orchestrator health, runtime config
  |-- /api/v1/research/* : Workspaces, 5-provider discovery, PDFs, SSE chat, runs, drafts, BYOK
  +-- /documents, /questions, /questions/stream : Direct PDF Q&A compatibility endpoints
        |
        +--> Permissive PDF Ingestion (app/services/pdf_ingestion.py)
        |      +-- pypdf text & section structure + optional pypdfium2 visual rasterization
        |
        +--> Unified Store & Hybrid Retrieval (app/research/store.py + app/services/retrieval.py)
        |      +-- Neon PostgreSQL 16 (pgvector HNSW + tsvector GIN) or local SQLite + BM25
        |
        +--> Document Object Store (app/stores/document_storage.py)
        |      +-- Cloudflare R2 (presigned downloads, $0 egress) or local data/documents
        |
        +--> Multi-Key LLM Orchestrator (app/services/llm_orchestrator.py)
        |      +-- Gemini + Groq + Cerebras + OpenRouter + EXTRA_LLM_SLOTS_JSON + BYOK
        |
        +--> Worker Job Dispatcher (app/services/job_trigger.py)
               +-- in_process (local thread) | aca_job (Managed Identity start on workerJob)
```

---

## 3. Repository Structure

```text
.
├── .github/workflows/
│   ├── ci.yml                       # Backend, frontend, strict MkDocs, and free GHCR publish
│   └── deploy-azure.yml             # OIDC deploy to scale-to-zero ACA + Cloudflare Pages
├── app/
│   ├── core/
│   │   ├── auth.py                  # Microsoft Entra ID JWKS/JWT & local_dev auth + X-SYNQRA-BYOK parser
│   │   ├── azure_monitor.py         # OpenTelemetry export to capped Log Analytics / App Insights
│   │   ├── config.py                # Validated Pydantic settings & production safety guards
│   │   ├── crypto.py                # HKDF-SHA256 + AES-256-GCM encryption with owner AAD
│   │   └── telemetry.py             # Stage-level research run metrics
│   ├── evaluation/
│   │   ├── metrics.py               # Hit Rate, Recall, MRR, nDCG, citation & token F1
│   │   ├── runner.py                # Offline & live RAG evaluation harness
│   │   └── research_runner.py       # Offline SQL lexical research retrieval benchmark
│   ├── operations/
│   │   └── bootstrap_postgres.py    # Idempotent PostgreSQL role/extension bootstrapper
│   ├── research/
│   │   ├── api_models.py            # Request/response schemas for studio, chat, runs, and BYOK
│   │   ├── connectors.py            # OpenAlex, Crossref, arXiv, Semantic Scholar, PubMed, SearXNG
│   │   ├── discovery.py             # Parallel multi-provider discovery & deduplication
│   │   ├── fetcher.py               # SSRF-pinned, robots-compliant HTTP/PDF acquisition
│   │   ├── ingestion.py             # Page/section evidence span builder
│   │   ├── migrations/              # Alembic schema versions (workspaces, pgvector, chat, BYOK)
│   │   ├── models.py                # Domain models for workspaces, sources, runs, claims, drafts
│   │   ├── normalization.py         # Bounded HTML & PDF evidence normalization
│   │   ├── rendering.py             # Markdown, DOCX, LaTeX, and BibTeX draft exporters
│   │   ├── routes.py                # /api/v1/public and /api/v1/research routers
│   │   ├── runner.py                # Query planner, gap reflection, and grounded synthesis executor
│   │   ├── showcase.py              # Deterministic zero-token /demo corpus & Q&A
│   │   ├── store.py                 # SQLAlchemy 2.0 repository (PostgreSQL pgvector/tsvector & SQLite)
│   │   ├── validation.py            # Strict claim-to-evidence ID & support-label validator
│   │   └── worker.py                # Leased job consumer (continuous or --drain-and-exit)
│   ├── services/
│   │   ├── job_trigger.py           # In-process thread & ACA Manual Job Managed Identity trigger
│   │   ├── llm_orchestrator.py      # Multi-key/multi-provider slot pool, headroom tracking, BYOK routing
│   │   ├── pdf_ingestion.py         # pypdf extraction, structure/semantic/fixed chunking, pypdfium2 render
│   │   ├── rag.py                   # Embeddings, hybrid search orchestration, cited Q&A & SSE streaming
│   │   └── retrieval.py             # Reciprocal Rank Fusion (RRF) & normalized BM25 tie-breaking
│   ├── stores/
│   │   └── document_storage.py      # Local filesystem & Cloudflare R2 (S3 API + presigned URLs)
│   └── main.py                      # FastAPI application entrypoint & /documents, /questions routes
├── docs/                            # MkDocs Material documentation source
├── evaluation/                      # Fictional golden datasets & offline baseline.json
├── infra/
│   ├── azure/main.bicep             # Forever-$0 ACA + Manual Jobs + 0.15 GB/d Log Analytics + $1 Budget
│   ├── setup.sh                     # Idempotent cloud provisioning script (--dry-run supported)
│   └── teardown.sh                  # Safe Azure RG & local Docker teardown script
├── nginx/                           # Local Docker Compose Nginx reverse-proxy configuration
├── tests/                           # Comprehensive pytest suite across API, auth, crypto, RAG, research
├── web/                             # React 18 + TypeScript + Vite 6 + Tailwind v4 SPA
├── .env.example                     # Annotated configuration template
├── DECISIONS.md                     # Architecture Decision Records (ADR-001 through ADR-005)
├── Dockerfile                       # Production Python 3.12 container image (API, worker, migration)
├── docker-compose.yml               # Local pgvector:pg16 + migration + api + research-worker + nginx
├── mkdocs.yml                       # Strict MkDocs configuration
└── pyproject.toml                   # Package metadata, permissive dependencies, pytest & ruff config
```

---

## 4. Configuration Reference

All backend settings live in `app/core/config.py` and load from environment variables and `.env` (copied from `.env.example`). When `APP_ENV=production`, startup validation fails closed unless Entra ID, Gemini keys, a strong `>=32`-character `BYOK_MASTER_KEY`, Cloudflare R2 credentials, and a remote PostgreSQL `RESEARCH_DATABASE_URL` are configured.

### 4.1 Environment, Identity & CORS

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | `development` (enables `/docs`, allows local defaults) or `production` (enforces cloud security invariants and hides `/docs`). |
| `IDENTITY_PROVIDER` | `local_dev` | `local_dev` for zero-setup local development; `entra_id` for Microsoft Entra ID JWT access-token verification in production. |
| `ENTRA_TENANT_ID` | `""` | Microsoft Entra ID directory/tenant GUID. |
| `ENTRA_API_AUDIENCE` | `""` | API Application ID URI (for example, `api://<api-app-id>`) validated on incoming access tokens. |
| `ENTRA_SPA_CLIENT_ID` | `""` | Public SPA client ID exposed via `/api/v1/public/config` for browser MSAL PKCE login. |
| `CORS_ALLOWED_ORIGINS` | `""` | Comma-separated list or JSON array of explicit frontend origins (e.g. `https://synqra-scholar.pages.dev`). Wildcard `*` is rejected. |

### 4.2 Scale-to-Zero Worker Dispatch & Telemetry

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WORKER_DISPATCH_MODE` | `in_process` | `in_process` (background daemon thread locally), `aca_job` (starts Azure Container Apps Manual Job via Managed Identity), or `manual_only` (unit tests / worker containers). |
| `AZURE_SUBSCRIPTION_ID` | `""` | Target Azure subscription ID when `WORKER_DISPATCH_MODE=aca_job`. |
| `AZURE_RESOURCE_GROUP` | `""` | Target Azure resource group (`rg-synqra-scholar`) for `aca_job` triggers. |
| `AZURE_WORKER_JOB_NAME` | `""` | ACA Manual Job resource name (`synqra-worker-job`) started by the API. |
| `AZURE_MONITOR_ENABLED` | `false` | Enables OpenTelemetry export to Application Insights / Log Analytics. |
| `AZURE_MONITOR_CONNECTION_STRING` | `""` | Application Insights connection string (injected via native ACA encrypted secrets). |

### 4.3 Multi-Key $0 LLM Orchestrator & Embeddings

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GEMINI_API_KEYS` / `GEMINI_API_KEY` | `""` | `1..N` comma-separated Google AI Studio keys for `gemini-embedding-001` (`768`-d) and primary generation. |
| `GEMINI_GENERATION_MODEL` | `gemini-2.5-flash` | Primary Gemini synthesis and multimodal visual-analysis model. |
| `GEMINI_FAST_MODEL` | `gemini-2.5-flash-lite` | Fast/lightweight Gemini model for planning and sub-tasks. |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model (`EMBEDDING_DIMENSION=768`). |
| `GEMINI_TIMEOUT_MS` | `120000` | Finite per-request timeout in milliseconds. |
| `GROQ_API_KEYS` | `""` | Optional comma-separated Groq keys (`GROQ_GENERATION_MODEL=llama-3.3-70b-versatile`, `GROQ_FAST_MODEL=llama-3.1-8b-instant`). |
| `CEREBRAS_API_KEYS` | `""` | Optional comma-separated Cerebras keys (`CEREBRAS_GENERATION_MODEL=llama-3.3-70b`). |
| `OPENROUTER_API_KEYS` | `""` | Optional comma-separated OpenRouter keys (`OPENROUTER_GENERATION_MODEL=meta-llama/llama-3.3-70b-instruct:free`). |
| `EXTRA_LLM_SLOTS_JSON` | `""` | Optional JSON array of additional OpenAI-compatible provider slots. |
| `LLM_SLOT_HEADROOM_THRESHOLD` | `0.85` | Sliding-window RPM/TPM/RPD utilization ratio (`85%`) at which the orchestrator proactively shifts traffic to the next healthy slot. |
| `LLM_DEFAULT_RPM_LIMIT` / `TPM` / `RPD` | `12` / `200000` / `1000` | Default per-slot rate limits used for proactive headroom tracking. |
| `EMBEDDING_BATCH_SIZE` | `100` | Texts per embedding call (`1..100`), paced at `EMBEDDING_REQUESTS_PER_MINUTE=30` with `EMBEDDING_RETRY_ATTEMPTS=3`. |

### 4.4 Dual-Mode BYOK, Unified Database & Object Storage

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `BYOK_MASTER_KEY` | dev placeholder | Secret (`>=32` random chars in prod) used with HKDF-SHA256 + `AES-256-GCM` to encrypt server-vault and transient run BYOK keys. |
| `ALLOW_VISITOR_BYOK` | `true` | Permits browser-only `X-SYNQRA-BYOK` headers for unauthenticated local/visitor flows when enabled. |
| `RESEARCH_DATABASE_URL` | `sqlite:///./data/research.db` | SQLite locally; `postgresql+psycopg://...` (`pgvector:pg16` in Compose; Neon `ap-southeast-1` with `sslmode=require` in prod). |
| `DOCUMENT_STORAGE_BACKEND` | `local` | `local` (`DATA_DIR=data`) in development; `r2` (Cloudflare R2) in production. |
| `R2_ACCOUNT_ID`, `R2_BUCKET`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | `""` | Cloudflare R2 S3-compatible credentials (`R2_PREFIX=documents`, `R2_PRESIGN_TTL_SECONDS=900`). |

### 4.5 Scholarly Discovery, Chunking, Retrieval & Safety Ceilings

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `RESEARCH_CONTACT_EMAIL` | `""` | Polite-pool `User-Agent` contact email for OpenAlex, Crossref, Semantic Scholar, and PubMed. |
| `RESEARCH_WEB_SEARCH_URL` | `""` | Optional operator-hosted SearXNG base URL; omitted by default. |
| `RESEARCH_MAX_REFLECTION_ROUNDS` | `2` | Maximum iterative evidence-gap reflection rounds (`0..4`) per research run. |
| `RESEARCH_FETCH_*` | bounded | `TIMEOUT_SECONDS=10`, `MAX_DURATION_SECONDS=45`, `MAX_BYTES=2000000`, `MAX_REDIRECTS=3`, `CONCURRENCY=4`, `HOST_DELAY_SECONDS=1.0`, `MAX_FETCHED_BYTES_PER_RUN=10000000`. |
| `CHUNKING_STRATEGY` | `structure` | `structure` (academic section/heading aware), `semantic` (sentence-embedding breakpoint), or `fixed` (`CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`). |
| `RETRIEVAL_CANDIDATES` / `TOP_K` / `RRF_K` | `20` / `6` / `60` | Candidate pool size, final context count, and Reciprocal Rank Fusion constant. |
| `MAX_UPLOAD_BYTES` / `MAX_PDF_PAGES` | `20971520` / `1000` | 20 MiB upload ceiling and 1,000-page cap (`MAX_EXTRACTED_CHARACTERS=500000`, `MAX_DOCUMENT_CHUNKS=10000`). |
| `MAX_VISUAL_ANALYSIS_PAGES` | `30` | Maximum `pypdfium2`-rendered pages (`VISUAL_ANALYSIS_MAX_IMAGE_DIMENSION=1600`) for opt-in Gemini visual analysis. |

---

## 5. Authentication, Tenant Isolation & Dual-Mode BYOK

### 5.1 Identity & Tenant Isolation

- **Production (`IDENTITY_PROVIDER=entra_id`):** The React SPA signs users in with `@azure/msal-browser` using **Authorization Code + PKCE** (zero client secrets) and sends `Authorization: Bearer <access_token>`. `app/core/auth.py` validates the Microsoft Entra v2.0 JWKS signature, issuer, `tid` (`ENTRA_TENANT_ID`), `aud` (`ENTRA_API_AUDIENCE`), and expiration, extracting the verified `sub` claim as the immutable owner identity.
- **Local Development (`IDENTITY_PROVIDER=local_dev`):** Uses a deterministic `local-development` owner principal so contributors can run the full Studio locally without cloud setup.
- **Strict Owner Scoping:** Every SQL query over workspaces, sources, evidence spans, chat threads, research runs, paper drafts, and stored BYOK keys filters by `owner_sub` inside the transaction boundary (`ON DELETE CASCADE`). Passing another user's workspace, source, thread, or draft UUID returns `404 Not Found`.

### 5.2 Dual-Mode User BYOK

1. **Mode A — Ephemeral Browser-Only (`X-SYNQRA-BYOK`):** The browser sends a JSON-encoded per-request header over TLS containing provider keys (`gemini`, `groq`, `cerebras`, `openrouter`) and an optional `strict_byok` flag. Request middleware and logging scrub this header; it is never persisted to disk or long-term tables. When an async research run is submitted with `X-SYNQRA-BYOK`, the payload is transiently encrypted with `AES-256-GCM` (bound to `owner_sub` as AAD) strictly for the worker execution and cleared once the run finishes.
2. **Mode B — Authenticated Server Vault (`/api/v1/research/byok/keys`):** Authenticated users can save personal provider keys in PostgreSQL. `app/core/crypto.py` derives a dedicated key via **HKDF-SHA256** from `BYOK_MASTER_KEY` and encrypts each secret with **`AES-256-GCM`** using a fresh 96-bit random nonce and `owner_sub` as Additional Authenticated Data (AAD), preventing cross-tenant ciphertext transplant attacks. API responses return masked key metadata only—never plaintext keys.

---

## 6. Ingestion, Unified Hybrid Retrieval & LLM Orchestration

### 6.1 Permissive PDF Ingestion (`app/services/pdf_ingestion.py`)

1. Validates `%PDF-` magic header, file extension, `MAX_UPLOAD_BYTES` (20 MiB), encryption state, and `MAX_PDF_PAGES` (1,000).
2. Extracts text page-by-page via **`pypdf`** while detecting academic section headings (Abstract, Introduction, Methods, Results, Limitations, Appendix, Roman/decimal numbered headings).
3. When `analyze_visuals=true` is requested, **`pypdfium2`** rasterizes up to `MAX_VISUAL_ANALYSIS_PAGES` (30) pages capped at `1600px` max dimension, and Gemini generates structured visual notes for figures, tables, equations, and scanned text, tagged with `extraction_method="gemini_visual_analysis"`.
4. Splits pages into chunks using **`structure`** (default, preserving heading hierarchy and paragraph boundaries), **`semantic`** (percentile-based cosine distance breakpoints across sentence embeddings), or **`fixed`** overlapping windows.

### 6.2 Hybrid Retrieval (`pgvector` + `tsvector` + RRF)

In production on Neon PostgreSQL 16:

- **Dense Retrieval:** `pgvector` cosine distance (`<=>`) accelerated by an **HNSW** index (`ix_research_evidence_embedding_hnsw`) over `768`-dimensional `gemini-embedding-001` vectors.
- **Lexical Retrieval:** PostgreSQL full-text search (`tsvector` + GIN index `ix_research_evidence_fts_gin` in Postgres; `BM25Okapi` over tokenized chunks in local SQLite/offline mode) to capture exact DOIs, acronyms, author surnames, and chemical/mathematical identifiers.
- **Reciprocal Rank Fusion (`app/services/retrieval.py`):** Candidate lists from dense and lexical retrievers are combined via RRF:
  $$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{lexical}\}} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$
  `hybrid_search()` sorts fused candidates by **RRF score first**, then **normalized BM25 score** as a secondary tie-breaker, **dense rank** third, and deterministic first-seen order fourth, returning the top `TOP_K` excerpts with page and section locators.

---

## 7. API Surface Summary

### 7.1 Health & Public Zero-Token Endpoints (`/api/v1/public`)

| Method & Path | Auth | Description |
| :--- | :--- | :--- |
| `GET /health` | Public | Container liveness/readiness probe (`200 {"status": "ok"}`). |
| `GET /api/v1/public/config` | Public | Frontend bootstrap config (Entra tenant/client IDs, discovery providers, export formats). |
| `GET /api/v1/public/orchestrator-health` | Public | Sanitized multi-provider slot health, active models, and headroom telemetry (zero key material exposed). |
| `GET /api/v1/public/showcase` | Public | Pre-computed `/demo` synthesis, claims, sources, and located evidence spans (zero LLM tokens). |
| `POST /api/v1/public/showcase/ask` | Public | Deterministic cited Q&A over the showcase corpus (`{"question": "..."}`). |
| `GET /api/v1/public/showcase/export` | Public | Download the showcase paper in `markdown`, `docx`, `latex`, or `bibtex`. |

### 7.2 Authenticated Research Studio Endpoints (`/api/v1/research`)

| Category | Endpoints | Highlights |
| :--- | :--- | :--- |
| **Workspaces** | `POST /workspaces`, `GET /workspaces`, `GET /workspaces/{id}`, `DELETE /workspaces/{id}` | Owner-isolated workspaces; deletion cascades SQL rows and cleans up stored PDF objects in R2/local disk. |
| **Discovery & Sources** | `POST /workspaces/{id}/discover`, `POST /workspaces/{id}/sources/pdf`, `GET /workspaces/{id}/sources`, `GET /sources/{id}`, `DELETE /sources/{id}`, `GET /sources/{id}/download`, `GET /sources/{id}/evidence` | Searches `openalex`, `crossref`, `arxiv`, `semantic_scholar`, `pubmed` (+ optional `searxng`); supports PDF upload (`analyze_visuals`), presigned R2 downloads, and source deletion. |
| **Multi-Turn Chat** | `POST /workspaces/{id}/threads`, `GET /workspaces/{id}/threads`, `DELETE /threads/{id}`, `GET /threads/{id}/messages`, `POST /threads/{id}/messages`, `POST /threads/{id}/messages/stream` | Persistent multi-turn cited Q&A over all or selected workspace sources via JSON or SSE (`meta`, `answer_chunk`, `citations`, `message_saved`). |
| **Agentic Runs** | `POST /workspaces/{id}/runs`, `GET /workspaces/{id}/runs`, `GET /runs/{id}`, `GET /runs/{id}/events`, `POST /runs/{id}/cancel`, `GET /runs/{id}/draft` | Idempotent (`Idempotency-Key`) bounded multi-agent synthesis dispatched to `synqra-worker-job` (`aca_job`) or local worker thread. |
| **Drafts, Review & Export** | `GET /workspaces/{id}/paper-drafts`, `GET /paper-drafts/{id}`, `PATCH /paper-drafts/{id}`, `POST /paper-drafts/{id}/review`, `GET /paper-drafts/{id}/export` | In-place title/section editing (`PATCH`), explicit `approved`/`rejected` gate, and `markdown` / `docx` / `latex` / `bibtex` export. |
| **BYOK & Telemetry** | `GET /byok/keys`, `POST /byok/keys`, `DELETE /byok/keys/{id}`, `GET /byok/settings`, `PUT /byok/settings`, `POST /byok/verify`, `GET /orchestrator/health` | Manage `AES-256-GCM` server-vault keys, `strict_byok` mode, preferred provider, and live key verification. |

### 7.3 Direct PDF Q&A Compatibility Endpoints

`POST /documents`, `GET /documents/{job_id}`, `POST /questions`, and `POST /questions/stream` remain fully supported at the root path and store ingested PDFs in the caller's default workspace backed by the same unified repository and storage layer.

---

## 8. Local Development, Testing & CI/CD

### 8.1 Running Locally

- **Native Dev Servers:** Run `alembic upgrade head && uvicorn app.main:app --reload --port 8000` in `.venv` and `npm run dev` inside `web/` (`http://localhost:5173`).
- **Docker Compose:** Run `docker compose --profile research up --build -d` to launch PostgreSQL 16 (`pgvector/pgvector:pg16`), automatic `migration` (`alembic upgrade head`), `api`, `research-worker`, and `nginx` (`http://localhost`).

### 8.2 Verification Suite

```bash
.venv/bin/ruff check app tests
RESEARCH_DATABASE_URL="sqlite:////tmp/synqra_ci.db" .venv/bin/alembic upgrade head
RESEARCH_DATABASE_URL="sqlite:////tmp/synqra_ci.db" .venv/bin/alembic check
.venv/bin/pytest
.venv/bin/python -m app.evaluation --mode offline --output eval-results/ci.json --compare evaluation/baseline.json
.venv/bin/python -m app.evaluation.research_runner --dataset evaluation/research_golden_dataset.json --output eval-results/research-ci.json
(cd web && npm ci && npm run build)
.venv/bin/mkdocs build --strict
```

### 8.3 GitHub Actions Pipelines

- **Continuous Integration (`.github/workflows/ci.yml`):** Runs `backend-checks`, `frontend-checks` (Node 22 Vite build), and `docs-build` (`mkdocs build --strict`) on pull requests and pushes to `main`/`develop`. On pushes to `main`, `publish-ghcr` builds and pushes `:latest` and `:<sha>` images to free **GitHub Container Registry (`ghcr.io`)**.
- **Production Release (`.github/workflows/deploy-azure.yml`):** Manually triggered (`workflow_dispatch`, optional `image_tag`). Authenticates to Azure via **GitHub OIDC** (zero client secrets, zero ACR), compiles `infra/azure/main.bicep`, updates and runs `synqra-migration-job` to completion, rolls out `synqra-worker-job` and `synqra-api` (`--min-replicas 0 --max-replicas 2`), verifies `/health` and `/api/v1/public/orchestrator-health`, and builds + deploys `web/dist` to **Cloudflare Pages** (`synqra-scholar`). See the [Forever-$0 Cloud & Operations Guide](AZURE_MIGRATION.md) for complete setup details.

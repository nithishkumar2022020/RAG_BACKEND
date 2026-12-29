# Architecture Decision Records (`DECISIONS.md`) — SYNQRA Scholar

This document records the core architectural, security, licensing, and FinOps decisions behind **SYNQRA Scholar**'s production **Forever-\$0** architecture.

---

## ADR-001: Forever-\$0 Hybrid Cloud Topology

- **Status:** Accepted
- **Date:** 2026-12-29

### Context
Traditional cloud reference templates for RAG systems provision dedicated vector databases (Azure AI Search), managed PostgreSQL VMs (`Standard_B1ms`), private VNets with Private DNS Zones, Azure Container Registry (ACR), Azure Key Vault, Azure Blob Storage (`Standard_GRS`), and `minReplicas >= 1` containers. Even at zero user traffic, those services bill \$120–\$350+/month once 30-day credits or 12-month introductory free tiers expire.

SYNQRA Scholar requires a **genuinely permanent \$0.00/month** production footprint (**Always-Free**, not 30-day or 12-month trial tiers) without compromising TLS, OAuth2/OIDC authentication, tenant isolation, async research execution, or observability.

### Decision
Adopt a region-aligned (`southeastasia` / Singapore `ap-southeast-1`) Forever-\$0 hybrid topology:

| Layer | Production Service | Always-Free Grant | Idle / Steady Cost | Replaced Paid Trap |
| :--- | :--- | :--- | :--- | :--- |
| **Web SPA & Global CDN** | **Cloudflare Pages** (`synqra-scholar`) | Unlimited static requests & bandwidth | **\$0.00/mo** | Paid App Service / Static Web Apps Standard |
| **Authentication (OIDC)** | **Microsoft Entra ID** (Auth Code + PKCE) | 50,000 Monthly Active Users (MAUs) | **\$0.00/mo** | Paid Auth0 / Cognito tiers |
| **HTTP API Compute** | **Azure Container Apps** (`Consumption`, `0.5` vCPU / `1.0Gi`, `minReplicas: 0`, `maxReplicas: 2`) | 180,000 vCPU-s + 360,000 GiB-s + 2M reqs/mo | **\$0.00/mo** | Always-on `minReplicas: 1` App/VM compute |
| **Async Research Worker** | **Azure Container Apps Manual Job** (`--drain-and-exit`, `0.5` vCPU / `1.0Gi`) | Shares ACA Consumption Always-Free grant | **\$0.00/mo** | 24/7 polling worker burning >2.5M vCPU-s/mo |
| **Container Registry** | **GitHub Container Registry (GHCR)** | Free public container hosting & pulls | **\$0.00/mo** | Azure Container Registry Basic (\~\$5/mo) |
| **Relational + Vector + FTS** | **Neon Serverless PostgreSQL** (`ap-southeast-1` Singapore, scale-to-zero) | 0.5 GB storage + 100 CU-hours/mo Always-Free | **\$0.00/mo** | Azure Flexible PostgreSQL + Azure AI Search |
| **Document Object Store** | **Cloudflare R2** (`synqra-documents`) | 10 GB storage + **\$0 egress** + 1M Class A / 10M Class B ops/mo | **\$0.00/mo** | Azure Blob Storage + egress bandwidth fees |
| **Secrets Storage** | **Native ACA Encrypted Secrets** (`@secure()` Bicep params) | Included in ACA at \$0 | **\$0.00/mo** | Azure Key Vault per-operation & HSM fees |
| **Telemetry & Logs** | **Log Analytics (`PerGB2018`) + App Insights** (`dailyQuotaGb: 0.15`) | 5 GB/mo ingestion + 30-day retention | **\$0.00/mo** | Uncapped Log Analytics ingestion |

### Consequences
- **Zero idle burn:** When no HTTP request or research job is active, ACA scales `api` to `0` replicas, `workerJob` has `0` running executions, and Neon suspends compute after inactivity.
- **Low regional latency:** Deploying ACA in Azure `southeastasia` (Singapore) co-locates the API and worker with Neon `ap-southeast-1` (Singapore), keeping SQL + `pgvector` round-trips single-digit milliseconds over TLS (`sslmode=require`).
- **Least-privilege job dispatch:** `api`'s `SystemAssigned` managed identity is granted Azure built-in `Container Apps Jobs Operator` (`b9a307c4-5aa3-4b52-ba60-2b17c136cd7b`) scoped **strictly** to the `workerJob` resource (`scope: workerJob`), allowing `Microsoft.App/jobs/start/action` on `workerJob` and zero permissions on `migrationJob` or any other resource.

---

## ADR-002: Unifying Relational State, Vector Search (`pgvector`), and Lexical Search (`tsvector`) in PostgreSQL

- **Status:** Accepted
- **Date:** 2026-12-29

### Context
Earlier iterations ran a 3-container Milvus standalone stack (`etcd` + `minio` + `milvus`) locally (~4+ GiB RAM) and provisioned Azure AI Search (`basic`/`standard`, ~\$73–\$250/mo) alongside PostgreSQL in the cloud. Maintaining separate relational and vector stores introduced dual-write consistency hazards (orphaned chunks on failed deletes/migrations), extra network hops, and heavy local developer memory overhead.

### Decision
Consolidate relational metadata, dense semantic vectors, and lexical full-text search into **PostgreSQL 16** (Neon Serverless in production; `pgvector/pgvector:pg16` in Docker Compose; SQLite + in-memory cosine/BM25 fallback for fast unit tests):

1. **Dense Vector Search:** `pgvector` `vector(768)` column indexed with **HNSW** (`vector_cosine_ops`) matching `gemini-embedding-001` (`768` dimensions).
2. **Lexical Search:** PostgreSQL `tsvector` generated/maintained column indexed with **GIN** (`websearch_to_tsquery('english', ...)` + `ts_rank_cd`), capturing exact scholarly identifiers, DOIs, acronyms, equation symbols, and author names that dense embeddings can smooth over.
3. **Hybrid Reciprocal Rank Fusion (RRF):** Candidate lists from `pgvector` cosine similarity and `tsvector` lexical rank are fused using RRF ($k = 60$):
   $$\text{score}(d) = \sum_{r \in \{\text{vector}, \text{lexical}\}} \frac{1}{k + \text{rank}_r(d)}$$
4. **Tenant Isolation & Atomic Lifecycle:** Every document, chunk, research run, and citation is scoped by `owner_id` inside a single ACID transaction boundary with `ON DELETE CASCADE`.

### Consequences
- Eliminates Azure AI Search (\~\$73+/mo) and removes `etcd`, `minio`, and `milvus` from `docker-compose.yml`, cutting local container RAM footprint by >75%.
- Guarantees transactional consistency between uploaded document metadata, chunk embeddings, and research citations.

---

## ADR-003: Zero-Downtime Multi-Key / Multi-Provider \$0 LLM Orchestrator & Dual-Mode AES-256-GCM BYOK

- **Status:** Accepted
- **Date:** 2026-12-29

### Context
Free-tier LLM APIs enforce per-key Requests-Per-Minute (RPM), Tokens-Per-Minute (TPM), and Requests-Per-Day (RPD) ceilings. Binding a multi-step agentic research workflow (query planning, paper screening, reflection, grounded synthesis, visual chart analysis) to a single API key causes `429 Too Many Requests` failures under concurrent load. Simultaneously, privacy-conscious researchers want to bring their own API keys (BYOK) either transiently from the browser or saved across devices.

### Decision
1. **Multi-Key, Multi-Provider \$0 Slot Pool:**
   - The orchestrator pools `1..N` keys across **Google Gemini** (`gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-embedding-001`), **Groq** (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`), **Cerebras** (`llama-3.3-70b`), **OpenRouter** (`:free` models), plus arbitrary OpenAI-compatible endpoints via `EXTRA_LLM_SLOTS_JSON`.
   - Sliding-window per-slot telemetry tracks RPM/TPM/RPD usage and proactively shifts sub-agents to the next healthy key/provider at `85%` (`LLM_SLOT_HEADROOM_THRESHOLD=0.85`) **before** hitting `429` errors, while honoring `Retry-After` cooldowns on transient faults.
   - Sub-agents in a single research run fan out across distinct healthy slots in parallel.
2. **Dual-Mode User BYOK:**
   - **Mode A — Ephemeral Browser-Only Header (`X-SYNQRA-BYOK`):** Key stays in browser `sessionStorage`/`memory`, travels over TLS per request, is scrubbed from logs/traces, and is **never** written to disk or PostgreSQL.
   - **Mode B — Server Vault (`AES-256-GCM`):** Authenticated users may store personal provider keys in PostgreSQL encrypted with `AES-256-GCM` using a unique 96-bit random nonce per encryption and a per-tenant key derived via HKDF-SHA256 from `BYOK_MASTER_KEY` ($\ge 32$ random bytes stored in native ACA secrets).

### Consequences
- Platform visitors get resilient \$0 multi-provider inference out of the box, while heavy users can attach personal keys with cryptographic isolation and zero plaintext exposure.

---

## ADR-004: Permissive PDF Extraction & Rendering (`pypdf` + `pypdfium2`) over AGPL-3.0 `PyMuPDF`

- **Status:** Accepted
- **Date:** 2026-12-29

### Context
`PyMuPDF` (`fitz` / MuPDF) is licensed under **GNU AGPL-3.0** unless a commercial license is purchased. Linking AGPL-3.0 libraries into a network-accessible SaaS/web service (`synqra-scholar`) triggers network copyleft obligations across the entire application source and complicates permissive open-source or enterprise redistribution.

### Decision
Standardize exclusively on permissively licensed PDF libraries:
- **`pypdf` (BSD-3-Clause):** Pure-Python page-by-page text, outline/heading structure, and metadata extraction.
- **`pypdfium2` (Apache-2.0 / BSD-3-Clause bindings to Google's BSD-licensed PDFium):** Fast, bounded-DPI page rasterization (`Pillow` RGB images capped by `MAX_VISUAL_ANALYSIS_PAGES=30` and `VISUAL_ANALYSIS_MAX_IMAGE_DIMENSION=1600`) for multimodal Gemini figure/table/equation analysis.

### Consequences
- 100% permissive dependency tree (`MIT` / `BSD` / `Apache-2.0`) with zero AGPL-3.0 copyleft taint.
- Bounded memory footprint inside `0.5` vCPU / `1.0Gi` ACA containers via strict per-page streaming and safety ceilings (`MAX_UPLOAD_BYTES=20MB`, `MAX_PDF_PAGES=1000`).

---

## ADR-005: Hard FinOps Cost Guardrails (`0.15 GB/day` Log Cap + \$0.01 Early-Warning Budget)

- **Status:** Accepted
- **Date:** 2026-12-29

### Context
Even when compute and external databases are free, cloud accounts frequently suffer surprise bills from two vectors:
1. Unbounded observability log ingestion exceeding Azure Monitor's 5 GB/month `PerGB2018` Always-Free allowance.
2. Accidental configuration drift (for example, scaling `minReplicas` above `0` or exceeding free vCPU-seconds during runaway loops).

### Decision
Enforce two infrastructure-level guardrails directly in `infra/azure/main.bicep`:
1. **Hard Daily Ingestion Cap on Log Analytics:** Configure `workspaceCapping: { dailyQuotaGb: json('0.15') }` and `retentionInDays: 30` (the free retention tier). At most $0.15 \text{ GB/day} \times 31 \text{ days} = 4.65 \text{ GB/month}$ can ever be ingested—mathematically incapable of crossing the **5.0 GB/month** Always-Free threshold.
2. **\$1.00 Monthly Azure Consumption Budget with \$0.01 (`1%`) Alert:** When `budgetAlertEmail` is supplied, `Microsoft.Consumption/budgets@2023-11-01` sets a `\$1.00` monthly budget with actual-spend alerts at **`1%` (\$0.01 zero-spend breach early warning)**, **`50%` (\$0.50)**, and **`100%` (\$1.00)**, alongside strict `replicaTimeout` (`1800s` worker, `900s` migration) and `maxReplicas: 2` caps on ACA.

### Consequences
- If log volume spikes during a traffic burst, Log Analytics drops non-essential telemetry past `0.15 GB` for the remainder of that UTC day rather than billing overage fees, and any \$0.01 billing anomaly triggers an immediate email alert.

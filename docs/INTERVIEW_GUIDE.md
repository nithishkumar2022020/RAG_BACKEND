# SYNQRA Scholar: Architecture & Systems Engineering Interview Guide

This guide walks through **SYNQRA Scholar** as implemented in this repository so you can explain every design choice, code path, security invariant, and engineering trade-off clearly and honestly. Pair it with the [Project Guide](PROJECT_DOCUMENTATION.md), [Research Studio & Agent Guide](RESEARCH_AGENT.md), [Evaluation Guide](EVALUATION.md), and [Forever-$0 Cloud & Operations Guide](AZURE_MIGRATION.md).

---

## 1. Crisp Project Introductions

### 30-Second Pitch

> **SYNQRA Scholar** is a Forever-$0 production website and agentic RAG research studio built with React/Vite on Cloudflare Pages and FastAPI on scale-to-zero Azure Container Apps. Researchers upload PDFs or search five open scholarly databases—OpenAlex, Crossref, arXiv, Semantic Scholar, and PubMed—index structure-aware chunks in Neon Serverless PostgreSQL using `pgvector` HNSW plus `tsvector` Reciprocal Rank Fusion, chat with streaming page citations, and dispatch on-demand multi-agent research runs that validate every claim against retrieved evidence before human-approved Markdown, DOCX, LaTeX, or BibTeX export.

### 2-Minute End-to-End Walkthrough

1. **Zero-Friction Entry & Dual-Mode BYOK:** Visitors can explore a pre-indexed synthesis at `/demo` using zero LLM tokens, supply ephemeral browser-only API keys (`X-SYNQRA-BYOK`, never persisted), or sign into `/app` via **Microsoft Entra ID (Auth Code + PKCE)** and optionally store personal keys in an **HKDF-SHA256 + `AES-256-GCM`** vault bound to their token `sub`.
2. **Permissive Multimodal Ingestion:** Uploaded PDFs are validated and parsed with **`pypdf` (BSD-3-Clause)** using academic heading/section detection (`structure` chunking by default), while opt-in visual analysis renders bounded page images via **`pypdfium2` (Apache-2.0 / BSD-3-Clause)** for Gemini chart/table descriptions—avoiding AGPL-3.0 `PyMuPDF` copyleft taint. Raw PDFs live in **Cloudflare R2** (`$0` egress).
3. **Unified Hybrid Retrieval:** Relational workspaces, runs, chat history, `768`-d `pgvector` HNSW embeddings (`gemini-embedding-001`), and `tsvector` GIN full-text indexes live together in **Neon PostgreSQL 16** (`ap-southeast-1`, co-located with ACA `southeastasia`), eliminating Milvus/AI Search dual-write drift and `$73+/mo` vector cluster bills.
4. **Multi-Key $0 LLM Orchestrator:** Requests route across `1..N` pooled keys spanning **Gemini, Groq, Cerebras, OpenRouter**, and custom OpenAI-compatible slots, proactively shifting slots at `85%` sliding-window RPM/TPM/RPD utilization before hitting `429` errors.
5. **Scale-to-Zero Async Research Worker:** Submitting a research run writes a transactional job row and triggers an on-demand **ACA Manual Job** (`python -m app.research.worker --drain-and-exit`) via least-privilege Managed Identity RBAC. The worker plans sub-questions, fetches permitted open-access sources with SSRF + `robots.txt` enforcement, performs up to 2 gap-reflection rounds, validates every claim's `evidence_ids`, and saves the draft as `needs_review` for in-place editing (`PATCH`) and explicit researcher approval prior to export.

### One-Sentence Summary

> SYNQRA Scholar turns scholarly literature and uploaded PDFs into tenant-isolated, hybrid-indexed evidence in PostgreSQL and orchestrates multi-provider LLMs to deliver streaming cited answers and human-reviewed literature syntheses at **$0.00/month** cloud cost.

---

## 2. Core Concepts in Plain Language

| Concept | How SYNQRA Scholar Uses It |
| :--- | :--- |
| **Structure-Aware Chunking** | Splits academic PDFs along detected headings (`Abstract`, `Methods`, `Results`, numbered sections) before applying character/overlap caps so citations preserve section provenance. |
| **Hybrid Retrieval (`pgvector` + `tsvector`)** | Combines `768`-d cosine similarity (paraphrases & concepts) with lexical full-text / BM25 scoring (exact DOIs, gene/chemical names, acronyms, author surnames). |
| **Reciprocal Rank Fusion (RRF)** | Merges dense and lexical rankings via $\sum 1 / (k + \text{rank})$ ($k = 60$) without needing raw cosine distances and lexical scores to share a numeric scale. |
| **Proactive Slot Rotation** | Tracks per-key sliding-window RPM/TPM/RPD usage in memory and rotates to the next healthy key/provider at `85%` utilization (`LLM_SLOT_HEADROOM_THRESHOLD=0.85`). |
| **AAD-Bound `AES-256-GCM`** | Encrypts server-vault BYOK keys with a fresh 96-bit nonce and binds the user's verified `owner_sub` as Additional Authenticated Data so ciphertext cannot be transplanted across accounts. |
| **Scale-to-Zero Drain Worker** | Replaces a 24/7 polling worker container (>2.5M vCPU-s/mo) with an on-demand ACA Manual Job (`--drain-and-exit`) that claims PostgreSQL leases until the queue is empty and exits to `0` replicas. |

---

## 3. Tracing Key Code Paths

### 3.1 PDF Ingestion & Evidence Creation

1. `POST /api/v1/research/workspaces/{id}/sources/pdf` (`app/research/routes.py`) or `POST /documents` (`app/main.py`) verifies `.pdf` extension and `MAX_UPLOAD_BYTES` (`20 MiB`).
2. `validate_pdf_upload()` (`app/services/pdf_ingestion.py`) checks the `%PDF-` signature, rejects encrypted PDFs, enforces `MAX_PDF_PAGES` (`1,000`) and `MAX_EXTRACTED_CHARACTERS` (`500,000`), and extracts per-page text with `pypdf`.
3. If `analyze_visuals=true`, `pypdfium2` renders up to `MAX_VISUAL_ANALYSIS_PAGES` (`30`) pages bounded to `1600px` max dimension, and Gemini generates structured figure/table notes tagged `extraction_method="gemini_visual_analysis"`.
4. Raw PDF bytes are saved via `app/stores/document_storage.py` (`local` disk in dev; **Cloudflare R2** with presigned download URLs in prod).
5. `EvidenceSpan` rows (with page, section, and character offsets) and `768`-d `gemini-embedding-001` vectors are persisted transactionally in `ResearchRepository` (`app/research/store.py`).

### 3.2 Hybrid Retrieval & Ranking Nuance (`app/services/retrieval.py`)

When answering a workspace chat message or retrieving synthesis context:

1. Query text is embedded (`RETRIEVAL_QUERY`) to fetch top `RETRIEVAL_CANDIDATES` (`20`) dense matches via `pgvector` HNSW (`<=>`) scoped strictly to `owner_sub` and `workspace_id` (or `source_ids`).
2. Lexical search retrieves top `20` keyword matches (`tsvector` GIN in PostgreSQL; `BM25Okapi` in SQLite/offline mode).
3. `hybrid_search()` computes RRF scores ($k = 60$) across `[dense_candidates, lexical_results]` and sorts by:
   - **`-rrf_score`** (primary signal—rewards consensus across dense and lexical lists),
   - **`-normalized_bm25`** (secondary tie-breaker when two chunks have identical RRF scores),
   - **`dense_rank`** (tertiary tie-breaker), and **`first_seen`** (deterministic final tie-breaker).

> **Interview precision tip:** Earlier prototypes sorted primarily by BM25; the current `app/services/retrieval.py` sorts **primarily by RRF score** and uses normalized BM25 strictly as the first tie-breaker. Being able to state that exact tuple order shows deep familiarity with the code.

### 3.3 Bounded Multi-Agent Research Run (`app/research/runner.py`)

1. **Idempotent Submission:** `POST /workspaces/{id}/runs` accepts `Idempotency-Key` (unique per `owner_sub`), persists the run + queued job in one SQL transaction, and invokes `WorkerJobDispatcher` (`in_process` thread locally; `Microsoft.App/jobs/start/action` on `synqra-worker-job` in ACA).
2. **Leased Claiming:** `app/research/worker.py` claims jobs with `SELECT ... FOR UPDATE SKIP LOCKED`, sets an expiring lease, and renews heartbeats while checking cooperative cancellation between stages.
3. **Bounded Stages:**
   - **Query Planner:** Structured `QueryPlanOutput` (`1..4` sub-questions, `1..3` search queries).
   - **Parallel 5-Provider Discovery:** OpenAlex, Crossref, arXiv, Semantic Scholar, PubMed (+ optional SearXNG).
   - **SSRF-Safe Acquisition:** `SafePageFetcher` validates public DNS IPs, pins sockets, checks `robots.txt`, and fetches designated `open_access_url` content within byte/time caps.
   - **Gap Reflection:** Up to `RESEARCH_MAX_REFLECTION_ROUNDS` (`2`) iterations (`GapReflectionOutput`) running targeted follow-up discovery/retrieval if sub-questions lack evidence.
   - **Validated Synthesis:** Structured `SynthesisOutput` validated by `app/research/validation.py` (`supported`/`partial` require $\ge 1$ context `evidence_id`; `contradicted` requires $\ge 2$; `unsupported` carries `0`). Saved in `needs_review`.

---

## 4. Key Files to Know Cold

| File | Responsibility |
| :--- | :--- |
| `app/main.py` | FastAPI app setup, CORS, `/health`, and compatibility `/documents` & `/questions` endpoints |
| `app/core/config.py` | Validated settings and fail-closed `APP_ENV=production` security invariants |
| `app/core/auth.py` | Entra ID v2.0 JWKS/JWT verification, `local_dev` bypass guard, and `X-SYNQRA-BYOK` header parser |
| `app/core/crypto.py` | HKDF-SHA256 key derivation + `AES-256-GCM` encryption/decryption with `owner_sub` AAD |
| `app/services/llm_orchestrator.py` | Multi-key/multi-provider slot pool, `85%` sliding-window headroom rotation, cooldowns, BYOK routing |
| `app/services/pdf_ingestion.py` | Permissive `pypdf` extraction, academic heading parser, `structure`/`semantic`/`fixed` chunking, `pypdfium2` render |
| `app/services/retrieval.py` | RRF (`k = 60`) + normalized BM25 tie-breaking |
| `app/services/job_trigger.py` | `in_process` thread vs Managed Identity `aca_job` trigger |
| `app/research/routes.py` | `/api/v1/public/*` showcase & `/api/v1/research/*` workspaces, chat, runs, `PATCH` editor, review, 4-format export, BYOK |
| `app/research/runner.py` & `worker.py` | Multi-stage agentic executor, PostgreSQL job leases, and `--drain-and-exit` worker |
| `infra/azure/main.bicep` | Scale-to-zero ACA, Manual Jobs, least-privilege RBAC, `0.15 GB/d` Log Analytics cap, `$0.01` budget alert |

---

## 5. High-Signal Technical Interview Q&A

### Architecture & FinOps

**Q1: How does SYNQRA Scholar achieve a permanent $0.00/month production bill rather than relying on 30-day free credits?**
Every layer uses an **Always-Free** tier with hard architectural caps: Cloudflare Pages (unlimited static hosting), Microsoft Entra ID (free up to 50k MAUs), Azure Container Apps Consumption with `minReplicas: 0` on `synqra-api` and Manual `--drain-and-exit` Jobs for background runs (within 180k vCPU-s/mo free), GHCR for public images (replacing paid ACR), Neon Serverless PostgreSQL in Singapore (0.5 GB + scale-to-zero compute, replacing `$73+/mo` Azure AI Search + PG VMs), Cloudflare R2 (10 GB + `$0` egress), native ACA encrypted secrets (replacing Key Vault per-op fees), and a `0.15 GB/day` hard cap on Log Analytics (`<= 4.65 GB/mo` vs the `5 GB/mo` Always-Free limit) backed by a `$1` monthly budget alerting at `1%` (`$0.01`).

**Q2: Why unify relational data, dense vectors, and lexical search inside PostgreSQL instead of keeping Milvus or Azure AI Search?**
Running separate relational and vector stores created dual-write consistency bugs (orphaned vectors when source deletes or migrations failed), extra network hops, `$73+/mo` cloud search minimums, and ~4 GiB of local Docker RAM (`etcd` + `minio` + `milvus`). Consolidating onto PostgreSQL 16 (`pgvector` HNSW + `tsvector` GIN) gives single-transaction ACID lifecycle (`ON DELETE CASCADE`), single-digit millisecond co-located queries between ACA `southeastasia` and Neon `ap-southeast-1`, and a lightweight 1-DB Docker Compose stack.

**Q3: Why did you replace `PyMuPDF` with `pypdf` and `pypdfium2`?**
`PyMuPDF` (`fitz` / MuPDF) is licensed under **GNU AGPL-3.0**, which imposes network-copyleft source disclosure requirements on SaaS/web services unless a commercial license is purchased. `pypdf` (BSD-3-Clause) and `pypdfium2` (Apache-2.0 / BSD-3-Clause bindings to Google's BSD-licensed PDFium) keep the entire dependency tree 100% permissive (`MIT` / `BSD` / `Apache-2.0`).

### Retrieval, Orchestration & Research Integrity

**Q4: How do you prevent free-tier LLM rate limits (`429`) from breaking multi-step research runs?**
`LLMOrchestrator` pools `1..N` keys across Gemini, Groq, Cerebras, OpenRouter, and custom OpenAI-compatible endpoints. It tracks sliding-window RPM, TPM, and RPD per slot and proactively shifts requests to the next healthy key/provider once a slot reaches `85%` utilization (`LLM_SLOT_HEADROOM_THRESHOLD=0.85`), while placing any `429`-faulted slot into a `Retry-After` cooldown and fanning sub-tasks across distinct slots.

**Q5: How does Dual-Mode BYOK protect user API keys?**
Users choose between **Browser-Only mode** (`X-SYNQRA-BYOK` header sent per request over TLS, scrubbed from logs, never stored in long-term tables) and **Server Vault mode** (`/api/v1/research/byok/keys`). Vault keys are encrypted with `AES-256-GCM` using a key derived via HKDF-SHA256 from `BYOK_MASTER_KEY`, a unique 96-bit random nonce per write, and the user's verified `owner_sub` as Additional Authenticated Data (AAD)—cryptographically binding each ciphertext to its owner.

**Q6: How does the research pipeline prevent fabricated citations and SSRF attacks?**
On acquisition, `SafePageFetcher` resolves DNS, blocks loopback/private/link-local/cloud-metadata IPs, pins sockets to verified public IPs, revalidates redirects, honors `robots.txt`, and only fetches scholarly full text from designated `open_access_url` links. On synthesis, the model receives only persisted `EvidenceSpan` records as untrusted data; `validation.py` verifies every cited `evidence_id` belongs to that exact context (`>=1` for `supported`/`partial`, `>=2` for `contradicted`), and newly generated or `PATCH`-edited drafts stay locked in `needs_review` until explicit human approval enables Markdown/DOCX/LaTeX/BibTeX export.

**Q7: How does least-privilege RBAC work between the API container and the worker job?**
In `infra/azure/main.bicep`, `synqra-api`'s `SystemAssigned` Managed Identity is assigned Azure's built-in `Container Apps Jobs Operator` role (`b9a307c4-5aa3-4b52-ba60-2b17c136cd7b`) with `scope: workerJob`. It can invoke `Microsoft.App/jobs/start/action` on `synqra-worker-job` when a run is queued, and holds zero permissions on `synqra-migration-job`, `appsEnvironment`, or the resource group.

---

## 6. Honest Trade-Offs & Current Limitations to Disclose

1. **Cold-Start Latency (`minReplicas: 0` + Neon Scale-to-Zero):** After idle periods, the first HTTP request or worker job wakes both the ACA container and Neon compute (~2–6 seconds cold start). Keeping `/demo` showcase endpoints fast and showing transparent stage events in the UI mitigates perceived latency without paying for 24/7 idle compute.
2. **Always-Free Storage Ceilings:** Neon's Always-Free tier caps relational + `pgvector` storage at `0.5 GB` (~100k–150k `768`-d chunks alongside metadata), and Cloudflare R2 caps free storage at `10 GB`. Larger institutional corpora require upgrading Neon/R2 or pruning old workspaces via `DELETE /workspaces/{id}`.
3. **Embedding Provider Consistency:** While text generation fails over seamlessly across Gemini, Groq, Cerebras, and OpenRouter, dense `vector(768)` indexing standardizes on `gemini-embedding-001` so stored vectors share one embedding space (falling back gracefully to lexical `tsvector`/BM25 search if no Gemini key is available).
4. **Multimodal Visual Analysis vs Dedicated OCR:** Opt-in `pypdfium2` + Gemini visual analysis (`analyze_visuals=true`, capped at 30 pages / `1600px`) captures chart trends and scanned text effectively, but is slower and less deterministic than a dedicated layout/OCR engine on dense 500-page archival scans.
5. **Citation Identity vs Scientific Truth:** Server-side validation guarantees every cited `evidence_id` exists in the retrieved source spans and matches support-label cardinality rules, **not** that the LLM interpreted the science without nuance errors—which is why human `needs_review -> approved` gating before export is mandatory.

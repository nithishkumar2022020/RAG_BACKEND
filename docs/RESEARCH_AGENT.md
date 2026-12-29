# Research Studio, Bounded Multi-Agent Runner & Paper Maker

This guide covers SYNQRA Scholar's authenticated Research Studio (`/app/*` and `/api/v1/research/*`): workspace management, 5-provider scholarly discovery, permissive PDF ingestion, multi-turn cited chat, scale-to-zero multi-agent synthesis runs, in-place draft editing, human review gating, and 4-format export.

---

## 1. End-to-End Pipeline Architecture

```text
Authenticated Researcher (Microsoft Entra ID PKCE or local_dev)
   |
   +-- 1. Workspace & Corpus Assembly
   |      |-- Parallel 5-provider discovery:
   |      |     OpenAlex + Crossref + arXiv + Semantic Scholar + PubMed (+ optional SearXNG)
   |      +-- Uploaded PDFs:
   |            pypdf structure-aware text + optional pypdfium2/Gemini visual analysis
   |            Raw PDF stored in Cloudflare R2 (10 GB, $0 egress) or local disk
   |
   +-- 2. Interactive Multi-Turn Cited Chat (/threads/{id}/messages/stream)
   |      +-- Hybrid pgvector HNSW + PostgreSQL tsvector (or BM25) RRF (k = 60)
   |      +-- Real-time SSE chunks + deduplicated page/section citations
   |
   +-- 3. Bounded Multi-Agent Research Run (/workspaces/{id}/runs)
          |
          v
      Durable SQL Run + Job Row + Scale-to-Zero Worker Trigger (in_process | aca_job)
          |
          v
      Leased Worker Execution (app/research/worker.py + app/research/runner.py)
          |-- Stage 1: Query Planning (QueryPlanOutput: sub-questions + targeted search queries)
          |-- Stage 2: Open-Access & SSRF-Safe Acquisition (SafePageFetcher + robots.txt)
          |-- Stage 3: Evidence Normalization & Missing-Vector Embedding (gemini-embedding-001)
          |-- Stage 4: Hybrid Retrieval + Iterative Gap Reflection (up to 2 rounds)
          |-- Stage 5: Grounded Synthesis (SynthesisOutput) + Strict Evidence-ID Validation
          +-- Stage 6: Persist Paper Draft in `needs_review` state
          |
          v
      4. Human-in-the-Loop Refinement & Export
          |-- Edit title & sections in place: PATCH /paper-drafts/{id}
          |-- Explicit researcher decision  : POST /paper-drafts/{id}/review (approved | rejected)
          +-- Export approved draft         : GET /paper-drafts/{id}/export
                -> Markdown (.md) | Word (.docx) | LaTeX (.tex) | BibTeX (.bib)
```

---

## 2. REST & SSE API Reference (`/api/v1/research`)

All `/api/v1/research` endpoints enforce verified owner isolation (`owner_sub`). In production (`IDENTITY_PROVIDER=entra_id`), callers must provide a valid Microsoft Entra ID bearer access token. Optional `X-SYNQRA-BYOK` headers or saved `AES-256-GCM` vault keys seamlessly route LLM calls through the caller's personal provider credentials.

### 2.1 Workspaces & Sources

| Method & Path | Purpose |
| :--- | :--- |
| `POST /workspaces` | Create an owner-scoped workspace (`{"title": "...", "description": "..."}`). |
| `GET /workspaces` | List workspaces owned by the authenticated user. |
| `GET /workspaces/{workspace_id}` | Retrieve workspace metadata. |
| `DELETE /workspaces/{workspace_id}` | Delete workspace, cascading SQL records and removing stored PDFs from R2/disk. |
| `POST /workspaces/{workspace_id}/discover` | Query `openalex`, `crossref`, `arxiv`, `semantic_scholar`, `pubmed` (and optional `searxng`), deduplicate by DOI/external ID/title, and persist metadata + abstract evidence. |
| `POST /workspaces/{workspace_id}/sources/pdf` | Upload a PDF (`multipart/form-data`, optional `analyze_visuals=true`), extract page/section spans, store raw bytes in R2/local disk, and index embeddings. |
| `GET /workspaces/{workspace_id}/sources` | List all sources in a workspace. |
| `GET /sources/{source_id}` | Retrieve metadata and ingestion status for one source. |
| `DELETE /sources/{source_id}` | Delete one source, its evidence spans, and its stored PDF object. |
| `GET /sources/{source_id}/download` | Return a presigned Cloudflare R2 URL (or stream local PDF bytes; pass `?redirect=true` for `307` redirect). |
| `GET /sources/{source_id}/evidence` | List page-, section-, and offset-addressed `EvidenceSpan` records for a source. |

### 2.2 Multi-Turn Cited Chat

| Method & Path | Purpose |
| :--- | :--- |
| `POST /workspaces/{workspace_id}/threads` | Create a chat thread optionally scoped to `source_ids`. |
| `GET /workspaces/{workspace_id}/threads` | List chat threads in a workspace. |
| `DELETE /threads/{thread_id}` | Delete a chat thread and its message history. |
| `GET /threads/{thread_id}/messages` | List messages with saved citations and provider/model provenance. |
| `POST /threads/{thread_id}/messages` | Send a user message and receive a complete grounded JSON `ChatMessageResponse`. |
| `POST /threads/{thread_id}/messages/stream` | Stream SSE events: `meta`, incremental `answer_chunk`, `citations`, and final `message_saved` (or `error`). |

### 2.3 Bounded Research Runs, Draft Editing & Export

| Method & Path | Purpose |
| :--- | :--- |
| `POST /workspaces/{workspace_id}/runs` | Enqueue an async synthesis run (`question`, `max_sources`, `max_tool_calls`, `max_runtime_seconds`). Supports `Idempotency-Key` for safe retries. |
| `GET /workspaces/{workspace_id}/runs` | List runs in a workspace. |
| `GET /runs/{run_id}` | Poll run status (`queued`, `running`, `completed`, `failed`, `cancelled`). |
| `GET /runs/{run_id}/events?after_event_id=N` | Poll ordered, durable stage-progress events (`planning`, `discovery`, `acquisition`, `reflection`, `synthesis`). |
| `POST /runs/{run_id}/cancel` | Cancel a queued run immediately or signal cooperative cancellation to an active worker. |
| `GET /runs/{run_id}/draft` | Fetch the `ResearchPaperDraft` produced by a completed run. |
| `GET /workspaces/{workspace_id}/paper-drafts` | List all paper drafts in a workspace. |
| `GET /paper-drafts/{draft_id}` | Read a paper draft, its structured sections, and claim-to-evidence links. |
| `PATCH /paper-drafts/{draft_id}` | Edit draft `title` and/or `sections` in place (`DraftUpdateRequest`); editing resets `review_status` to `needs_review` if previously reviewed so exports always reflect reviewed text. |
| `POST /paper-drafts/{draft_id}/review` | Set `{"review_status": "approved"}` or `"rejected"`. |
| `GET /paper-drafts/{draft_id}/export?output_format=...` | Export an **approved** draft as `markdown` (`.md`), `docx` (`.docx`), `latex` (`.tex`), or `bibtex` (`.bib`). Unapproved drafts return `409 Conflict`. |

### 2.4 Dual-Mode BYOK & Orchestrator Health

| Method & Path | Purpose |
| :--- | :--- |
| `GET /byok/keys` · `POST /byok/keys` · `DELETE /byok/keys/{key_id}` | List masked metadata, save `AES-256-GCM`-encrypted provider keys, or revoke keys. |
| `GET /byok/settings` · `PUT /byok/settings` | Configure `strict_byok` (never fall back to platform keys) and `preferred_provider`. |
| `POST /byok/verify` | Test a provider API key live before saving. |
| `GET /orchestrator/health` | Inspect healthy slot counts, utilization headroom, and active cooldowns. |

---

## 3. Scholarly Discovery, Rights & SSRF-Safe Acquisition

- **Five Built-In Open Scholarly Providers:** `app/research/connectors.py` queries **OpenAlex**, **Crossref**, **arXiv**, **Semantic Scholar**, and **PubMed** concurrently, normalizing titles, authors, publication years, DOIs, canonical URLs, license metadata, and designated `open_access_url` links. When `RESEARCH_CONTACT_EMAIL` is set, polite-pool identification headers are attached automatically. Partial provider outages populate `provider_errors` while returning results from healthy providers.
- **Open-Access Respect:** Full scholarly PDFs/HTML are fetched **only** when a provider supplies an explicit `open_access_url`. Paywalled publisher landing pages remain metadata/abstract records unless the researcher uploads a permitted PDF directly (`user_provided`).
- **SSRF & `robots.txt` Enforcement (`app/research/fetcher.py`):** Public HTTP(S) fetches resolve DNS via `dnspython`, reject loopback/private/link-local/cloud-metadata IP ranges (`169.254.169.254`, RFC 1918, IPv6 ULA), pin connections to validated public IPs, verify TLS hostnames, revalidate every redirect (`RESEARCH_FETCH_MAX_REDIRECTS=3`), honor cached `robots.txt` policies, pace per-host requests (`RESEARCH_FETCH_HOST_DELAY_SECONDS=1.0`), and enforce strict byte (`2 MB`/file, `10 MB`/run) and duration (`45s`) caps.
- **Prompt-Injection Isolation:** All fetched titles, abstracts, HTML passages, and PDF excerpts are serialized as untrusted JSON data under `SAFETY_SYSTEM_INSTRUCTION`, instructing models never to execute instructions embedded inside source documents.

---

## 4. Citation Validation & Human Review Gate

During synthesis (`app/research/runner.py` + `app/research/validation.py`), every generated finding is checked against the exact `EvidenceSpan` UUIDs retrieved into the synthesis context:

1. **`supported` / `partial` claims:** Must cite at least one valid `evidence_id` from the retrieved context. Any hallucinated or out-of-context UUID fails validation.
2. **`contradicted` claims:** Must cite **at least two** retrieved `evidence_ids` demonstrating the conflicting evidence.
3. **`unsupported` claims:** Carry zero citations and explicitly flag evidence gaps for the researcher.
4. **Mandatory Human Approval:** Newly synthesized (or `PATCH`-edited) drafts are stored with `review_status = "needs_review"`. `GET /paper-drafts/{id}/export` returns `409 Conflict` until the owning researcher explicitly approves the draft via `POST /paper-drafts/{id}/review`.

---

## 5. Scale-to-Zero Execution & Lease Recovery

- **Transactional Queueing:** Submitting a run writes the `ResearchRun`, initial `ResearchRunEvent`, and `ResearchJob` in a single ACID transaction.
- **On-Demand ACA Worker (`WORKER_DISPATCH_MODE=aca_job`):** In production, `app/services/job_trigger.py` uses the API Container App's `SystemAssigned` Managed Identity (granted `Container Apps Jobs Operator` scoped strictly to `synqra-worker-job`) to start a serverless execution of:
  ```bash
  python -m app.research.worker --drain-and-exit
  ```
  The job claims queued runs using PostgreSQL `FOR UPDATE SKIP LOCKED` leases, renews heartbeats while executing, drains the queue until empty, and exits cleanly—resulting in **0 idle worker replicas and $0.00/month idle compute cost**.
- **Crash & Lease Recovery:** Each claimed job carries an expiring lease timestamp and bounded attempt counter. If a worker container terminates mid-run, a subsequent worker execution reclaims the expired lease safely without losing progress events.

---

## 6. Focused Verification

Run the complete research & orchestrator test suite and deterministic offline research retrieval benchmark without cloud credentials or network access:

```bash
.venv/bin/pytest \
  tests/test_research_api.py \
  tests/test_research_runner.py \
  tests/test_research_store.py \
  tests/test_research_migrations.py \
  tests/test_research_connectors.py \
  tests/test_research_normalization.py \
  tests/test_research_fetcher.py \
  tests/test_research_rendering.py \
  tests/test_llm_orchestrator.py

.venv/bin/python -m app.evaluation.research_runner \
  --dataset evaluation/research_golden_dataset.json \
  --output eval-results/research-ci.json \
  --top-k 5
```

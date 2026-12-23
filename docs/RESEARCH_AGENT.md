# Research Agent and Paper Maker

This guide describes the first working backend path from research question to reviewed,
exportable literature-review draft. It complements the existing PDF Q&A pipeline; it does not
replace its endpoints or its in-process ingestion queue.

## System boundary

```text
Authenticated researcher
   |
   +-- create workspace and add sources
   |      +-- OpenAlex / Crossref / arXiv metadata
   |      +-- optional self-hosted SearXNG search
   |      +-- researcher-provided PDF (text, optional visual analysis)
   |
   +-- submit a research run
          |
          v
      SQL job + event log
          |
          v
      Separate research worker
          +-- lease, heartbeat, cancellation, runtime/tool/source budgets
          +-- retrieve permitted public pages and open-access PDFs
          +-- persist located evidence in SQL
          +-- workspace-filtered lexical + Milvus/Azure AI Search dense retrieval (RRF)
          +-- configured model synthesis (Gemini/Azure OpenAI) with evidence-ID validation
          +-- save draft in needs_review state
          |
          v
      Researcher approves or rejects; only approved drafts can be exported
      Markdown / DOCX / LaTeX
```

The research records are additive. Existing `/documents`, `/questions`, and
`/questions/stream` remain the PDF Q&A API and continue using the existing document store and
in-process upload queue. Research evidence uses its own SQL tables and a separate vector
collection/index (`RESEARCH_MILVUS_COLLECTION` or the configured Azure AI Search index).
The Azure adapters are implemented but have not been deployed or live-tested; see the
[Azure migration guide](AZURE_MIGRATION.md).

## API

All endpoints are under `/api/v1/research`. In production they require an access token from the
configured Cognito or Entra identity provider; every workspace, source, run, event, and draft
lookup is scoped to the verified token `sub`. Local development without authentication uses the single
`local-development` owner. Workspace and run responses intentionally omit `owner_sub`.

| Method and path | Purpose |
|---|---|
| `POST /workspaces` | Create a private workspace from `{"title":"...", "description":"..."}` |
| `GET /workspaces` | List only the caller's workspaces |
| `GET /workspaces/{workspace_id}` | Read one owned workspace |
| `POST /workspaces/{workspace_id}/sources/pdf` | Upload a PDF as user-provided evidence; multipart `file`, optional `analyze_visuals=true` |
| `POST /workspaces/{workspace_id}/discover` | Search providers and persist deduplicated source metadata and abstracts |
| `GET /workspaces/{workspace_id}/sources` | List source metadata in the workspace |
| `GET /sources/{source_id}` | Read one owned source |
| `GET /sources/{source_id}/evidence` | Read page/section/offset-addressable evidence |
| `POST /workspaces/{workspace_id}/runs` | Queue a bounded research run; accepts `Idempotency-Key` |
| `GET /runs/{run_id}` | Poll run state |
| `GET /runs/{run_id}/events?after_event_id=N` | Poll durable progress events |
| `POST /runs/{run_id}/cancel` | Cancel queued work or request cancellation of active work |
| `GET /paper-drafts/{draft_id}` | Read a draft and its claims/evidence links |
| `POST /paper-drafts/{draft_id}/review` | Approve or reject a draft; body is `{"review_status":"approved"}` or `rejected` |
| `GET /paper-drafts/{draft_id}/export?output_format=markdown` | Export an approved draft as Markdown, DOCX, or LaTeX |

Discovery accepts a query, provider list (`openalex`, `crossref`, `arxiv`, `searxng`),
per-provider result limit, and an overall result cap. The defaults search OpenAlex, Crossref,
and arXiv. SearXNG is only enabled when `RESEARCH_WEB_SEARCH_URL` points to an operator-managed
instance. A provider failure is returned in `provider_errors` when another provider succeeds;
if every selected provider fails, the endpoint returns `502`.

An `Idempotency-Key` can be reused only with the same run payload. A repeated matching request
returns the original run rather than enqueueing duplicate work. Events are durable; a client
can resume polling from the last `event_id`.

## Acquisition, rights, and provenance

- OpenAlex, Crossref, and arXiv return citation metadata and abstracts where available.
  Search-result snippets from SearXNG are metadata only and are never treated as evidence.
- For scholarly records, the worker fetches full text only from a provider-designated
  `open_access_url`; a publisher landing page without an open-access URL remains metadata or
  abstract evidence. Researcher-uploaded PDFs are marked `user_provided`.
- Public web pages returned by SearXNG are fetched only over HTTP(S), with public-address DNS
  validation, address-pinned connections, TLS hostname verification, redirect revalidation,
  byte/time/concurrency limits, host pacing, and a cached robots.txt check.
- HTML extraction omits script, style, and other non-visible/active content. PDF text evidence
  retains page number and character offsets. Optional visual descriptions are identified as
  Gemini-generated extraction, not native text.
- Source records keep provider/external identifiers, DOI, canonical/open-access URLs, authors,
  publication metadata, rights/ license fields, retrieval time, and content hash when fetched.
  Evidence spans link back to a source and a page/section/offset.
- Only source evidence is provided to synthesis. Supported/partial claims must cite evidence
  IDs present in the retrieved context; contradicted findings must cite at least two evidence
  spans; unsupported findings carry no citation and are labeled as insufficient evidence.
  Unknown IDs fail validation. These support labels are model assessments, not independent
  proof that the sources substantiate a claim. The resulting draft remains `needs_review`;
  export requires an explicit researcher approval.

These controls reduce unsafe fetching and fabricated citations; they do not establish copyright
permission for arbitrary text reuse, peer-review quality, or correctness of model-generated
interpretations. Researchers remain responsible for validating coverage, licensing, extraction,
citations, and findings before publication.

## Run processing and storage

The API creates a research run and durable SQL job in the same transaction. The worker claims
jobs with a PostgreSQL row lock and expiring lease, renews the lease while processing, records
stage progress, checks cancellation, and bounds work by runtime, tool-call, and source limits.
Retryable provider failures use bounded backoff; terminal failures persist a stable error code.
If a worker stops, another worker can reclaim an expired lease.

SQL is the source of truth for workspaces, source metadata, evidence, runs, progress events,
run-to-evidence references, and paper drafts. Dense research vectors are in a separate
workspace-filtered Milvus collection or Azure AI Search index. Lexical retrieval queries the SQL evidence table. The
worker uses reciprocal-rank fusion to combine lexical and dense results.

Run the schema migrations before starting the API or worker:

```sh
alembic upgrade head
alembic check
```

The Compose stack runs the migration service before the API. To enable the separate worker in
Compose, set `GEMINI_API_KEY`, configure a reachable Milvus endpoint, then run:

```sh
docker compose --profile research up --build -d
docker compose logs -f api research-worker
```

For the local Milvus profile:

```sh
docker compose --profile local-milvus --profile research up --build -d
```

The default local SQL URL is SQLite and is suitable for a single local worker, not worker
scale-out. Production requires a remote PostgreSQL `RESEARCH_DATABASE_URL`; deploy the API and
worker as separate processes and scale workers only with shared PostgreSQL and Milvus. Azure deployments can enable Azure Monitor/OpenTelemetry with
`AZURE_MONITOR_ENABLED=true` and a connection string supplied from Key Vault. Metrics use
fixed stage dimensions; questions, evidence text, and credentials are not included. Earlier
CloudWatch notes are historical; the current application no longer wires CloudWatch. No cloud
resources are provisioned by the local Compose commands.

### Operations checklist

- Back up PostgreSQL using the managed database's encrypted backup/PITR facility. Before a
  recovery or schema rollout, restore a backup into a non-production database and run
  `alembic upgrade head` there first. Research jobs and events live in PostgreSQL; expired
  worker leases can be reclaimed after a process restart.
- Treat Milvus/Azure AI Search vectors as a derived index and retain the SQL evidence records as the citation
  authority. The current worker indexes missing vectors for evidence in a submitted run; a
  complete collection rebuild procedure is not yet exposed as an operator command.
- Preserve user-provided originals in the configured local/R2/Blob storage and apply the
  organization's access, retention, and backup policies to that storage separately from
  PostgreSQL.
- Scale workers only after using a shared PostgreSQL database and vector service. Use growing
  queued-job count/age as the signal to add workers, then watch retryable failures, run
  duration, provider quotas, and database/vector-store load. The `research` Compose profile
  starts one worker; it is not a production autoscaler.
- If Azure Monitor metrics are enabled, consider alarms on `RunFailed`, `RetryableFailures`, and
  sustained `RunDuration`/stage-duration increases. These metric records do not provision
  alarms, dashboards, databases, buckets, or access policies.
- Restrict production credentials to the API/worker roles that need them. Do not place tokens,
  private evidence, or source text in metric dimensions or operational alert messages.

## Current limitations

- This is an initial research workflow, not an autonomous general-purpose agent. It uses fixed
  discovery providers and one bounded pipeline; it does not execute arbitrary plans or tools.
- Workspace membership/sharing roles are modeled for future use but current access is
  owner-only.
- Research PDFs are persisted through the configured local/R2/Blob document-storage adapter, but
  this API does not yet expose original-file download or deletion.
- PDF visual analysis is opt-in and bounded; it produces model-generated notes, not guaranteed
  OCR, table extraction, or image understanding.
-   - A deterministic fictional research fixture now measures workspace SQL lexical evidence
    retrieval and page-citation coverage. It does not measure scholarly discovery, semantic
    claim support, provider cost, or end-to-end latency; those require curated judgments and/or
    separately gated live evaluation. Contract tests exercise unsupported and contradictory
    claim labels, while researchers must independently inspect the actual evidence.
- Drafts can be approved or rejected and exported, but no in-place researcher editing/version
  endpoint is implemented yet.
- Worker completion is represented by run status `completed`; draft review status is tracked
  independently as `needs_review`, `approved`, or `rejected`.

## Focused verification

```sh
pytest tests/test_research_api.py tests/test_research_runner.py \
  tests/test_research_store.py tests/test_research_migrations.py \
  tests/test_research_connectors.py tests/test_research_normalization.py \
  tests/test_research_fetcher.py tests/test_research_rendering.py
ruff check app tests
```

Run the offline research retrieval benchmark without Gemini, Milvus, network access, or
credentials:

```sh
python -m app.evaluation.research_runner \
  --dataset evaluation/research_golden_dataset.json \
  --output eval-results/research-latest.json \
  --top-k 5
```

It reports per-case and mean Hit Rate, Recall, MRR, nDCG, and page-citation precision/recall/F1.
The fictional fixture is intentionally small and tests lexical retrieval behavior; do not treat
its scores as evidence of research-quality synthesis or as a substitute for human review.

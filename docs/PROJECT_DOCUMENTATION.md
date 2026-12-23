# PDF RAG API Project Documentation

## 1. Overview

This project is a FastAPI-based Retrieval-Augmented Generation (RAG) service focused on PDF documents. It allows a user to upload a PDF, extract text page by page, optionally analyze rendered pages, split the resulting text into chunks, embed those chunks, store them with metadata in a vector store, and answer natural-language questions grounded in the uploaded document content. Gemini/Milvus remain available for local and transition use; Azure OpenAI and Azure AI Search are the Azure target.

The implementation follows a practical hybrid retrieval pattern:

- Dense retrieval using vector similarity in Milvus or Azure AI Search
- Lexical retrieval using BM25 over chunk text
- Reciprocal Rank Fusion (RRF) to combine both retrieval streams
- Final answer generation with Gemini or Azure OpenAI using retrieved text snippets as source context

This project is a FastAPI backend for PDF-based Q&A with Cognito or Entra ID authentication
and per-user retrieval isolation in production. Azure providers are implemented, but production
provisioning and data cutover are not complete. It can be extended with document lifecycle
management, persistent job tracking, and front-end integrations. For a beginner-oriented
walkthrough and interview question bank, see the [interview guide](INTERVIEW_GUIDE.md).

The project now has an additive, bounded research workflow: scholarly source discovery,
researcher-provided PDFs, safe public/open-access acquisition, located evidence, durable runs,
hybrid retrieval, citation-validated synthesis, and review-gated paper export. It remains a
fixed pipeline rather than an unrestricted autonomous agent. See the
[Research Agent guide](RESEARCH_AGENT.md) for its API and operational details.

## 2. Current status

The project is in a working MVP state. The implemented features include:

- PDF upload validation and parsing, with opt-in Gemini visual analysis for page images
- Local storage of uploaded original PDFs
- Text chunking with configurable overlap
- Embedding generation through Gemini
- Milvus-backed vector indexing
- Hybrid search with BM25 + vector ranking
- Answer generation with source citations
- Health endpoint and FastAPI OpenAPI docs
- Cognito and Entra ID access-token verification and per-user document/retrieval isolation
- Research workspaces and sources with provider/access provenance, page-addressable evidence,
  SQL-backed runs/events/leases, hybrid retrieval, cited paper drafts, and approval/export APIs
- OpenAlex, Crossref, arXiv, and optional self-hosted SearXNG metadata discovery
- SSRF-resistant public page fetching with robots policy, bounded HTML/PDF normalization, and
  opt-in user PDF visual analysis
- Separate worker process with run budgets, cancellation, lease renewal/recovery, and
  Azure Monitor/OpenTelemetry integration
- Azure OpenAI, Azure AI Search, Blob Storage, Entra ID, Azure Monitor, and PostgreSQL adapters
- Dry-run-first R2, research SQL, and Milvus migration commands with optional Entra owner mapping
- Azure Bicep foundation and manual-only Azure Container Apps deployment workflow; no live
  deployment or data migration has been run
- Test coverage for ingestion, retrieval, and API contracts

The research workflow is intentionally additive and does not change the existing PDF Q&A
endpoints. Legacy PDF uploads still use their in-process queue; research runs use separate
versioned SQL migrations and the dedicated worker. Both workflows can use the same document
storage adapter, but retain separate source/evidence and retrieval models.

For a chronological troubleshooting record—including symptoms, causes, fixes, verification,
and remaining deployment tasks—see the [issues and solutions log](ISSUES_AND_SOLUTIONS.md).
Update that log whenever a newly encountered issue is resolved.

## 3. Architecture at a glance

The system is structured as a layered application:

- API layer: FastAPI endpoints in `app/main.py`
- Core configuration: environment-driven settings in `app/core/config.py`
- Domain/service logic: ingestion and question-answer orchestration in `app/services/`
- Storage adapters: original PDF persistence and vector search storage in `app/stores/`
- Research API, acquisition, retrieval, leased worker, and paper maker in `app/research/`
- Deployment: containerized FastAPI service, with optional local Milvus/etcd/MinIO via Docker Compose

High-level flow:

1. A PDF is uploaded via `POST /documents`
2. The file is checked for extension and size limits
3. The PDF is parsed with PyMuPDF and text is extracted page by page
4. Optionally, pages are rendered as bounded PNG images and Gemini produces visual notes
5. Text and visual notes are chunked into overlapping segments
6. Each chunk is embedded using Gemini embeddings
7. Chunks and vectors are inserted into Milvus
8. User asks a question through `POST /questions`
9. The question is embedded and searched against Milvus
10. Chunks are reranked using BM25 + vector fusion
11. Gemini generates an answer grounded in the matched excerpts
12. Citations are returned as document and page references

Research runs follow the separate flow in [RESEARCH_AGENT.md](RESEARCH_AGENT.md): create a
workspace, discover or upload sources, submit an idempotent bounded run, poll durable events,
then review the generated citations before exporting.

## 4. Repository structure

```text
.
├── app/
│   ├── core/
│   │   ├── auth.py                  # Cognito and Entra JWT verification
│   │   └── config.py                # Settings and environment configuration
│   ├── operations/                  # Safe R2/SQL/vector migration utilities
│   ├── research/
│   │   ├── routes.py                # Owner-scoped research and paper APIs
│   │   ├── models.py                # Workspace/source/evidence/run/draft contracts
│   │   ├── connectors.py            # Scholarly/SearXNG discovery adapters
│   │   ├── fetcher.py               # SSRF/robots-controlled public page fetcher
│   │   ├── runner.py                # Bounded acquisition, retrieval, synthesis pipeline
│   │   ├── worker.py                # Lease heartbeat and durable run processing
│   │   ├── rendering.py             # Markdown, DOCX, and LaTeX export
│   │   ├── store.py                 # SQL repository, jobs, citations, and drafts
│   │   └── migrations/              # Alembic schema history
│   ├── services/
│   │   ├── pdf_ingestion.py          # PDF validation, extraction, and chunking
│   │   ├── rag.py                   # Main orchestration for ingestion and QA
│   │   └── retrieval.py             # BM25 + dense fusion logic
│   ├── stores/
│   │   ├── document_storage.py      # Local document store abstraction
│   │   ├── milvus.py                # Milvus collection management and queries
│   │   └── __init__.py
│   ├── main.py                      # FastAPI app and routes
│   └── development/                 # Additional development assets or prototype code
├── data/                            # Local data directory for uploaded PDFs
├── docs/
│   └── PROJECT_DOCUMENTATION.md     # Project documentation
├── infra/azure/main.bicep           # Azure service foundation and managed identities
├── tests/
│   ├── test_api.py                  # FastAPI contract tests
│   ├── test_auth.py                 # Cognito token and access-control tests
│   ├── test_pdf_ingestion.py       # Chunking and PDF parsing tests
│   └── test_retrieval.py           # Retrieval ranking tests
├── .env.example                     # Sample environment variables
├── .gitignore
├── Dockerfile                       # FastAPI container image
├── .dockerignore                    # Excludes local secrets and development files from builds
├── docker-compose.yml               # FastAPI service and optional local Milvus stack
├── pyproject.toml                   # Python project and dependency config
├── README.md                        # Short project entry point
└── opencode.jsonc                   # Project-specific editor/runtime config
```

## 5. Core configuration

The application settings are defined in `app/core/config.py` and loaded from environment variables plus `.env`.

Key settings:

- `MODEL_PROVIDER`: `gemini` or `azure_openai`; local default is `gemini`
- `AZURE_OPENAI_ENDPOINT`, deployment names, and managed identity/API key: Azure OpenAI
- `GEMINI_API_KEY`: API key for Google GenAI when using Gemini
- `GEMINI_EMBEDDING_MODEL`: embedding model name, default `gemini-embedding-001`
- `GEMINI_GENERATION_MODEL`: generation model, default `gemini-2.5-flash`
- `EMBEDDING_BATCH_SIZE`: texts per embedding request, default `100` (maximum `100`)
- `EMBEDDING_REQUESTS_PER_MINUTE`: client-side request pacing target, default `30` (maximum `99`)
- `EMBEDDING_RETRY_ATTEMPTS`: additional retries for provider 429 responses, default `3` (maximum `5`)
- `EMBEDDING_DIMENSION`: embedding vector size, default `768`
- `GEMINI_TIMEOUT_MS`: finite timeout for Gemini API calls in milliseconds, default `120000`
- `VECTOR_STORE_BACKEND`: `milvus` or `azure_ai_search`; local default is `milvus`
- `AZURE_AI_SEARCH_ENDPOINT`, authentication mode, and document/research index names
- `MILVUS_URI`: Milvus/Zilliz endpoint; local default is `http://localhost:19530`
- `MILVUS_TOKEN`: Zilliz Cloud cluster token; leave empty for unauthenticated local Milvus
- `MILVUS_COLLECTION`: vector collection name, default `rag_chunks_v2`
- `RESEARCH_MILVUS_COLLECTION`: dense research-evidence collection, default
  `research_evidence_v1`
- `RESEARCH_DATABASE_URL`: research API/worker database; local default is SQLite at
  `data/research.db`, while production requires a remote PostgreSQL URL
- `RESEARCH_WEB_SEARCH_URL`: optional operator-managed SearXNG JSON API base URL; no hosted or
  paid search provider is assumed
- `RESEARCH_WEB_SEARCH_TIMEOUT_SECONDS`: per-request provider timeout, default `10`
- `RESEARCH_CONTACT_EMAIL`: optional contact address sent to OpenAlex and Crossref
- `RESEARCH_FETCH_TIMEOUT_SECONDS`, `RESEARCH_FETCH_MAX_DURATION_SECONDS`,
  `RESEARCH_FETCH_MAX_BYTES`, `RESEARCH_FETCH_MAX_REDIRECTS`,
  `RESEARCH_FETCH_CONCURRENCY`, `RESEARCH_FETCH_HOST_DELAY_SECONDS`: bounds and pacing for
  safe public-page acquisition
- `RESEARCH_MAX_FETCHED_BYTES_PER_RUN`: aggregate page-response byte budget per run, default
  `10000000`; robots policy responses are separately bounded by the per-fetch limit
- `APP_ENV`: `development` or `production`; Compose requires this to be explicitly set
- `IDENTITY_PROVIDER`: `cognito` or `entra_id`; local default is `cognito`
- `ENTRA_TENANT_ID`, `ENTRA_API_AUDIENCE`: Entra JWT tenant and audience configuration
- `COGNITO_AUTH_ENABLED`: enable Cognito access-token validation
- `COGNITO_REGION`, `COGNITO_USER_POOL_ID`, `COGNITO_APP_CLIENT_ID`: expected Cognito
  identity provider and app client
- `CORS_ALLOWED_ORIGINS`: explicit browser origins for Flutter Web; wildcard origins are
  rejected
- `AZURE_MONITOR_ENABLED`, `AZURE_MONITOR_CONNECTION_STRING`: opt-in Azure Monitor export;
  production uses a Key Vault-backed connection string
- `DATA_DIR`: local storage root, default `data`
- `DOCUMENT_STORAGE_BACKEND`: `local`, `r2`, or `azure_blob`, default `local`
- `AZURE_STORAGE_ACCOUNT_URL`, `AZURE_STORAGE_CONTAINER`, `AZURE_STORAGE_PREFIX`, and
  managed identity or connection-string settings for Blob Storage
- `R2_ACCOUNT_ID`: Cloudflare account ID used to form the R2 S3-compatible endpoint
- `R2_BUCKET`: R2 bucket name for original uploaded PDFs
- `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`: R2 S3 API credentials
- `R2_PREFIX`: object key prefix, default `documents`
- `CHUNKING_STRATEGY`: `semantic` or `fixed`, default `semantic`
- `CHUNK_SIZE`: maximum chunk length, default `1000`
- `CHUNK_OVERLAP`: overlap between chunks, default `200`
- `SEMANTIC_BREAKPOINT_PERCENTILE`: distance percentile for semantic split points, default `90`
- `RETRIEVAL_CANDIDATES`: candidate count for searching, default `20`
- `TOP_K`: top results returned to the LLM, default `5`
- `RRF_K`: reciprocal rank fusion constant, default `60`
- `MAX_UPLOAD_BYTES`: file size limit, default `20 MiB`
- `MAX_PDF_PAGES`: maximum pages extracted from a PDF, default `1000`
- `MAX_EXTRACTED_CHARACTERS`: extracted-text limit across the PDF, default `500000`
- `MAX_SEMANTIC_SENTENCES`: sentence limit per page before semantic embedding, default `10000`
- `MAX_DOCUMENT_CHUNKS`: maximum chunks indexed for one document, default `10000`
- `MAX_VISUAL_ANALYSIS_PAGES`: maximum rendered pages for opt-in Gemini visual analysis, default `30`
- `VISUAL_ANALYSIS_MAX_IMAGE_DIMENSION`: maximum rendered image dimension in pixels, default `1600`

The environment file is `.env`, copied from `.env.example` during local setup.

Research tables are managed with Alembic; run `alembic upgrade head` before starting the API
or worker. Compose runs migrations before the API. The repository scopes workspace and source operations to the verified identity-provider
subject, validates run evidence and claims on the server, and
persists drafts in `needs_review` state. Local SQLite is supported for a single local worker;
production requires remote PostgreSQL for durable leases and safe worker scale-out. Run
`alembic check` after changing SQLAlchemy models to detect missing migration operations.

Visual analysis is an upload-level opt-in: send `analyze_visuals=true` with the
`POST /documents` multipart form. It renders every page, sends one image request per page to
the configured Gemini generation model, and appends concise visual notes to that page's
searchable text. This can add significant cost and processing time; the page count is bounded
by `MAX_VISUAL_ANALYSIS_PAGES`, and rendered dimensions are bounded by
`VISUAL_ANALYSIS_MAX_IMAGE_DIMENSION`. Scanned PDFs can be ingested through this path even
when native text extraction returns no text, but the capability is not a specialized OCR
pipeline and its visual interpretations should be validated.
This approach makes image content searchable through generated text and the existing text
embeddings; it does not store image vectors or perform direct image-to-image retrieval.

## 5.1 Authentication and user-data isolation

When authentication is enabled, all document and question routes plus every
`/api/v1/research` workspace, source, run, event, and draft route require a bearer access token.
`GET /health` remains unauthenticated for container health checks.

`IDENTITY_PROVIDER=cognito` validates the Cognito user-pool JWKS, issuer, token use, and app
client. `IDENTITY_PROVIDER=entra_id` validates the Entra JWKS, tenant issuer, tenant ID, and
configured API audience. Clients must send the **access token**, not an ID token. Login and
password management belong to the identity provider/frontend, not this API.

The verified `sub` claim is the only source of the authenticated user ID. Ingestion stores
that owner ID on chunks; vector search, lexical candidate selection, whole-document retrieval,
and ingestion-job status are scoped to it. Research workspace and source/run/draft operations
also use the verified subject; public workspace/run API responses omit the internal owner
subject. A supplied `document_id` only narrows the search
within that owner scope and is not an authorization credential. Documents indexed before
owner metadata was added will not appear for authenticated users and should be re-ingested.

Original PDF files in R2 are written by the backend, but there are currently no API endpoints
to read or delete those objects. If such endpoints are added, they must enforce ownership
server-side rather than relying on an opaque document ID.

Authentication bypass is intended only for local development. Production settings reject
disabled or incomplete identity-provider configuration. The existing EC2 workflow sets
`APP_ENV=production`; the Azure Bicep foundation sets Entra ID for Container Apps. Entra
subjects are different from Cognito subjects: existing research owners and PDF chunk owners
must be mapped with the migration utility before identity cutover. Local Nginx exposes HTTP
on port 80. The production overlay uses
`nginx/production.conf`, publishes port 443, mounts Let's Encrypt certificate files, redirects
ordinary HTTP traffic to HTTPS, and proxies HTTPS requests to the API. Real-token testing
requires valid provisioned certificates, correct DNS and EC2/network configuration, and
appropriately restricted direct instance ingress; Compose does not provision certificates.

Flutter Web additionally requires `CORS_ALLOWED_ORIGINS` to list its exact HTTPS origin.
Native Android and iOS clients do not use browser CORS. CORS does not replace authentication
or TLS.

### Azure Monitor

The API and research worker can export traces, logs, and metrics to Application Insights
through Azure Monitor OpenTelemetry. Set `AZURE_MONITOR_ENABLED=true` and provide
`AZURE_MONITOR_CONNECTION_STRING`; Azure deployments should resolve this from Key Vault rather
than committing it. Azure SDK, FastAPI, requests, and urllib instrumentation are configured
when enabled. Local structured logs remain useful if export is disabled or unavailable.

Ingestion logs include stage starts/completions, elapsed time, extracted page/character counts,
chunk counts, embedding batch timing, and vector-index operations. A stage or batch with a
start event and no completion event identifies the last observed processing point, not
necessarily the root cause. Azure Monitor export is not durable job state and does not create
dashboards or alerts automatically. The earlier CloudWatch setup is historical and is no
longer wired into the current application.

## 6. Runtime dependencies

The project depends on:

- FastAPI for the REST API
- Uvicorn for ASGI serving
- Azure Identity, Azure Storage, Azure AI Search, and Azure Monitor SDKs for Azure adapters
- Boto3 for the still-supported Cloudflare R2 adapter and migration utility
- OpenAI SDK for Azure OpenAI deployments
- PyMuPDF (`pymupdf`) for PDF parsing
- Google GenAI SDK for Gemini embeddings and answer generation
- Milvus Python client (`pymilvus`) for vector storage and retrieval
- Rank-BM25 for lexical scoring
- SQLAlchemy and Alembic for research persistence and versioned migrations, with psycopg 3 for
  PostgreSQL deployments
- dnspython for bounded public DNS resolution during safe page fetching
- python-docx for DOCX paper export
- python-multipart for file uploads
- Pytest and Ruff for testing and linting

## 7. Local development setup

### 7.1 Requirements

- Python 3.11+
- Docker Desktop or Docker Compose compatible environment
- A valid Google Gemini API key

### 7.2 Setup steps

```bash
cp .env.example .env
# Add your GEMINI_API_KEY value to .env

docker compose up --build -d
```

This builds the FastAPI container and the Nginx reverse proxy. The API is served through Nginx at:

- Swagger UI: `http://localhost/docs`
- Health check: `http://localhost/health`

The container receives application configuration from `.env`. `.env` is excluded from the Docker
build context and is not copied into the image. Local original PDFs are persisted in the named
`app_data` volume. View logs with `docker compose logs -f api nginx` and stop containers with
`docker compose down`.

The SQLite research database is stored under the same `/app/data` mount by default. Compose runs
the `migration` service before starting the API. For a production configuration, set
`RESEARCH_DATABASE_URL` to a reachable remote PostgreSQL connection URL; production settings
reject SQLite and local PostgreSQL hosts. Start the bounded research worker with
`docker compose --profile research up --build -d`; it shares the same migration dependency and
database settings. SQLite is suitable for the default single local worker only; production
scale-out requires shared PostgreSQL and Milvus.

The `.env.example` template uses `MILVUS_URI=http://localhost:19530`. For a hosted Zilliz
endpoint, replace it with the cluster endpoint and set its token. To use the optional local
Milvus stack from the API container, set `MILVUS_URI=http://milvus:19530` in `.env`, then run:

```bash
docker compose --profile local-milvus --profile research up --build -d
```

The `local-milvus` profile starts Milvus with its etcd and MinIO dependencies. The containerized
API must use the Compose service hostname `milvus`, rather than `localhost`, to reach it.

For non-containerized development, use `.venv/bin/pip install -e '.[dev]'` and
`.venv/bin/uvicorn app.main:app --reload`. When running the API on the host with local Milvus, use
`MILVUS_URI=http://localhost:19530`. Apply research database changes with
`.venv/bin/alembic upgrade head`; start a local single worker with
`.venv/bin/python -m app.research.worker` after configuring Gemini and Milvus.

### 7.3 Running tests

```bash
.venv/bin/pytest
```

### 7.4 Branch-based CI and deployment

The GitHub Actions workflow runs Ruff, pytest, and the offline RAG evaluation on pushes to
`main` and `develop` and pull requests targeting either branch. Successful pushes act by branch:

- `main` builds and pushes the API image to GitHub Container Registry (GHCR), tagged with the
  commit SHA and `latest`, then deploys that exact SHA-tagged image to EC2. Pull requests do not
  publish or deploy.
- `develop` deploys the current source to the laptop through the `rag-laptop` self-hosted runner
  and publishes the documentation website. Pull requests do not deploy.

The image name is `ghcr.io/nithishkumar2022020/rag_backend`. The publishing job uses the
automatically provided `GITHUB_TOKEN` with job-scoped `packages: write` permission. The EC2 job
connects over SSH, authenticates to GHCR, checks out the matching `main` commit for Compose and
Nginx configuration, pulls the immutable commit-tagged API image, and restarts Compose without
building the image on EC2. It verifies `http://127.0.0.1/health` after the restart.

Configure these secrets in the GitHub `production` environment:

- `EC2_HOST`: the EC2 public DNS name or IP address.
- `EC2_USER`: the SSH account used for deployment.
- `EC2_DEPLOY_PATH`: absolute path to the checked-out project on EC2.
- `EC2_SSH_PRIVATE_KEY`: private key authorized for that EC2 account.
- `EC2_KNOWN_HOSTS`: pinned SSH host-key entry for the EC2 host.
- `GHCR_USERNAME`: GitHub username authorized to read the package.
- `GHCR_READ_TOKEN`: GitHub classic personal access token with `read:packages` scope.

Grant that token's user access to the GHCR package. The deployment job logs in remotely only to
pull the image and logs out at the end. On EC2, install Docker Engine and the Compose plugin,
clone this repository into `EC2_DEPLOY_PATH`, configure its `origin` remote so the workflow can
fetch `main`, and create the runtime `.env` there. The workflow never transfers or overwrites
`.env`. Ensure the EC2 security group and any fronting proxy permit the required HTTP/HTTPS
traffic. The production Compose overlay publishes Nginx ports 80 and 443, mounts
`nginx/production.conf` and `/etc/letsencrypt`, and runs an HTTPS health check. The workflow
verifies both published port mappings and checks the HTTPS health URL on localhost. It does
not provision or renew certificates, configure DNS, or change AWS security groups; those
remain deployment prerequisites.

The Compose API service uses `IMAGE_TAG` to select the GHCR tag. Local Compose runs may continue
to build from source with `docker compose up --build`; the EC2 deployment sets `IMAGE_TAG` to the
commit SHA and uses `--no-build`.

The laptop deployment requires a repository-restricted macOS runner with the `rag-laptop` label,
online and able to access Docker Desktop. Set the GitHub `development` environment variable
`RAG_DEV_ENV_FILE` to the absolute path of the laptop's local `.env`. The workflow copies that
file into its checkout for Compose and removes the copy when deployment completes. The laptop
uses Compose project name `rag` to reuse its existing named volumes; newer `develop` deployments
cancel older in-progress laptop deployments.

The repository also has a separate manual-only Azure workflow. It uses GitHub OIDC to publish
the commit image to ACR, runs the Azure Container Apps migration job, updates the API/worker,
and checks the HTTPS health endpoint. It does not run on branch pushes and does not provision
Azure resources or move application data. The detailed prerequisites and safe cutover process
are in the [Azure migration guide](AZURE_MIGRATION.md). The EC2 workflow remains active until
an explicit, verified Azure cutover.

## 8. Data flow and processing details

### 8.1 PDF ingestion

The ingestion flow begins in `POST /documents` in `app/main.py`.

The endpoint:

- accepts a multipart file upload
- accepts an optional `semantic_chunking` boolean form field to choose semantic or fixed-size chunking for that upload; if omitted, `CHUNKING_STRATEGY` is used
- accepts an optional `analyze_visuals=true` form field to analyze rendered page images with Gemini
- validates the filename extension
- reads raw content up to the configured upload limit
- queues PDF parsing and embedding in a background worker
- generates a unique `document_id`
- saves the original PDF using the configured local, R2, or Azure Blob storage backend in the worker
- calls `RagService.ingest()` in the worker

The request returns `202 Accepted` with a `job_id` immediately. Poll
`GET /documents/{job_id}` to check for `queued`, `processing`, `completed`, or `failed`. A
completed job includes its `document_id` and chunk count; a failed job has a safe `detail`
message. The client should not wait for ingestion to finish as part of the upload HTTP request.
The current job queue and statuses are in process memory, limited to one running and one queued
upload. A process restart loses job statuses and stops in-flight work.

The PDF validation, extraction, and bounded page rendering logic is implemented in
`app/services/pdf_ingestion.py`.
Extraction rejects documents over `MAX_PDF_PAGES` before iterating pages and stops once
`MAX_EXTRACTED_CHARACTERS` is exceeded. Semantic mode rejects an individual page above
`MAX_SEMANTIC_SENTENCES` before requesting its sentence embeddings; clients can retry that
upload with fixed-size chunking. Ingestion also rejects documents over `MAX_DOCUMENT_CHUNKS`
before requesting final chunk embeddings. Configure these ceilings for the available memory,
Gemini quota, and expected document sizes.

When `analyze_visuals=true`, the worker renders each page within the visual page/dimension
limits, asks Gemini for a concise visual description, and merges it into the page text before
chunking and embedding. Visual generation failures fail the ingestion job rather than silently
indexing an incomplete document.

This is a multimodal evidence slice, not a general research agent. User-provided research PDFs
can be uploaded into a workspace, and opt-in Gemini visual notes are stored as separately
identified evidence spans. The research worker can also acquire permitted HTML/plain-text pages
and provider-designated open-access PDFs. Better structured table/layout extraction, richer
media evidence, research-specific evaluation, and in-place draft editing remain future work.
Keep external actions bounded and evaluate citation coverage and factual support before adding
autonomous actions.

### 8.2 PDF extraction

`extract_pdf(content: bytes)`:

- verifies the file header starts with `%PDF-`
- opens the PDF using `pymupdf`
- rejects password-protected PDFs
- enumerates pages with 1-based page numbers
- extracts text using `page.get_text("text")`
- returns a list of `(page_number, text)` tuples

This is intentionally strict: only structurally readable, non-password-protected PDFs are
accepted. A PDF with no extractable text is accepted only when the upload opts into visual
analysis and Gemini returns searchable page notes.

### 8.3 Chunking

By default, ingestion uses semantic chunking. Text is split into sentences, each sentence is
embedded using the configured Gemini embedding model, and cosine distances between adjacent
sentence embeddings are used to find topic changes. Distances at or above the configured
`SEMANTIC_BREAKPOINT_PERCENTILE` become candidate boundaries. The chunk size remains a hard cap,
and adjacent chunks retain up to `CHUNK_OVERLAP` characters of context.

Set `CHUNKING_STRATEGY=fixed` to use fixed-size chunking by default, or pass
`semantic_chunking=true` or `semantic_chunking=false` as a multipart field to `POST /documents` to
override the default for one upload. Fixed-size chunking divides text into overlapping character
windows. Semantic chunking makes additional sentence-level embedding requests during ingestion, so
its latency and API usage are higher; fixed-size chunks still need embeddings for vector search.
Semantic sentences and final chunks are sent in batches of up to `EMBEDDING_BATCH_SIZE` texts per request.
Embedding calls are spaced according to `EMBEDDING_REQUESTS_PER_MINUTE` (30 requests/minute by
default, leaving room for other Gemini API traffic sharing the same project quota). When Gemini
returns a 429 response, the client honors its retry delay when available and retries up to
`EMBEDDING_RETRY_ATTEMPTS` times. If the quota is still exhausted, the API responds with HTTP 429
rather than a generic 503; check quota reset, project limits, and billing. The in-process limiter
does not coordinate across multiple application instances sharing the same API key.
Gemini requests have a finite `GEMINI_TIMEOUT_MS` timeout (milliseconds), so a stalled provider
call fails the background job instead of holding the ingestion worker indefinitely. The default
is 120 seconds per request; reduce it for faster failure or increase it if the provider regularly
needs more time for a configured batch.

Important behavior:

- `CHUNK_SIZE` must be positive and `CHUNK_OVERLAP` must be non-negative and smaller than it
- semantic boundaries are estimated independently for each PDF page; chunks never cross pages
- the sentence distance threshold is calculated from that page's adjacent-sentence distances
- fixed-size chunk boundaries are computed by stepping over `size - overlap`
- whitespace is trimmed in fixed-size chunks
- each chunk retains page-level context in the later metadata creation step

The chunk metadata includes:

- `id`: deterministic UUID based on document, page, and chunk index
- `document_id`
- `filename`
- `page`
- `chunk_index`
- `text`

This metadata is preserved when the chunks are stored in Milvus.

### 8.4 Embedding and indexing

`RagService.ingest()`:

- calls `build_chunks()` to build chunk dictionaries
- embeds the batch using `self._embed(..., "RETRIEVAL_DOCUMENT")`
- inserts both chunk metadata and vector payloads into Milvus through `MilvusStore.insert()`

`MilvusStore.ensure_collection()` ensures a Milvus collection exists and is loaded.

The collection is configured with:

- string primary field: `id`
- vector field: `vector`
- metric: cosine similarity
- dynamic fields enabled for flexible metadata storage

### 8.5 Retrieval

The retrieval pipeline in `app/services/retrieval.py`:

- tokenizes text with regex-based word matching (case-insensitive)
- builds a BM25 index over all stored chunks
- scores the query against the corpus
- takes the strongest lexical matches as candidate results
- combines dense vector results and lexical results using reciprocal rank fusion
- sorts the fused candidates primarily by BM25 lexical score, using fused order as a tie-breaker, and keeps the final top set

This means BM25 score—not RRF score—is the primary final ordering key in the current
implementation. Treat that as an implementation detail when describing hybrid ranking; a
strict RRF or calibrated weighted ranking can be evaluated as a future improvement.

The `hybrid_search()` function has the following significance:

- `dense_results`: vector search results from Milvus
- `chunks`: all chunks for the corpus
- `candidates`: number of results to consider per retriever
- `top_k`: number of results finally passed to the generation model
- `rrf_k`: RRF constant that controls how aggressively lower ranks are penalized

### 8.6 Answer generation

The answer step in `RagService.answer()` does the following:

- embeds the incoming question using `RETRIEVAL_QUERY`
- performs dense Milvus search
- retrieves all chunks from Milvus
- runs `hybrid_search()` to select relevant excerpts
- if no results match, returns a simple fallback answer
- otherwise builds a prompt with the retrieved JSON snippets
- calls Gemini `generate_content()`
- returns the model answer plus citations

Citation generation is deduplicated by `(document_id, page)` to keep output stable and compact.
The same retrieval pipeline is used by `RagService.stream_answer()`, which calls Gemini's
`generate_content_stream()` method and yields answer text incrementally before yielding citations.

## 9. API contract

### 9.1 `GET /health`

Returns application health status.

Example response:

```json
{
  "status": "ok"
}
```

### 9.2 `POST /documents`

Uploads a PDF file and ingests it into the PDF RAG system.

Request:

- multipart form-data
- field name: `file`
- value: PDF binary

Response model:

```json
{
  "job_id": "<uuid>",
  "document_id": "<uuid>",
  "filename": "example.pdf",
  "status": "queued",
  "chunks": null,
  "detail": null
}
```

The endpoint responds with `202 Accepted`. Poll `GET /documents/{job_id}` for the latest
`queued`, `processing`, `completed`, or `failed` status. On completion, `chunks` contains the
indexed chunk count. On failure, `detail` contains a user-safe explanation.

The job queue is process-local, with one active worker and one queued job; a full queue returns
HTTP 429 and a `Retry-After` header. Status entries are also process-local and are lost on restart.
The client should poll status rather than setting a very long timeout on the upload request.

Behavior:

- rejects non-PDF files
- rejects files above the configured `MAX_UPLOAD_BYTES`
- reports password-protected or malformed PDFs as failed ingestion jobs
- reports text-empty PDFs as failed jobs unless visual analysis is requested and produces notes

### 9.3 `POST /questions`

Asks a question against the already indexed corpus.

Request body:

```json
{
  "question": "What is the main conclusion of this document?"
}
```

Response model:

```json
{
  "answer": "...",
  "citations": [
    {
      "document_id": "<uuid>",
      "filename": "example.pdf",
      "page": 3
    }
  ]
}
```

The question endpoint enforces length constraints in the request model:

- `question` is required
- minimum length: 1
- maximum length: 4000

### 9.4 `POST /questions/stream`

Accepts the same JSON body and optional `document_id` as `POST /questions`, and responds as
Server-Sent Events (`text/event-stream`). Events are emitted in this order:

```text
event: answer_chunk
data: {"text":"partial answer"}

event: citations
data: {"citations":[{"document_id":"...","filename":"example.pdf","page":3}]}
```

If a failure occurs after streaming begins, the endpoint emits an `error` event. Use
`POST /questions` when a standard JSON response and HTTP error status are preferred.

### 9.5 Research Agent and paper APIs

Research endpoints are under `/api/v1/research`; every route other than the unrelated global
health endpoint requires the configured identity provider's access-token authentication in
production. Workspaces and runs are scoped to the verified `sub`, not a caller-supplied owner
ID. Local development uses a fixed local owner when authentication is disabled.

The main sequence is:

1. Create a workspace with `POST /workspaces`.
2. Add a researcher-provided PDF with `POST /workspaces/{id}/sources/pdf`, or discover metadata
   with `POST /workspaces/{id}/discover`.
3. Submit a run with `POST /workspaces/{id}/runs`; use the `Idempotency-Key` header when
   retrying the same submission.
4. Poll `GET /runs/{id}` and `GET /runs/{id}/events?after_event_id=N`; request cancellation
   with `POST /runs/{id}/cancel`.
5. Read the generated draft, review it through `POST /paper-drafts/{id}/review`, then export
   only after approval.

Source discovery uses OpenAlex, Crossref, and arXiv; SearXNG is optional and must be
self-hosted/configured. The worker retrieves scholarly full text only from designated
open-access URLs, and public web fetching enforces SSRF protections and robots policy.
Research evidence has source provenance and page/section/character locators. Dense results use
the separate `RESEARCH_MILVUS_COLLECTION`; lexical search runs over SQL evidence. Synthesis
claims must cite retrieved evidence IDs and a newly generated draft always starts in
`needs_review`.

Read the [Research Agent guide](RESEARCH_AGENT.md) for complete request/response details,
provider behavior, budgets, worker operation, and limitations.

## 10. Data storage and persistence

### 10.1 Original documents

By default, original uploaded PDFs are saved locally to:

```text
data/documents/
```

Set `DOCUMENT_STORAGE_BACKEND=r2` for Cloudflare R2 or `azure_blob` for Azure Blob Storage.
R2 uses its S3-compatible API and bucket-scoped credentials. Azure Blob uses
`AZURE_STORAGE_ACCOUNT_URL`, `AZURE_STORAGE_CONTAINER`, and `AZURE_STORAGE_PREFIX`, with a
connection string or managed identity; production should use the Container App's managed
identity and Blob Data Contributor role. The storage adapter exposes a common `save()` method
for local disk, R2, and Blob. Original PDF storage and vector storage are separate: only the
PDF binary goes to object storage, while chunks and embeddings go to Milvus or Azure AI Search.

Research PDF uploads use the same configured local/R2/Blob adapter, keyed by the research source
UUID. Their extracted page evidence is stored in the research SQL database and their dense
vectors are stored in `RESEARCH_MILVUS_COLLECTION`. Research source objects do not currently
have a download/delete API.

### 10.2 Vector storage

Milvus or Azure AI Search stores the chunk vectors and metadata. This keeps the project
decoupled from application-local in-memory state and supports later scaling toward a managed
retrieval layer.

Research evidence uses a second collection to keep its schema and workspace filters separate
from PDF-Q&A chunks.

The project README explicitly notes that the API does not keep a durable in-memory corpus and that Milvus may still need a separately hosted endpoint in production or serverless deployments.

## 11. Infrastructure and deployment notes

The project includes Docker Compose for an optional local Milvus stack:

- `etcd`
- `minio`
- `milvus`

Compose also runs versioned Alembic migrations before the API. The separate research worker is
available under the `research` profile; the legacy PDF ingestion queue still runs inside the
API process. Set `RESEARCH_DATABASE_URL` to a remote PostgreSQL database for production and
worker scale-out.

This stack is enough for local development and experimentation. When using hosted Zilliz Cloud,
set `MILVUS_URI` to the cluster's public endpoint (including `https://`), `MILVUS_TOKEN` to its
cluster token, and `MILVUS_COLLECTION=rag_chunks_v2`. The application passes the token to the
Milvus SDK for authenticated TLS access; do not include the token in source control. Docker Compose
is not needed for this hosted setup.

The application collection requires a string primary key named `id` and a vector field named
`vector`; chunk metadata (`document_id`, `filename`, `page`, `chunk_index`, and `text`) is stored as
dynamic fields. At first use, the API creates and loads the configured collection. If an existing
collection lacks the required fields, the API reports a clear server-side error and does not alter
that collection. Use a fresh collection name such as `rag_chunks_v2`, restart the API, then upload
the PDFs again. Existing legacy collections are preserved; their stored rows are not automatically
migrated.

Important deployment considerations:

- the service expects the configured Gemini or Azure OpenAI provider at runtime
- the service expects the configured Milvus/Zilliz or Azure AI Search endpoint and valid credentials
- local file storage is not a production-grade durable solution for all workloads; R2 or Azure Blob can be selected for persistent original-file storage
- R2 credentials must be provisioned separately and scoped to the bucket
- the project is designed to support cloud deployment with R2-backed documents and remote Milvus hosting

If `POST /questions` returns 503, inspect the API process or container logs for the recorded
exception traceback. The HTTP response intentionally stays generic. Confirm that
`MILVUS_COLLECTION` names the application-compatible collection, restart the API after changing
environment configuration, and re-upload documents if switching to a new collection.

## 12. Testing strategy

The repository includes tests for the main components, including Azure provider and migration
adapters:

### `tests/test_pdf_ingestion.py`

Validates:

- chunk size and overlap behavior
- blank-text handling
- invalid size/overlap rejection
- metadata preservation for document and page IDs
- upload validation rules
- PDF extraction correctness

### `tests/test_retrieval.py`

Validates:

- RRF promotes items ranked by both retrievers
- BM25 reranking limits the final top-k results
- the hybrid search result count is capped correctly

### `tests/test_api.py`

Validates:

- stable citation schema in the question API
- document upload API successfully stores the original PDF locally
- R2 object key, body, and content type are set correctly
- incomplete R2 credentials are rejected
- the API contract remains stable while dependency injection is mocked

Research-specific tests cover authenticated workspace scoping, discovery persistence and
idempotent evidence, PDF/visual evidence upload, run submission/cancellation/events, worker
pipeline citation validation, lease/job persistence, migration upgrades, safe fetching and
normalization, and review-gated Markdown/DOCX/LaTeX export. Use the
[Research Agent guide](RESEARCH_AGENT.md) for the focused test command.

## 13. Notable implementation decisions

### 13.1 Why hybrid retrieval?

Dense vector search is strong for semantic similarity, but lexical scoring remains important for exact term matching and keyword-heavy PDFs. Using BM25 + vector search together improves robustness when a user asks a fact-heavy question or searches for precise terminology.

### 13.2 Why citations?

The answer endpoint returns page-level citations, which is useful for trust and traceability. It lets the application point users back to the exact source pages that informed the answer.

### 13.3 Why interchangeable document storage?

The storage interface keeps upload handling independent of the storage provider. Local
storage remains convenient for development, while R2 and Azure Blob store originals remotely
without changing PDF parsing or indexing.

## 14. Limitations and current gaps

This is a useful MVP, but it still has several practical gaps:

- The legacy PDF Q&A path has no multi-document collection object beyond separate document IDs
- Legacy PDF ingestion-job state is held in process memory and is lost on restart
- No document download or deletion API
- R2 objects are stored under opaque document/source IDs; no API currently exposes object reads
- Azure infrastructure and adapters are implemented but have not been provisioned or live-tested
- Azure cutover requires a verified Cognito-to-Entra owner-subject mapping and user account transition
- The legacy PDF Q&A path has no durable queue or recovery for indexing jobs
- No PDF metadata indexing beyond textual pages
- No model versioning or A/B evaluation harness
- Nginx rate limits are per-IP and need trusted client-IP handling behind a proxy
- Research workspace sharing/roles are not exposed; current access is owner-only
- Research-specific benchmark coverage for discovery, citation correctness, quality, cost, and
  latency is still needed
- Paper drafts can be approved/rejected and exported but cannot yet be edited/versioned through
  an API
- Public/open-access source acquisition does not replace researcher checks for licensing,
  rights, source coverage, or scientific quality

## 15. Suggested next steps

Potential future enhancements:

1. Provision and validate the Azure foundation, managed identities, and workload quotas in a
   non-production subscription
2. Complete verified Entra user linking and migrate Blob objects, research SQL rows, and
   re-embedded document/research vectors using the [Azure migration guide](AZURE_MIGRATION.md)
3. Pilot and verify API/worker deployment, database recovery, telemetry, and owner isolation
   before explicitly switching production traffic from EC2
4. Add owner-checked document/source download, deletion, and re-indexing operations
5. Improve extraction for tables, references, and multimodal layouts
6. Add an offline research benchmark for discovery, retrieval, citation coverage, unsupported
   claims, worker recovery, cost, and latency
7. Add paper-draft editing/version history and optional workspace collaboration
8. Review rate limits, trusted client-IP handling, and network isolation at the production edge

## 16. Summary

This project contains a working PDF RAG pipeline and an additive evidence-first research
workflow using FastAPI, interchangeable model/vector/storage providers, SQL, and Milvus or
Azure services. It covers PDF Q&A, scholarly source discovery,
bounded durable research runs, page/section-addressable evidence, claim-linked paper drafts,
and review-gated exports.

The codebase is intentionally organized into clear layers to make extension easier, and the current implementation is a strong base for future productionization or expansion into a larger document intelligence platform.

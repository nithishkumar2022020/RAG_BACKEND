# PDF RAG API Project Documentation

## 1. Overview

This project is a FastAPI-based Retrieval-Augmented Generation (RAG) service focused on PDF documents. It allows a user to upload a PDF, extract text page by page, split that text into chunks, embed those chunks with Gemini, store them in Milvus, and then answer natural-language questions grounded in the uploaded document content.

The implementation follows a practical hybrid retrieval pattern:

- Dense retrieval using vector similarity in Milvus
- Lexical retrieval using BM25 over chunk text
- Reciprocal Rank Fusion (RRF) to combine both retrieval streams
- Final answer generation with Gemini using only the retrieved text snippets as source context

This project is a FastAPI backend for PDF-based Q&A with Cognito authentication and
per-user retrieval isolation in production. It can be extended with document lifecycle
management, persistent job tracking, and front-end integrations. For a beginner-oriented
walkthrough and interview question bank, see the [interview guide](INTERVIEW_GUIDE.md).

## 2. Current status

The project is in a working MVP state. The implemented features include:

- PDF upload validation and parsing
- Local storage of uploaded original PDFs
- Text chunking with configurable overlap
- Embedding generation through Gemini
- Milvus-backed vector indexing
- Hybrid search with BM25 + vector ranking
- Answer generation with source citations
- Health endpoint and FastAPI OpenAPI docs
- Cognito access-token verification and per-user document/retrieval isolation
- Test coverage for ingestion, retrieval, and API contracts

For a chronological troubleshooting record—including symptoms, causes, fixes, verification,
and remaining deployment tasks—see the [issues and solutions log](ISSUES_AND_SOLUTIONS.md).
Update that log whenever a newly encountered issue is resolved.

## 3. Architecture at a glance

The system is structured as a layered application:

- API layer: FastAPI endpoints in `app/main.py`
- Core configuration: environment-driven settings in `app/core/config.py`
- Domain/service logic: ingestion and question-answer orchestration in `app/services/`
- Storage adapters: original PDF persistence and vector search storage in `app/stores/`
- Deployment: containerized FastAPI service, with optional local Milvus/etcd/MinIO via Docker Compose

High-level flow:

1. A PDF is uploaded via `POST /documents`
2. The file is checked for extension and size limits
3. The PDF is parsed with PyMuPDF and text is extracted page by page
4. Text is chunked into overlapping segments
5. Each chunk is embedded using Gemini embeddings
6. Chunks and vectors are inserted into Milvus
7. User asks a question through `POST /questions`
8. The question is embedded and searched against Milvus
9. Chunks are reranked using BM25 + vector fusion
10. Gemini generates an answer grounded in the matched excerpts
11. Citations are returned as document and page references

## 4. Repository structure

```text
.
├── app/
│   ├── core/
│   │   ├── auth.py                  # Cognito JWT verification
│   │   └── config.py                # Settings and environment configuration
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

- `GEMINI_API_KEY`: API key for Google GenAI
- `GEMINI_EMBEDDING_MODEL`: embedding model name, default `gemini-embedding-001`
- `GEMINI_GENERATION_MODEL`: generation model, default `gemini-2.5-flash`
- `EMBEDDING_BATCH_SIZE`: texts per embedding request, default `100` (maximum `100`)
- `EMBEDDING_REQUESTS_PER_MINUTE`: client-side request pacing target, default `30` (maximum `99`)
- `EMBEDDING_RETRY_ATTEMPTS`: additional retries for Gemini 429 responses, default `3` (maximum `5`)
- `EMBEDDING_DIMENSION`: embedding vector size, default `768`
- `GEMINI_TIMEOUT_MS`: finite timeout for Gemini API calls in milliseconds, default `120000`
- `MILVUS_URI`: Milvus/Zilliz endpoint; local default is `http://localhost:19530`
- `MILVUS_TOKEN`: Zilliz Cloud cluster token; leave empty for unauthenticated local Milvus
- `MILVUS_COLLECTION`: vector collection name, default `rag_chunks_v2`
- `APP_ENV`: `development` or `production`; Compose requires this to be explicitly set
- `COGNITO_AUTH_ENABLED`: enable Cognito access-token validation; required in production
- `COGNITO_REGION`, `COGNITO_USER_POOL_ID`, `COGNITO_APP_CLIENT_ID`: expected Cognito
  identity provider and app client
- `CORS_ALLOWED_ORIGINS`: explicit browser origins for Flutter Web; wildcard origins are
  rejected
- `CLOUDWATCH_LOGS_ENABLED`: enable direct CloudWatch Logs delivery; defaults to `false`
- `CLOUDWATCH_LOG_REGION`: AWS region containing the pre-created log group; required when
  CloudWatch logging is enabled
- `CLOUDWATCH_LOG_GROUP`: existing log group name, default `/synqra/api`
- `DATA_DIR`: local storage root, default `data`
- `DOCUMENT_STORAGE_BACKEND`: `local` or `r2`, default `local`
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

The environment file is `.env`, copied from `.env.example` during local setup.

## 5.1 Authentication and user-data isolation

When authentication is enabled, `POST /documents`, `GET /documents/{job_id}`,
`POST /questions`, and `POST /questions/stream` require
`Authorization: Bearer <Cognito access token>`. `GET /health` remains unauthenticated for
container health checks.

The backend verifies the JWT signature with the configured Cognito user pool JWKS, the exact
issuer, expiration and issued-at claims, `token_use=access`, and the configured app client ID.
It does not depend on OAuth scopes or a browser redirect flow. Access tokens obtained through
Cognito User Pool APIs can therefore be used if they are issued by this same pool and app
client. The Flutter client must send the **access token**, not an ID token, to both question
endpoints and document upload/status endpoints.

The verified `sub` claim is the only source of the authenticated user ID. Ingestion stores
that owner ID on chunks; vector search, lexical candidate selection, whole-document retrieval,
and ingestion-job status are scoped to it. A supplied `document_id` only narrows the search
within that owner scope and is not an authorization credential. Documents indexed before
owner metadata was added will not appear for authenticated users and should be re-ingested.

Original PDF files in R2 are written by the backend, but there are currently no API endpoints
to read or delete those objects. If such endpoints are added, they must enforce ownership
server-side rather than relying on an opaque document ID.

Authentication bypass is intended only for local development. Production settings reject
disabled or incomplete Cognito configuration, Compose requires `APP_ENV` explicitly, and the
EC2 workflow sets `APP_ENV=production`. Local Nginx exposes HTTP on port 80. The production overlay uses
`nginx/production.conf`, publishes port 443, mounts Let's Encrypt certificate files, redirects
ordinary HTTP traffic to HTTPS, and proxies HTTPS requests to the API. Real-token testing
requires valid provisioned certificates, correct DNS and EC2/network configuration, and
appropriately restricted direct instance ingress; Compose does not provision certificates.

Flutter Web additionally requires `CORS_ALLOWED_ORIGINS` to list its exact HTTPS origin.
Native Android and iOS clients do not use browser CORS. CORS does not replace authentication
or TLS.

### CloudWatch Logs

The application can optionally send structured application events and error logs directly to
CloudWatch Logs. Set `CLOUDWATCH_LOGS_ENABLED=true`, provide `CLOUDWATCH_LOG_REGION`, and
pre-create `CLOUDWATCH_LOG_GROUP`. The handler does not create log groups; use a pre-created
group with the desired retention and encryption settings. On EC2, provide permissions
through an instance profile/role and the AWS SDK credential chain rather than storing access
keys in `.env`. Ensure the container can access the approved credential provider (for an EC2
instance role, verify IMDSv2/container hop-limit configuration). The role needs
`logs:DescribeLogStreams`, `logs:CreateLogStream`, and `logs:PutLogEvents` for the configured
group.

Logs include ingestion stage starts/completions, elapsed time, extracted page/character
counts, chunk counts, embedding batch starts/completions, and Milvus insertion timing. If a
stage or batch has a start event without a corresponding completion event, that is the last
observed point before it blocked or the process stopped. CloudWatch delivery is asynchronous;
continue to retain container stdout/stderr for local diagnostics and fallback.

## 6. Runtime dependencies

The project depends on:

- FastAPI for the REST API
- Uvicorn for ASGI serving
- Boto3 for the Cloudflare R2 S3-compatible API
- Watchtower for batched CloudWatch Logs delivery
- PyMuPDF (`pymupdf`) for PDF parsing
- Google GenAI SDK for Gemini embeddings and answer generation
- Milvus Python client (`pymilvus`) for vector storage and retrieval
- Rank-BM25 for lexical scoring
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

The `.env.example` template uses `MILVUS_URI=http://localhost:19530`. For a hosted Zilliz
endpoint, replace it with the cluster endpoint and set its token. To use the optional local
Milvus stack from the API container, set `MILVUS_URI=http://milvus:19530` in `.env`, then run:

```bash
docker compose --profile local-milvus up --build -d
```

The `local-milvus` profile starts Milvus with its etcd and MinIO dependencies. The containerized
API must use the Compose service hostname `milvus`, rather than `localhost`, to reach it.

For non-containerized development, use `.venv/bin/pip install -e '.[dev]'` and
`.venv/bin/uvicorn app.main:app --reload`. When running the API on the host with local Milvus, use
`MILVUS_URI=http://localhost:19530`.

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

## 8. Data flow and processing details

### 8.1 PDF ingestion

The ingestion flow begins in `POST /documents` in `app/main.py`.

The endpoint:

- accepts a multipart file upload
- accepts an optional `semantic_chunking` boolean form field to choose semantic or fixed-size chunking for that upload; if omitted, `CHUNKING_STRATEGY` is used
- validates the filename extension
- reads raw content up to the configured upload limit
- queues PDF parsing and embedding in a background worker
- generates a unique `document_id`
- saves the original PDF using the configured local or R2 document storage backend in the worker
- calls `RagService.ingest()` in the worker

The request returns `202 Accepted` with a `job_id` immediately. Poll
`GET /documents/{job_id}` to check for `queued`, `processing`, `completed`, or `failed`. A
completed job includes its `document_id` and chunk count; a failed job has a safe `detail`
message. The client should not wait for ingestion to finish as part of the upload HTTP request.
The current job queue and statuses are in process memory, limited to one running and one queued
upload. A process restart loses job statuses and stops in-flight work.

The PDF validation and extraction logic is implemented in `app/services/pdf_ingestion.py`.
Extraction rejects documents over `MAX_PDF_PAGES` before iterating pages and stops once
`MAX_EXTRACTED_CHARACTERS` is exceeded. Semantic mode rejects an individual page above
`MAX_SEMANTIC_SENTENCES` before requesting its sentence embeddings; clients can retry that
upload with fixed-size chunking. Ingestion also rejects documents over `MAX_DOCUMENT_CHUNKS`
before requesting final chunk embeddings. Configure these ceilings for the available memory,
Gemini quota, and expected document sizes.

### 8.2 PDF extraction

`extract_pdf(content: bytes)`:

- verifies the file header starts with `%PDF-`
- opens the PDF using `pymupdf`
- rejects password-protected PDFs
- enumerates pages with 1-based page numbers
- extracts text using `page.get_text("text")`
- returns a list of `(page_number, text)` tuples

This is intentionally strict: only readable, non-password-protected PDFs are accepted.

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
- reports password-protected, malformed, or text-empty PDFs as failed ingestion jobs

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

## 10. Data storage and persistence

### 10.1 Original documents

By default, original uploaded PDFs are saved locally to:

```text
data/documents/
```

Set `DOCUMENT_STORAGE_BACKEND=r2` to save original PDFs to Cloudflare R2 through its S3-compatible API. Configure `R2_ACCOUNT_ID`, `R2_BUCKET`, `R2_ACCESS_KEY_ID`, and `R2_SECRET_ACCESS_KEY`; `R2_PREFIX` optionally sets the object-key prefix and defaults to `documents`. An upload with document ID `abc123` is stored under `documents/abc123.pdf` by default. The R2 client uses the account endpoint, `auto` region, and AWS Signature Version 4. Use a bucket-scoped R2 API token and keep its secret out of source control.

The storage adapter exposes the same `save()` interface for local and R2 backends. Selecting R2 with incomplete configuration fails the upload explicitly. Original PDF storage and vector storage are separate: only the PDF binary goes to R2, while chunks and embeddings continue to be stored in Milvus.

### 10.2 Vector storage

Milvus stores the chunk vectors and metadata. This keeps the project decoupled from application-local in-memory state and supports later scaling toward an externally managed retrieval layer.

The project README explicitly notes that the API does not keep a durable in-memory corpus and that Milvus may still need a separately hosted endpoint in production or serverless deployments.

## 11. Infrastructure and deployment notes

The project includes Docker Compose for an optional local Milvus stack:

- `etcd`
- `minio`
- `milvus`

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

- the service expects a valid Gemini API key at runtime
- the service expects a reachable Milvus/Zilliz endpoint and valid credentials when authentication is enabled
- local file storage is not a production-grade durable solution for all workloads; R2 can be selected for persistent original-file storage
- R2 credentials must be provisioned separately and scoped to the bucket
- the project is designed to support cloud deployment with R2-backed documents and remote Milvus hosting

If `POST /questions` returns 503, inspect the API process or container logs for the recorded
exception traceback. The HTTP response intentionally stays generic. Confirm that
`MILVUS_COLLECTION` names the application-compatible collection, restart the API after changing
environment configuration, and re-upload documents if switching to a new collection.

## 12. Testing strategy

The repository includes tests for the main components:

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

## 13. Notable implementation decisions

### 13.1 Why hybrid retrieval?

Dense vector search is strong for semantic similarity, but lexical scoring remains important for exact term matching and keyword-heavy PDFs. Using BM25 + vector search together improves robustness when a user asks a fact-heavy question or searches for precise terminology.

### 13.2 Why citations?

The answer endpoint returns page-level citations, which is useful for trust and traceability. It lets the application point users back to the exact source pages that informed the answer.

### 13.3 Why interchangeable document storage?

The storage interface keeps upload handling independent of the storage provider. Local storage remains convenient for development, while the R2 adapter stores originals remotely without changing PDF parsing or indexing.

## 14. Limitations and current gaps

This is a useful MVP, but it still has several practical gaps:

- No multi-document collection awareness beyond storing separate document IDs
- Ingestion-job state is held in process memory and is lost on restart
- No document download or deletion API
- R2 objects do not yet have a user-scoped key namespace; no API currently exposes object reads
- No background job queue for heavy indexing tasks
- No PDF metadata indexing beyond textual pages
- No durable background queue or automatic recovery for jobs interrupted by process restart
- No model versioning or A/B evaluation harness
- Nginx rate limits are per-IP and need trusted client-IP handling behind a proxy

## 15. Suggested next steps

Potential future enhancements:

1. Complete frontend Cognito migration and verify access-token use against the configured app client
2. Terminate TLS for the API, use an HTTPS endpoint, and restrict direct EC2 ingress
3. Add persistent document ownership and ingestion-job records
4. Add owner-checked document deletion, re-indexing, and R2 object lifecycle operations
5. Improve chunking strategies for tables, headers, and references
6. Add durable job recovery and incremental ingestion for workloads beyond configured PDF limits
7. Review rate limits and trusted client-IP handling at the production proxy
8. Add evaluation tests for answer quality and citation correctness

## 16. Summary

This project is a complete, working MVP for a PDF RAG pipeline using FastAPI, Gemini, and Milvus. It covers the central workflow of ingesting PDFs, transforming them into searchable chunks, retrieving relevant excerpts, and generating grounded question answers with citations.

The codebase is intentionally organized into clear layers to make extension easier, and the current implementation is a strong base for future productionization or expansion into a larger document intelligence platform.

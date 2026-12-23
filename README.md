# PDF RAG Backend

A learning-friendly introduction to this repository: a FastAPI service that ingests PDFs,
indexes their text, and answers questions with page-level citations.

> **Start here if you are new to the project.** Read this overview, run one upload and one
> question, then use the [project guide](docs/PROJECT_DOCUMENTATION.md) and
> [interview guide](docs/INTERVIEW_GUIDE.md) to understand the implementation in depth.

## What this project does

The service uses **Retrieval-Augmented Generation (RAG)**:

1. A client uploads a PDF.
2. The backend extracts text and keeps its page numbers.
3. It splits the text into smaller passages called **chunks**.
4. Gemini turns chunks into numeric **embeddings**.
5. Milvus stores those vectors with document/page metadata.
6. For a question, the backend finds relevant chunks using both vector similarity and BM25
   keyword ranking.
7. Gemini writes an answer from those excerpts; the API returns document/page citations.

The important distinction is that the language model does **not** search the PDF itself.
The application retrieves the context first and then sends that context to the model.

## Architecture at a glance

```text
Client (for example, Flutter)
        |
        | HTTP: multipart PDF / JSON question / optional SSE response
        v
Nginx reverse proxy (port 80 locally; production Compose also configures port 443)
        |
        v
FastAPI: app/main.py
  | upload + background job         | question + streaming question
  v                                  v
PDF extraction/chunking             RagService
  |                                  | query embedding
  | Gemini embeddings                | Milvus dense search
  v                                  | BM25 lexical search
Milvus/Zilliz <----------------------+ rank fusion and context selection
  ^                                  |
  | chunk vectors + metadata         | prompt with retrieved excerpts
  +---------- Gemini embeddings      v
                                  Gemini answer + citations

Original PDF bytes are stored separately: local volume, Cloudflare R2, or Azure Blob Storage.

The repository also contains an additive research-agent API and a separate database-backed
worker. It discovers scholarly sources, accepts researcher-provided PDFs, fetches permitted
open-access/public text, stores located evidence, creates citation-checked drafts, and requires
researcher approval before export. It does not replace the PDF Q&A flow above.
```

### Main code areas

| Area | File(s) | Responsibility |
|---|---|---|
| HTTP API and job state | [`app/main.py`](app/main.py) | Routes, request validation, upload queue, job polling, HTTP errors |
| Configuration | [`app/core/config.py`](app/core/config.py) | Environment variables, defaults, and production validation |
| Cognito and Entra verification | [`app/core/auth.py`](app/core/auth.py) | JWT signature, issuer, tenant, audience, and verified user identity |
| Ingestion and RAG orchestration | [`app/services/rag.py`](app/services/rag.py) | Embeddings, chunking orchestration, retrieval, generation, streaming |
| PDF processing | [`app/services/pdf_ingestion.py`](app/services/pdf_ingestion.py) | PDF validation, page text extraction, fixed and semantic chunking |
| Text retrieval | [`app/services/retrieval.py`](app/services/retrieval.py) | BM25, reciprocal-rank fusion, and final result selection |
| Vector storage | [`app/stores/milvus.py`](app/stores/milvus.py) | Milvus collection setup, insert, vector search, metadata filters |
| Original-file storage | [`app/stores/document_storage.py`](app/stores/document_storage.py) | Local disk, R2, and Azure Blob adapters |
| Research API, worker, and pipeline | [`app/research/`](app/research/) | Owner-scoped workspaces, scholarly discovery, safe acquisition, lexical+dense retrieval, leased runs, cited synthesis, review, and export |
| Proxy | [`nginx/`](nginx/) | HTTP routing, upload limit, SSE behavior; production TLS config |
| Evaluation | [`app/evaluation/`](app/evaluation/) and [`evaluation/`](evaluation/) | Offline/live RAG and offline research-retrieval measurements |

This repository is the **backend**. The Flutter directory under `app/development/` is a
generated starter/template, not the separate SYNQRA frontend implementation.

## Run it locally

### Requirements

- Python 3.11 or newer (the CI workflow uses Python 3.12)
- Docker Engine/Desktop with the Docker Compose plugin, or a local Python environment
- A Gemini API key for real embedding and answer generation
- Either a reachable Milvus/Zilliz collection or the optional local Milvus Compose profile

### Option A: API + local Milvus

```sh
cp .env.example .env
```

Edit `.env`:

```dotenv
APP_ENV=development
GEMINI_API_KEY=your-key
MILVUS_URI=http://milvus:19530
MILVUS_TOKEN=
```

Then start the API, Nginx, and local Milvus/etcd/MinIO:

```sh
docker compose --profile local-milvus --profile research up --build -d
docker compose ps
curl http://localhost/health
```

The API is behind Nginx at `http://localhost`. The FastAPI container's port 8000 is not
published to the host. Milvus is available inside the Compose network as `milvus:19530`.
The local Milvus profile publishes ports for development; do not expose those database ports
publicly in a production deployment.

Compose runs versioned Alembic migrations before starting the API. Local research persistence
uses SQLite by default at `data/research.db`, shared between the API and the optional single
research worker under `/app/data`. Production requires a remote PostgreSQL
`RESEARCH_DATABASE_URL`; SQLite is not suitable for multi-worker scale-out. The separate
research worker is enabled with the `research` Compose profile, while the original PDF Q&A
upload queue remains in-process and in-memory.

The worker requires the Gemini key, reachable Milvus, and network access to public scholarly
providers. Optional web discovery uses a self-hosted SearXNG instance configured with
`RESEARCH_WEB_SEARCH_URL`. For research API, migration, and worker details, see the
[Research Agent guide](docs/RESEARCH_AGENT.md).

### Option B: use a hosted Milvus/Zilliz endpoint

Set `MILVUS_URI` to the provider's HTTPS endpoint and `MILVUS_TOKEN` to its token in `.env`.
Then start the regular stack:

```sh
docker compose up --build -d
```

Do not use `localhost` as the Milvus host from inside the API container: container-local
`localhost` means the API container itself.

### Upload and ask a question

Upload returns quickly with a job ID because PDF extraction and indexing happen in a worker:

```sh
curl -sS -F 'file=@./example.pdf' http://localhost/documents
```

Copy the returned `job_id` and poll it until `completed` or `failed`:

```sh
curl -sS http://localhost/documents/JOB_ID
```

To include charts, tables, diagrams, and scanned page content in retrieval, opt in to
Gemini-based visual analysis during upload:

```sh
curl -sS -F 'file=@./research-paper.pdf' -F 'analyze_visuals=true' \
  http://localhost/documents
```

Visual analysis renders each PDF page and makes one Gemini generation request per page, so it
adds latency and API cost. It is limited to 30 pages per upload by default; configure
`MAX_VISUAL_ANALYSIS_PAGES` and `VISUAL_ANALYSIS_MAX_IMAGE_DIMENSION` in `.env`. Without the
flag, ingestion remains text-only. This is visual description/OCR-like assistance, not a
dedicated OCR engine.

Ask a question, optionally constrained to that upload's `document_id`:

```sh
curl -sS -H 'Content-Type: application/json' \
  -d '{"question":"What is the main conclusion?","document_id":"DOCUMENT_ID"}' \
  http://localhost/questions
```

For production, authenticated requests must include a bearer **access token** issued by the
configured identity provider (Entra ID for the Azure target):

```sh
curl -H "Authorization: Bearer ACCESS_TOKEN" ...
```

Do not send real tokens through the HTTP-only local endpoint. Production uses HTTPS.

### Stop and inspect

```sh
docker compose logs -f api nginx
docker compose down
```

`docker compose down` keeps named volumes unless `--volumes` is requested. Do not remove
volumes if they contain data you need.

## API summary

| Endpoint | Purpose | Typical result |
|---|---|---|
| `GET /health` | Container/process health check | `200 {"status":"ok"}` |
| `POST /documents` | Submit a PDF multipart upload | `202` with `job_id` and `document_id` |
| `GET /documents/{job_id}` | Poll ingestion status | `queued`, `processing`, `completed`, or `failed` |
| `POST /questions` | Ask and receive one JSON answer | Answer and page citations |
| `POST /questions/stream` | Ask and stream Server-Sent Events | Answer chunks, then citations |
| `POST /api/v1/research/workspaces` | Create an owner-scoped research workspace | Workspace ID |
| `POST /api/v1/research/workspaces/{id}/discover` | Search scholarly/web providers | Sources, abstracts, and provider errors |
| `POST /api/v1/research/workspaces/{id}/sources/pdf` | Add a researcher-provided PDF | Source metadata and page-addressable evidence |
| `POST /api/v1/research/workspaces/{id}/runs` | Queue a bounded research run | Run ID; use `Idempotency-Key` for safe retries |
| `GET /api/v1/research/runs/{id}/events` | Poll durable run progress | Ordered lifecycle events |
| `GET /api/v1/research/paper-drafts/{id}` | Read the generated literature-review draft | Claims with evidence IDs |
| `POST /api/v1/research/paper-drafts/{id}/review` | Approve or reject a draft | Updated review status |
| `GET /api/v1/research/paper-drafts/{id}/export` | Export an approved draft | Markdown, DOCX, or LaTeX |

The question body accepts `question` plus optional `document_id` or `document_ids`. A document
ID narrows the search; it is **not** an authorization token. When authentication is enabled,
the backend filters by the verified identity provider's subject.

The research workflow also has a deterministic, network-free lexical retrieval benchmark using
fictional evidence. Run it with `python -m app.evaluation.research_runner`; its current scope
and limitations are documented in the [Research Agent guide](docs/RESEARCH_AGENT.md).

## Important design decisions—and limitations

- **Hybrid retrieval:** vector search handles semantic paraphrases; BM25 helps exact names,
  dates, and terms. The current final ranking implementation uses BM25 score first and the
  RRF order as a tie-breaker, so it is worth understanding that detail rather than claiming
  RRF is the sole final ranking score.
- **Chunking:** semantic chunking can improve topic boundaries but adds sentence-level
  embedding requests. Fixed-size chunking is cheaper and can be selected per upload.
- **PDF support:** native text extraction is used by default. Opt-in Gemini visual analysis
  can describe figures and read some scanned page text, but it is not a dedicated OCR engine.
- **PDF ingestion jobs:** one in-process worker and one queued upload are supported. PDF job
  state is held in memory and is lost on restart. Research runs use separate SQL-backed jobs,
  leases, and a worker process.
- **Research acquisition:** OpenAlex, Crossref, and arXiv provide scholarly metadata; a
  configured SearXNG instance is optional. Scholarly full text is fetched only from an
  open-access URL, and public-page fetching enforces robots policy and SSRF controls.
- **Research review:** the worker validates citations against retrieved evidence IDs and saves
  drafts as `needs_review`; only an explicit researcher approval enables export. Model output
  still requires human review before publication.
- **Storage:** PDF originals and vectors live in different systems. Azure Blob (or the
  transition R2 backend) stores originals; Azure AI Search (or transition Milvus) stores chunk
  text, metadata, and vectors. There are no download/delete endpoints.
- **Large documents:** limits bound pages, extracted characters, semantic sentences per page,
  and chunks. Gemini requests have a finite timeout. Limits are configurable in `.env`.
- **Security:** Authentication is disabled by default for local development. Production
  configuration requires Cognito or Entra settings. Entra migration requires a verified
  Cognito-subject-to-Entra-subject map to preserve ownership; never match users by email alone.
- **Cloud migration:** Azure adapters, a Bicep template, safe dry-run-first data migration
  commands, and a manually dispatched deployment workflow are in progress. The existing
  `main` workflow still deploys to EC2; no Azure provisioning or production data transfer has
  been performed. See the [Azure migration guide](docs/AZURE_MIGRATION.md).
- **Evaluation:** the offline fixture set is small and fictional. Its scores are regression
  signals, not proof of production answer quality.

The [interview guide](docs/INTERVIEW_GUIDE.md) explains the pipeline, code paths, trade-offs,
common failure cases, and likely technical interview questions with answers. The
[project guide](docs/PROJECT_DOCUMENTATION.md) is the detailed operational/API reference.
The [Research Agent guide](docs/RESEARCH_AGENT.md) documents its provider, workspace, worker,
evidence, approval, and export flow.

## Direction: an evidence-first research helper

The visual-analysis upload supports opt-in figure/chart notes. The additive research workflow
now exposes workspaces, scholarly discovery, PDF sources, located evidence, bounded runs,
durable progress/cancellation, citation-checked synthesis, and review-gated Markdown/DOCX/LaTeX
exports. It is a fixed bounded workflow—not an unrestricted autonomous agent. Research-specific
quality evaluation and in-place draft editing remain future work.

## Test, lint, evaluate

Install development dependencies:

```sh
python -m pip install -e '.[dev]'
```

Then run:

```sh
pytest
ruff check app tests
python -m app.evaluation --mode offline
```

Offline evaluation makes no Gemini/Milvus calls. Live evaluation is opt-in and uses provider
quota plus a temporary Milvus collection:

```sh
python -m app.evaluation --mode live
```

Read [docs/EVALUATION.md](docs/EVALUATION.md) before live evaluation.

## Documentation and deployment overview

- [Project guide](docs/PROJECT_DOCUMENTATION.md): setup, configuration, API, ingestion,
  retrieval, authentication, deployment, and testing.
- [Interview guide](docs/INTERVIEW_GUIDE.md): learn the whole project and prepare to explain it.
- [Learning roadmap](docs/LEARNING_ROADMAP.md): concepts to study in a suggested order.
- [Evaluation guide](docs/EVALUATION.md): dataset, metrics, and offline/live modes.
- [Research Agent guide](docs/RESEARCH_AGENT.md): API, acquisition, worker, evidence, citations,
  approval, and export.
- [Azure migration guide](docs/AZURE_MIGRATION.md): target architecture, infrastructure,
  guarded data migration, Entra ownership mapping, deployment, and cutover checks.
- [Issues and solutions](docs/ISSUES_AND_SOLUTIONS.md): incidents, fixes, and remaining work.

The MkDocs site can be previewed locally:

```sh
python -m pip install -e '.[docs]'
python -m mkdocs serve
```

CI checks Python code and offline evaluation on pushes and pull requests to `main` and
`develop`. A push to `main` currently builds a SHA-tagged API image in GHCR and deploys it to
EC2 using the production Compose configuration. The separate Azure workflow is manual-only:
it publishes a SHA-tagged image to ACR, runs database migrations, updates Container Apps, and
checks API health. A push to `develop` deploys to the configured laptop runner and publishes
the docs site. Azure provisioning, migration, and traffic cutover are not automatic.

## License and dependencies

PyMuPDF is AGPL-3.0 or commercially licensed. Review its terms before distributing a
closed-source derivative.

# SYNQRA PDF RAG Backend: Learning and Interview Guide

This guide explains the backend as it is implemented in this repository. It is intentionally
honest about limitations: distinguish what exists today from what would be a sensible next
step. Use the root `README.md` to start the service and try the API, and the
[project documentation](PROJECT_DOCUMENTATION.md) for the full configuration and operations
reference. The [Azure migration guide](AZURE_MIGRATION.md) explains the target, migration
safeguards, and cutover constraints.

## 1. A clear project introduction

### 30-second version

> SYNQRA is a FastAPI backend for asking questions about PDF documents. It extracts text with
> PyMuPDF, splits it into page-aware chunks, embeds those chunks with Gemini, and stores the
> vectors and metadata in Milvus. At question time it combines vector similarity with BM25
> keyword retrieval, selects relevant context, and asks Gemini to answer with page citations.
> Azure OpenAI, AI Search, Blob, Entra ID, and Monitor adapters are also implemented, but Azure
> has not been provisioned or cut over. The current `main` deployment still targets EC2.
> Production Entra cutover needs verified Cognito-to-Entra owner mapping.

### 2-minute version

Explain the system in this order:

1. **Input:** a client sends a PDF to `POST /documents`.
2. **Ingestion:** the API validates file type/size, accepts a bounded background job, extracts
   each page's text, splits text into chunks, requests embeddings, stores original bytes in
   local/R2/Azure Blob storage, and inserts vectors plus metadata into Milvus or Azure AI Search.
3. **Question:** the client calls `POST /questions` or `/questions/stream`.
4. **Retrieval:** the backend embeds the question, searches the configured vector store, runs BM25 over eligible
   stored chunks, merges candidate ranks, and selects context.
5. **Generation:** Gemini or Azure OpenAI gets the question and retrieved excerpts, and returns a grounded
   answer. The API returns page citations or streams the answer before the citation event.
6. **Access control:** in production, Cognito or Entra JWT verification establishes identity
   from the token's verified `sub`. User-scoped retrieval and job status use that identity rather than
   trusting a user ID in the request.

### Explain it in one sentence

> It turns a PDF into searchable, user-scoped passages and uses retrieval to give a language
> model relevant evidence before it answers.

Avoid saying the model “learns” or “trains on” each PDF. The project indexes document content;
it does not fine-tune Gemini.

## 2. RAG concepts in plain language

| Term | Meaning here |
|---|---|
| **RAG** | Retrieve relevant source passages first, then give those passages to a generative model as context. |
| **Chunk** | A manageable text passage from a PDF page, with its document ID and page number retained. |
| **Embedding** | A vector representing text meaning; similar meanings tend to have vectors near each other. |
| **Vector database** | Milvus or Azure AI Search stores chunk vectors and metadata and retrieves nearby vectors for a question vector. |
| **Dense retrieval** | Similarity search over embeddings. Helpful for paraphrase and conceptual matches. |
| **BM25** | A lexical ranking function based on query/document term matching and term frequency. Helpful for exact names, codes, and phrases. |
| **Hybrid retrieval** | Use dense and lexical retrieval together to cover different kinds of queries. |
| **RRF** | Reciprocal Rank Fusion combines result ranks without requiring raw vector and BM25 scores to share a scale. |
| **Citation** | A reference to the source document and page represented by retrieved context; it is not an independent proof that the answer is correct. |
| **SSE** | Server-Sent Events, a one-way HTTP stream used to deliver generated answer pieces and final citation data. |

Why RAG instead of sending a whole PDF to a model? It narrows the prompt to relevant
evidence, controls context and token use, supports larger documents than one prompt can
comfortably contain, and makes source references possible. It does not guarantee factual
answers: retrieval can miss evidence, and a model can still misinterpret what it receives.

### Research Agent and paper maker: implemented path and boundaries

The research workflow is a separate, additive API and worker, not a rewrite of the PDF Q&A
pipeline. `app/research/models.py` defines owner-scoped workspaces, sources, provenance,
page/section-addressed evidence, bounded runs, claims, and paper drafts. `store.py` persists
them through SQLAlchemy; Alembic owns schema evolution. The API lives in `routes.py`, and
`worker.py` claims durable jobs with PostgreSQL leases and renews them while `runner.py` works.

The pipeline is intentionally bounded and fixed:

1. OpenAlex, Crossref, and arXiv discover scholarly metadata; an operator may add a
   self-hosted SearXNG instance. Search snippets are metadata only.
2. The researcher can also upload a PDF directly to a workspace. Native text is extracted
   with page locators; optional Gemini visual analysis is tagged separately.
3. The worker fetches scholarly full text only from designated open-access URLs. Public web
   fetching validates DNS/IPs, pins connections, revalidates redirects, checks robots policy,
   and enforces byte, time, concurrency, and pacing limits.
4. Evidence is stored in SQL. Workspace-scoped lexical search and a separate Milvus research
   collection provide candidates; reciprocal-rank fusion combines the rankings.
5. Gemini drafts findings from retrieved evidence. The backend rejects evidence IDs not
   included in the context, validates claim links, and saves the paper in `needs_review`.
6. The researcher explicitly approves or rejects the draft. Only approved drafts can be
   rendered as Markdown, DOCX, or LaTeX.

The legacy `/documents` upload queue remains in process memory; research runs do not use it.
Research migrations are versioned and must run before the API/worker. Production scale-out
needs shared remote PostgreSQL for leases plus a shared Milvus endpoint. The local SQLite
configuration is suitable for a single local worker. This is not an open-ended agent loop, a
guarantee of scientific validity, or an autonomous publication system.

#### Interview questions for the research workflow

**Why have a separate research worker instead of doing everything in the API request?**

Provider calls, PDF extraction, embedding, and synthesis can outlast an HTTP timeout. The API
commits a run/job and returns `202`; a separate worker claims it under a database lease,
records progress events, renews its lease, and can be restarted or scaled independently.

**How does a client safely retry run submission?**

It sends an `Idempotency-Key`. The database makes that key unique per owner. Repeating the key
with the same request returns the existing run; reusing it with a different payload returns
`409 Conflict`. The worker queue row and run event are committed with the run.

**What happens if a worker crashes or the user cancels?**

The job has an expiring lease. Another worker can claim it after expiry; the attempt count
bounds retries. The worker renews the lease during long operations and checks a durable cancel
flag between stages. Queued runs can be cancelled immediately; active runs stop at their next
cooperative cancellation check.

**How are source rights and prompt injection handled?**

Scholarly full text is fetched only from provider-designated open-access links; web pages are
subject to robots policy and strict SSRF controls. Search snippets do not count as evidence.
Fetched content and metadata are untrusted data in the synthesis prompt, never instructions.
These controls do not replace researcher review of licenses or scientific quality.

**How can the paper maker prevent fabricated citations?**

Evidence IDs come from persisted spans and only selected spans are sent to Gemini. The
response's IDs are checked against that exact context, claim/evidence references are checked
again by the repository, and the draft starts in `needs_review`. Export is a separate,
owner-scoped operation gated on approval. This controls citation identity, not whether the
model's prose accurately interprets its sources.

**Why keep the old PDF RAG and research Milvus collections separate?**

The original collection stores PDF-Q&A chunks with document/page fields and uses its existing
retrieval behavior. Research evidence has source IDs, workspace isolation, richer locators,
and a different lifecycle. A separate collection avoids silently changing the legacy schema
or mixing the two authorization/filtering models.

## 3. Follow the code through one request

### Upload and ingestion

1. `app/main.py` validates the request and creates a job/document ID.
2. `app/services/pdf_ingestion.py` checks PDF properties, extracts page text, and applies
   configured page, text, sentence, and chunk limits.
3. If the upload opted into visual analysis, PyMuPDF renders each bounded page and Gemini
   generates concise descriptions/visible text. Those notes are joined to the page's extracted
   text before chunking, so the normal embedding and retrieval path can find them.
4. The selected chunking strategy makes page-aware chunks:
   - **Fixed:** splits text according to configured size/overlap. It is generally less
     expensive and predictable.
   - **Semantic:** splits page text into sentences, embeds sentences, and uses distances
     between adjacent sentence embeddings to choose boundaries. It then embeds the final
     chunks for indexing. That second pass is an important cost/latency trade-off.
5. `app/services/rag.py` paces embedding batches and handles retryable rate limits.
6. The configured vector-store adapter inserts chunk vectors and searchable metadata.
7. `app/stores/document_storage.py` saves the original PDF to local disk, R2, or Azure Blob.
8. `GET /documents/{job_id}` reads the job state and reports `queued`, `processing`,
   `completed`, or `failed`.

The route returns `202 Accepted` rather than keeping the upload connection open for all
embedding work. The current executor has one worker and bounded queue capacity. Job records
are in memory, not persisted in a database.

### Question answering

1. `app/main.py` validates the question and obtains the verified principal, if authentication
   is enabled.
2. `app/services/rag.py` embeds the query and asks the configured vector store for dense candidates.
3. The service builds/uses the eligible text corpus and obtains BM25 lexical candidates.
4. `app/services/retrieval.py` fuses ranked candidates and chooses top context.
5. The prompt includes retrieved passages and page/document information. Gemini or Azure OpenAI generates an
   answer with a source-grounding instruction.
6. `citations_for` creates deduplicated document/page citations from the retrieved material.
7. The JSON endpoint returns the answer and citations together. The streaming endpoint emits
   answer data and then citation data as SSE events.

### Important ranking implementation detail

The current retrieval implementation does not use RRF as the only final ranking signal. It
combines candidate lists with RRF, then sorts the combined results with BM25 lexical score as
the primary key and RRF order as a tie-breaker. Therefore lexical scoring can dominate final
ordering, and a dense-only result with no BM25 score can rank behind lexical matches. In an
interview, describe the code as it is, then note that tuning a genuinely balanced hybrid
ranking is a reasonable improvement to evaluate.

### Whole-document questions

The service has a heuristic path for some whole-document-style questions. It recognizes
summary/whole-document wording and can retrieve document content when a specific document
scope is available. If the combined context is too large, it falls back to selected chunks.
This is a heuristic, not a separate document-summary index or a general guarantee that every
summary question sees every page.

## 4. Architecture and responsibilities

```text
HTTP client
    |
    v
Nginx: port mapping, TLS in production, proxy/SSE handling
    |
    v
FastAPI (app/main.py)
    |                         \
    | upload                   \ question
    v                           v
PDF extraction/chunking       RAG service
    |                           |             \
    v                           v              v
Gemini embeddings             Milvus          BM25 corpus
    |                           \              /
    +------> vector insert       \-- ranking -/
    |                                           |
    +------> local disk, R2, or Azure Blob      v
                                     Gemini or Azure OpenAI
                                                  |
                                                  v
                                      answer + page citations
```

### Files worth knowing before an interview

| File | What to look for |
|---|---|
| `app/main.py` | Routes, job lifecycle, queue bounds, auth dependency, status/error mapping |
| `app/core/config.py` | Settings defaults, environment parsing, production guards |
| `app/core/auth.py` | Cognito/Entra JWKS/JWT verification and principal construction |
| `app/services/pdf_ingestion.py` | PDF parsing, per-page text, limits, fixed/semantic chunk boundaries |
| `app/services/rag.py` | Embedding calls, batching, retries/pacing, retrieval and generation flow |
| `app/services/retrieval.py` | BM25 and RRF mechanics |
| `app/stores/milvus.py` | Collection schema, vector search, owner/document filters |
| `app/stores/document_storage.py` | Local/R2/Azure Blob original-file adapters |
| `app/stores/azure_search.py` | Azure AI Search document and research vector adapters |
| `app/services/azure_openai.py` | Azure OpenAI model interface adapter |
| `app/core/azure_monitor.py` | Azure Monitor/OpenTelemetry setup |
| `app/operations/` | Dry-run-first data copy and re-embedding tools |
| `infra/azure/main.bicep` | Azure service foundation; not yet deployed |
| `app/research/models.py` | Research-domain contracts and bounded run/paper-draft types |
| `app/research/validation.py` | Claim/evidence and workspace-scope validation |
| `app/research/store.py` | SQL persistence for research workspaces, evidence, runs, leases, and drafts |
| `docker-compose.yml` | Local/default services and optional local Milvus profile |
| `docker-compose.prod.yml` | Production Nginx ports, TLS mounts, health check |
| `nginx/production.conf` | HTTP challenge/redirect and HTTPS reverse-proxy behavior |
| `.github/workflows/ci.yml` | Tests, image publication, documentation, deployment orchestration |
| `tests/` | Unit/API tests and mocked integration boundaries |

## 5. API behavior and examples

| Request | Purpose | Notes |
|---|---|---|
| `GET /health` | Container health check | A process health response; does not prove model or vector services are reachable. |
| `POST /documents` | Submit a PDF | Multipart file; returns `202` with IDs and initial status. |
| `GET /documents/{job_id}` | Get ingestion status | Status is currently in memory; owner mismatch appears as not found. |
| `POST /questions` | Return one answer | JSON body has `question` and optional document scope. |
| `POST /questions/stream` | Stream an answer | SSE response; Nginx disables proxy buffering for this path. |

Question example:

```json
{
  "question": "What risks does the report identify?",
  "document_id": "the-document-id"
}
```

`document_id` and `document_ids` select scope; they do not prove ownership. The authenticated
principal determines which owner records are eligible.

Common failure behavior:

- Invalid request or PDF: FastAPI validation/HTTP error.
- Upload queue full: `429` with a `Retry-After` header. If the executor itself cannot accept
  the task, the API returns `503` rather than pretending the job was accepted.
- Job processing failure: job status becomes `failed` with an error indication.
- Gemini quota exhaustion during question answering: `429`.
- Other question pipeline/provider failures: logged exception and `503`.
- Unknown or another user's job: `404`, avoiding disclosure of whether another user's job
  exists.

## 6. Authentication, authorization, and privacy

### How the configured identity provider is used

The backend accepts **access tokens**, not ID tokens. Cognito validation checks its signing
key/signature, issuer, expiry, `token_use=access`, and configured app-client ID. Entra
validation checks its signing key/signature, tenant issuer, tenant ID, expiry, and configured
API audience. Both derive the user identity from the verified `sub` claim. Login and password
management are handled by the identity provider and frontend, not by this API.

### Where user scoping matters

The verified `sub` is passed to user-specific operations, including vector search, lexical
retrieval corpus selection, whole-document retrieval, and ingestion job status checks.
Request-supplied document IDs are additional filters, not identity. A request cannot choose
another user's principal by sending a different user ID.

### Local development caveat

Authentication is disabled by default for local development. Production settings are
validated so this bypass cannot simply be carried into production unnoticed. Never treat a
local unauthenticated run as proof that production authorization works; test mocked tokens
and owner boundaries.

### Storage boundaries

- **Milvus or Azure AI Search:** chunk text, embeddings, document/page metadata, and ownership metadata used for
  filters.
- **Local disk, R2, or Azure Blob:** original uploaded PDF bytes.
- **Job state:** process memory today.

There are no document download or deletion endpoints in the current API. Object storage
does not replace the owner filters applied to retrieval.

## 7. Configuration and operational facts

The authoritative defaults are in `app/core/config.py` and `.env.example`. The most
interview-relevant settings include:

- `APP_ENV`: development or production behavior.
- `MODEL_PROVIDER` plus Azure OpenAI endpoint/deployments/managed identity, or Gemini key,
  model names, and timeout.
- `VECTOR_STORE_BACKEND` plus Azure AI Search identity/index settings, or Milvus endpoint,
  token, and collection settings.
- Chunking strategy, chunk size/overlap, embedding batch size, and requests-per-minute pacing.
- Upload and PDF safeguards: default upload cap 20 MiB, 1,000 pages, 500,000 extracted
  characters, 10,000 semantic sentences per page, and 10,000 chunks/document.
- `IDENTITY_PROVIDER`: Cognito pool/client settings or Entra tenant/API audience.
- Local/R2/Azure Blob object-storage configuration.
- `AZURE_MONITOR_ENABLED` and its connection string for Azure OpenTelemetry export.

The API health endpoint indicates that the API process is responsive. It is not a dependency
readiness test for model APIs, vector search, object storage, identity, or telemetry.

### Local versus production Compose

- `docker-compose.yml` runs API and Nginx, maps local Nginx port 80, and defines an optional
  `local-milvus` profile (Milvus, etcd, MinIO).
- Production combines the base Compose file with `docker-compose.prod.yml`; the overlay maps
  host port 443, mounts `nginx/production.conf`, mounts certificate files from
  `/etc/letsencrypt`, and adds an HTTPS health check.
- `nginx/production.conf` serves the ACME challenge and redirects regular HTTP traffic to
  HTTPS. It proxies HTTPS traffic to the API service.
- The production setup depends on valid certificate files and DNS/EC2/network configuration;
  Compose alone does not provision certificates or open AWS security-group ports.
- The deploy workflow has environment-specific behavior and secrets. Read the actual workflow
  before describing a deployment as automatic or guaranteed.

## 8. Testing and evaluation

### Automated tests

The `tests/` suite exercises API routes, authentication, PDF extraction/chunking, retrieval,
streaming, evaluation metrics, and storage adapters. Provider and database interactions are
mocked in unit tests where practical, so most tests do not need a real Gemini key, Cognito
pool, R2 bucket, or Zilliz cluster.

```sh
python -m pip install -e '.[dev]'
pytest
ruff check app tests
```

### RAG evaluation

Run the deterministic, local mode:

```sh
python -m app.evaluation --mode offline
```

Offline mode uses the checked-in small fictional dataset and deterministic fixture embeddings;
it does not measure live Gemini generation or a production Milvus cluster. It reports
retrieval/citation/token-related metrics and writes a JSON report. Live mode uses configured
Gemini and a temporary Milvus collection; it costs provider quota and should be run
intentionally:

```sh
python -m app.evaluation --mode live
```

Optional live evaluation can select a chunking strategy or use a model judge. A model judge
is a noisy secondary signal, not ground truth. Evaluation comparisons require the same mode,
dataset, and cutoff. Read [the evaluation guide](EVALUATION.md) for metric definitions and
caveats.

### How to explain whether the system works

Avoid saying “the model is accurate” based only on a successful HTTP response. Separate:

1. **Availability:** did the API and dependencies respond?
2. **Retrieval quality:** were relevant pages/chunks found?
3. **Grounding/citation quality:** did the answer cite the expected evidence?
4. **Answer quality:** is the generated answer correct, complete, and appropriately
   constrained?
5. **Operations:** did ingestion finish, and can it recover after a restart?

Each needs its own tests/metrics and, for production-quality claims, a representative
human-reviewed dataset.

## 9. Likely interview questions and suggested answers

The answers below are concise starting points. Add a concrete implementation detail and a
trade-off when the interviewer asks a follow-up.

### Product and architecture

#### 1. What problem does the project solve?

It lets a user ask natural-language questions about uploaded PDFs without manually searching
each file. It extracts and indexes passages, retrieves likely evidence for a question, and
uses a language model to form an answer with page references.

#### 2. Why RAG instead of fine-tuning?

The documents are user-provided knowledge that should be searchable and replaceable without
retraining a model. RAG injects relevant current text at request time and can return source
references. Fine-tuning is better suited to changing model behavior/style than maintaining a
frequently changing private document corpus.

#### 3. What are the main components?

FastAPI handles the API and ingestion job entry point; PyMuPDF extracts PDF text; Gemini
is the local/transition model provider, while Azure OpenAI is the Azure target; Milvus and
Azure AI Search are the vector-store choices; BM25 complements dense retrieval; local disk,
R2, or Azure Blob stores originals. Cognito and Entra are supported identity providers. The
current EC2 Nginx deployment remains separate from the manual Azure Container Apps workflow.

#### 4. What happens when a PDF is uploaded?

The API accepts the file and returns a job ID. A bounded background worker extracts
page-aware text, chunks it, gets embeddings, writes vector records to the configured store, saves the
original file, and updates the job status. It is asynchronous from the client's perspective,
but the queue and status are not durable across process restarts.

#### 5. What happens when a user asks a question?

The query is embedded and searched against the permitted vector records. The service also
does lexical BM25 retrieval, combines candidate ranking information, selects context, and
asks the configured model to answer from that context. The API returns the answer and page citations, or
streams answer/citation events.

#### 6. Does the PDF train the model?

No. The project does not fine-tune Gemini or Azure OpenAI. The PDF is extracted, chunked, embedded, and
indexed. Relevant chunk text is later included in a prompt for the answer request.

#### 7. Why preserve page numbers through chunking?

Page metadata lets retrieval results be traced back to the original PDF and supports
page-level citations. The page number is attached during extraction and retained with each
chunk/vector.

### PDF processing, chunking, and embeddings

#### 8. Why split documents into chunks?

Chunks create smaller retrieval units than whole documents. That lets the system select
focused evidence, limits prompt size, and improves the chance that the relevant passage is
ranked independently of unrelated pages.

#### 9. What is the difference between fixed and semantic chunking?

Fixed chunking uses configured text size and overlap, so it is simpler, more predictable,
and typically cheaper. Semantic chunking embeds sentences and uses semantic differences to
find boundaries, which may preserve topic transitions better but incurs extra calls and
latency.

#### 10. Why is semantic chunking more expensive in this implementation?

It embeds sentences to decide boundaries and later embeds the final chunks to index them.
That is two embedding stages. Large PDFs can have many sentences, so the sentence pass may
dominate request count before the final chunk embeddings are sent.

#### 11. What happens when a PDF is scanned?

By default, PyMuPDF extracts native text and does not OCR scanned pages. An upload can opt in
to Gemini visual analysis, which renders each page and asks the model to describe figures or
read visible text; those notes are then indexed with page metadata. It can help with scans,
but it is not a dedicated OCR pipeline and may misread small or low-quality text.
This design converts visual evidence to searchable text and then reuses the existing text
embedding/retrieval path; it does not perform direct image-vector retrieval. It costs one
Gemini generation request per page and is bounded by a configurable page limit.

#### 12. How are large documents bounded?

Settings cap upload bytes, page count, extracted characters, semantic sentences per page,
and final chunks. Gemini calls use a finite timeout. Embedding requests are batched and
paced, with retry behavior for rate limits. These safeguards limit runaway work; they do not
make large ingestion instantaneous.

#### 13. What are embeddings and why use them?

An embedding is a numeric vector representation of text. Vector similarity finds semantically
related passages even when a question uses different wording than the document. Exact keyword
matching is still useful, which is why the project also uses BM25.

#### 14. How do you handle embedding API rate limits?

The service batches inputs, paces requests according to configured rate limits, and handles
retryable Gemini 429 responses using provider delay/backoff information. Timeouts and
document caps constrain how long and how much work one ingestion can do.

#### 15. What happens if an embedding call fails?

The ingestion task records a failed job state and logs the stage/error rather than claiming
success. The HTTP upload may already have returned `202`; clients must poll job status. Since
job state is currently in memory, a process restart can still erase the observable state.

### Retrieval and generation

#### 16. Why use both vector and lexical retrieval?

Vector search handles semantic similarity and paraphrases. BM25 is often stronger for
exact names, identifiers, uncommon terms, or quoted phrases. Their failure modes differ, so
combining them can improve recall.

#### 17. How does RRF work?

Reciprocal Rank Fusion adds a contribution for each list in which a result appears, commonly
`1 / (k + rank)`. It combines ordering without comparing a cosine similarity value directly
to a BM25 score, which are different scales.

#### 18. Is the final rank a pure RRF score?

No. The current code merges candidates using RRF order, but the final sort makes BM25 lexical
score primary and uses RRF order as a tie-breaker. That nuance should be stated honestly.
One possible improvement is to rank strictly by RRF, or tune a normalized weighted fusion,
then verify the change on a representative evaluation set.

#### 19. What is a limitation of current BM25 retrieval?

The service builds/selects an eligible text corpus for lexical retrieval at question time;
this is not a separate persistent inverted search index. As the corpus grows, scanning or
rebuilding lexical state can become costly. A dedicated lexical index and incremental updates
would be a scaling improvement.

#### 20. How are citations produced?

The system keeps document/page metadata on retrieved chunks and converts the selected
evidence into deduplicated document/page references. A citation indicates which retrieved
source page informed the response; it does not independently verify every generated sentence.

#### 21. Can a citation still be wrong or incomplete?

Yes. The retriever may miss the best page; the model may infer beyond the retrieved evidence;
or deduplication may hide multiple passages from the same page. Citation presence is not a
truth guarantee. Evaluation should measure retrieval coverage and citation correctness
separately from answer quality.

#### 22. How does the system handle a request to summarize an entire document?

There is a heuristic recognizing some whole-document wording and a path to retrieve the
selected document's content, with a fallback to top chunks if context becomes too large. It
is not a robust hierarchical summarization pipeline, and it depends on having a document
scope; it should not be presented as a general guarantee for unscoped summaries.

#### 23. What prevents hallucinations?

The prompt asks Gemini to answer using retrieved context and the application only supplies
selected evidence. This reduces unsupported answers but cannot eliminate hallucination.
Better abstention behavior, evidence checks, representative tests, and possibly a separate
verification step are future improvements.

### API, background work, and reliability

#### 24. Why return 202 for upload?

PDF extraction and embedding can take much longer than a normal request. `202 Accepted`
signals that the job was accepted, not completed, and gives the client a job ID to poll.

#### 25. Is ingestion a durable job queue?

No. It currently uses an in-process executor with one worker and bounded capacity, and job
records are in memory. A restart loses queued/running status, and multiple API replicas would
not share job state. A persistent queue and database-backed job records are needed for
reliable horizontal scaling.

#### 26. What happens when the queue is full?

The service rejects a new upload with `429 Too Many Requests` and a `Retry-After: 30` header
rather than silently accepting work it cannot queue. If submission to the executor fails,
the API returns `503`. Clients should honor the retry guidance and surface repeated
rejections.

#### 27. What does `/health` prove?

It proves the API process can respond to the health route. It does not prove that the model
provider, vector store, object storage, identity provider, or telemetry is reachable. Dependency readiness/health checks
would need distinct endpoints or probes.

#### 28. Why have finite provider timeouts?

Without a timeout, a stalled network/provider request can keep a worker occupied indefinitely
and make progress appear stuck. A finite timeout lets the operation fail and the job report
the failure. The trade-off is that an overly short timeout can reject legitimate slow
requests.

#### 29. How is streaming implemented?

FastAPI returns a `StreamingResponse` with SSE events. The production Nginx configuration
disables proxy buffering for `/questions/stream` and has a long proxy read timeout so answer
events can reach the client incrementally.

#### 30. How would you make ingestion recoverable?

Move jobs to a durable queue, persist job state and progress in a database, make each stage
idempotent, track per-document version/ownership, retry transient provider failures with
bounds, and define cleanup/compensation for partial vector or object writes. Then use
multiple workers with explicit concurrency and provider-rate limits.

### Authentication and security

#### 31. How does the backend authenticate a request?

It verifies a bearer access token using the configured provider's JWKS. Cognito mode checks
issuer, expiry, access-token use, and app-client ID; Entra mode checks tenant issuer, tenant
ID, expiry, and API audience. Both derive the principal from verified claims.

#### 32. Why require an access token rather than an ID token?

The access token represents authorization to call APIs and includes the `token_use=access`
claim expected by the Cognito verifier. Entra tokens are also validated as API access tokens
against the configured audience. An ID token is not accepted by either API verifier.

#### 33. How do you prevent one user from seeing another user's documents?

The backend gets the owner ID from the verified provider `sub`, then applies owner filters to
vector retrieval and user-specific document/job lookups. A user-provided ID can narrow their
own search but cannot replace the verified principal.

#### 34. Does direct identity-provider sign-in work?

It can, as long as the frontend obtains a valid access token for the configured user pool or
Entra API audience. Backend verification checks JWT properties rather than how the token was acquired.
The frontend must send `Authorization: Bearer <access-token>`, not an ID token.

#### 35. Can authentication accidentally be disabled in production?

The local development path supports bypassing authentication, but production settings are
validated to require the production auth configuration and avoid enabling that bypass.
Deployment configuration must still set the correct `APP_ENV` and complete identity-provider
settings; tests should verify those guards.

#### 36. Is HTTP safe for real Cognito tokens?

No. Bearer tokens must be protected in transit. The current EC2 Nginx deployment is configured to redirect
ordinary HTTP traffic to HTTPS and proxy TLS traffic on port 443, using mounted Let's Encrypt
certificates. DNS, certificate provisioning/renewal, AWS security-group rules, and correct
deployment mounts must all be in place before sending real credentials.

#### 37. What is the CORS/security-header story?

CORS is configured from application settings and should allow only the actual frontend
origins in production. Nginx is the TLS termination point in production. CORS is not an
authentication control, and security headers should be reviewed as part of the production
proxy/application configuration rather than assumed from a successful HTTPS request.

#### 38. Does R2 access control alone guarantee document isolation?

No. The API also needs ownership checks on every operation. Object storage holds original
bytes, while retrieval uses Milvus or Azure AI Search metadata. User scoping must be enforced server-side for both; the
current API does not expose a general download endpoint.

### Deployment, testing, and future work

#### 39. What is the role of Nginx?

It is the externally exposed reverse proxy. Locally it publishes host port 80 and proxies to
the API. In production, the overlay publishes 443, mounts the TLS config/certificates, serves
ACME challenges, redirects regular HTTP to HTTPS, and keeps streaming responses unbuffered.

#### 40. How is production different from local development?

Local Compose uses port 80 and can optionally run local Milvus. Production layers
`docker-compose.prod.yml` over the base Compose file, configures Nginx TLS and port 443, and
uses production environment/secrets and hosted services. Local authentication bypass and
local database ports must not be copied to production. Azure Container Apps has a separate
manual-only workflow and Bicep foundation; neither has been provisioned or cut over.

#### 41. What does CI/CD do?

The CI workflow runs checks/evaluation and currently deploys `main` to EC2 and `develop` to a
development runner. A separate manually dispatched workflow uses OIDC to publish a SHA-tagged
image to ACR, run Azure database migrations, update Container Apps, and check health. It does
not provision Azure resources or migrate existing data. Be precise about branch triggers and
required environment variables by checking the workflow files.

#### 42. What do the tests prove?

Unit/API tests verify code paths and contracts under controlled inputs, including mocked
providers and stores. They do not prove live provider availability, production TLS,
multi-user deployment isolation under every case, or real-world answer quality. Those need
integration, deployment, and representative quality validation.

#### 43. What does offline evaluation measure?

It runs against a small checked-in fictional dataset and deterministic fixture vectors. It
provides repeatable regression metrics for retrieval/citation/token-related behavior, but it
does not test live Gemini generation or represent all real-world PDFs.

#### 44. What is the biggest scaling bottleneck?

There are several: a single in-process ingestion worker; in-memory jobs; semantic chunking's
sentence-level API calls; per-question lexical corpus work; provider rate limits; and
potentially large context construction. A durable queue, persistent job store, incremental
lexical index, bounded parallelism, and production-scale evaluation would address them.

#### 45. What would you improve first?

For production reliability, I would persist ingestion jobs and use a durable queue before
adding more workers. I would make ingestion idempotent and recoverable, then measure
retrieval/answer quality on a representative dataset. I would also evaluate RRF's final
ordering, lexical indexing cost, OCR need, document lifecycle APIs, and operational
readiness/monitoring.

#### 46. How would you defend against malicious instructions inside a PDF?

Retrieved content is untrusted input. A system prompt can tell the model to treat it as data,
but prompt wording alone is not a security boundary. Keep authorization outside the model,
limit tools/capabilities, test prompt-injection documents, avoid exposing secrets in prompts,
and consider a constrained answer/validation design.

#### 47. How do you describe observability?

The app emits structured application logs and can optionally export telemetry through Azure
Monitor/OpenTelemetry. Stage and embedding-batch events help identify where work stalled, but
logs are not durable job progress and the code does not automatically provision dashboards or
alerts. The previous CloudWatch wiring has been replaced in the application.

#### 48. How should partial ingestion be handled?

An ingestion can fail after some external writes. The current state should report failure,
but robust cleanup/retry requires idempotent document/version keys and explicit cleanup or
compensation across Milvus and object storage. Do not mark the job complete until required
stages succeed.

## 10. Honest limitations to disclose

Use these as evidence that you understand the system, not as excuses:

1. **Visual analysis is approximate:** scanned PDFs and figures can be processed with an
   explicit Gemini vision opt-in, but this is not dedicated OCR and visual interpretations
   can be incomplete or incorrect.
2. **Volatile jobs:** in-memory queue/status is not restart-safe or shared by multiple API
   replicas.
3. **Semantic cost:** sentence embeddings add requests before final chunk embeddings.
4. **Hybrid-ranking nuance:** BM25 score is the final primary sort key; RRF breaks ties.
5. **Lexical scaling:** BM25 corpus work is not a dedicated persistent search index.
6. **RAG is probabilistic:** retrieval and citations do not guarantee factual correctness.
7. **No document lifecycle API:** download and deletion are not exposed as complete user
   workflows.
8. **Evaluation scope:** offline fixture dataset is small and not representative of actual
   user documents.
9. **Health-check scope:** `/health` does not test all external dependencies.
10. **Deployment prerequisites:** TLS certificates, DNS, ports, IAM, secrets, and hosted
    service configuration require operational setup.

## 11. Suggested study sequence

1. Run the stack and upload a small text PDF using the root `README.md`.
2. Trace the upload route in `app/main.py` into `pdf_ingestion.py` and `rag.py`.
3. Draw the ingestion data flow and list which system stores each artifact.
4. Trace a question through `rag.py`, `milvus.py`, and `retrieval.py`.
5. Explain the ranking nuance and why vector similarity and BM25 scores are different.
6. Read `auth.py`; explain signature, issuer, expiration, token use, app client, and verified
   `sub`.
7. Read tests for authentication, retrieval, ingestion, and streaming. Identify what is
   mocked and what is not tested against a live provider.
8. Run offline evaluation and explain what its scores can and cannot tell you.
9. Inspect both Compose files, both Nginx configs, and the current workflow to describe
   local/production differences.
10. Practice the 30-second introduction, then answer the questions above without claiming
    planned features already exist.

## 12. Final interview checklist

Before an interview, be ready to answer:

- Can I describe the data flow from PDF upload through citation?
- Can I explain why chunking, embeddings, vector search, and BM25 are all present?
- Can I describe the actual final ranking behavior accurately?
- Can I explain what `202 Accepted` means and what happens if the process restarts?
- Can I explain why an access token is required and how the verified `sub` scopes data?
- Can I distinguish original-file storage from vector storage?
- Can I explain why HTTPS and correctly mounted certificates are mandatory in production?
- Can I explain what offline evaluation and unit tests do not prove?
- Can I name the top limitations and propose a measured, staged improvement?

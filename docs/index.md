# SYNQRA Scholar

**Forever-$0 Production Website & Agentic RAG Research Studio** — upload PDFs, search five open scholarly providers, chat over grounded page-addressable evidence with streaming citations, and run bounded multi-agent literature reviews with human review gates and 4-format export (`Markdown`, `DOCX`, `LaTeX`, `BibTeX`).

<div class="grid cards" markdown>

-   :material-file-document-multiple: **Project Guide**

    ---

    End-to-end reference for the FastAPI + React/Vite architecture, configuration, security, hybrid `pgvector` + `tsvector` retrieval, and REST/SSE APIs.

    [:octicons-arrow-right-24: Read the project documentation](PROJECT_DOCUMENTATION.md)

-   :material-flask-outline: **Research Studio & Agent**

    ---

    5-provider scholarly discovery, SSRF-safe full-text acquisition, scale-to-zero worker jobs, gap reflection, claim validation, in-place editing, and export.

    [:octicons-arrow-right-24: Explore the research workflow](RESEARCH_AGENT.md)

-   :material-chart-box-outline: **Evaluation Guide**

    ---

    Run deterministic offline RAG and research-retrieval benchmarks in CI alongside optional live evaluation and LLM-as-judge scoring.

    [:octicons-arrow-right-24: Run the evaluation harness](EVALUATION.md)

-   :material-cloud-check-outline: **Forever-$0 Cloud & Operations**

    ---

    Provision scale-to-zero Azure Container Apps, Neon `pgvector`, Cloudflare Pages/R2, Entra ID PKCE, and $0.01 FinOps guardrails via `setup.sh` and OIDC CI/CD.

    [:octicons-arrow-right-24: Open the cloud operations guide](AZURE_MIGRATION.md)

-   :material-comment-question: **Interview Guide**

    ---

    Master the architecture, code paths, cryptographic BYOK isolation, RRF ranking mechanics, and trade-offs with 45+ technical Q&As.

    [:octicons-arrow-right-24: Study the interview guide](INTERVIEW_GUIDE.md)

-   :material-school: **Learning Roadmap & Incident Log**

    ---

    Review underlying engineering concepts in theory-first order and inspect resolved architectural and operational incidents.

    [:octicons-arrow-right-24: Learning roadmap](LEARNING_ROADMAP.md) · [:octicons-arrow-right-24: Issues & solutions](ISSUES_AND_SOLUTIONS.md)

</div>

## Forever-$0 Architecture Summary

SYNQRA Scholar eliminates recurring cloud traps (paid vector clusters, always-on worker VMs, paid container registries, Key Vault per-op fees, and egress charges) by combining Always-Free cloud primitives co-located in Singapore (`southeastasia` / `ap-southeast-1`):

- **Frontend SPA (`web/`):** React 18 + TypeScript + Vite 6 + Tailwind CSS v4 deployed on **Cloudflare Pages** (`synqra-scholar`), exposing `/` (Landing), `/demo` (Zero-Token Showcase), `/architecture`, and `/app/*` (Authenticated Research Studio).
- **Identity:** **Microsoft Entra ID** Authorization Code + PKCE (`IDENTITY_PROVIDER=entra_id`, Always-Free up to 50,000 MAUs) in production and `local_dev` mode locally.
- **Compute:** **Azure Container Apps Consumption** (`synqra-api` with `minReplicas: 0`, `maxReplicas: 2`) paired with on-demand **ACA Manual Jobs** (`synqra-worker-job` running `python -m app.research.worker --drain-and-exit` and `synqra-migration-job` running `alembic upgrade head`) pulled from free **GitHub Container Registry (`ghcr.io`)**.
- **Unified Database, Vector & Lexical Search:** **Neon Serverless PostgreSQL 16** (`ap-southeast-1`, scale-to-zero) combining relational workspaces/runs/threads, `pgvector` HNSW (`vector(768)`), and PostgreSQL `tsvector` GIN full-text search via **Reciprocal Rank Fusion (RRF, `k = 60`)**.
- **Object Storage:** **Cloudflare R2** (`synqra-documents`, 10 GB + **$0 egress** Always-Free) with presigned PDF downloads (`DOCUMENT_STORAGE_BACKEND=r2`; `local` disk in development).
- **Multi-Key $0 LLM Orchestrator & Dual-Mode BYOK:** Pools `1..N` free-tier keys across **Google Gemini, Groq, Cerebras, OpenRouter**, and custom OpenAI-compatible endpoints (`EXTRA_LLM_SLOTS_JSON`) with proactive `85%` sliding-window headroom rotation, plus **Browser-Only (`X-SYNQRA-BYOK`)** and **Server Vault (`HKDF-SHA256` + `AES-256-GCM`)** user BYOK.
- **Permissive PDF Engine:** **`pypdf` (BSD-3-Clause)** for structure-aware text/heading extraction and **`pypdfium2` (Apache-2.0 / BSD-3-Clause)** for bounded page rendering during opt-in multimodal chart/table analysis—100% free of AGPL-3.0 `PyMuPDF`.

## Quick Start

### Local Python + Vite Development

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip && python -m pip install -e ".[dev,docs]"
cp .env.example .env
# Add GEMINI_API_KEYS in .env (optional if using /demo or browser BYOK)
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

In a second terminal:

```bash
cd web
npm ci
npm run dev
```

Visit `http://localhost:5173` for the web application (`http://localhost:5173/demo` requires zero tokens or sign-in) and `http://localhost:8000/docs` for interactive OpenAPI docs.

### Docker Compose (`pgvector:pg16` + API + Worker + Nginx)

```bash
cp .env.example .env
docker compose --profile research up --build -d
curl --fail http://localhost/health
```

!!! note "Documentation source"

    These pages are built strictly (`mkdocs build --strict`) from Markdown in `docs/`. Architectural rationale and FinOps calculations are recorded in root `DECISIONS.md`.

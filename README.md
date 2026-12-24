# Hybrid Search & RAG Service

[![CI](https://github.com/lbedv/hybrid-rag-reranker/actions/workflows/ci.yml/badge.svg)](https://github.com/lbedv/hybrid-rag-reranker/actions)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)

**Hybrid Retrieval & RAG service** combining dense vector search (`pgvector`) and sparse keyword search (PostgreSQL FTS) fused via Reciprocal Rank Fusion (RRF), followed by a deterministic metadata reranker.

---

## Architecture

```text
Query
  │
  ├─► Dense Retrieval   (pgvector cosine distance <=> top-30)
  │
  └─► Sparse Retrieval  (PostgreSQL tsvector / GIN index top-30)
          │
          ▼
     Reciprocal Rank Fusion (RRF, k=60)
          │
          ▼
     Metadata Reranker (Pure function: Time decay + Category match + Severity boost)
          │
          ▼
     Top-K Ranked Results → RAG Generation with Source Citations [1]
```

### Four Search Modes
- `vector`: Dense `pgvector` cosine similarity search only.
- `sparse`: PostgreSQL full-text search only; does not call the embedding service.
- `hybrid`: Dense + Sparse retrieval fused with RRF.
- `hybrid+rerank`: Full two-stage pipeline incorporating metadata business signals (recency, category match, severity).

---

## Tech Stack

- **Backend**: FastAPI, Pydantic v2, SQLAlchemy 2.0 (`psycopg 3`).
- **Database**: PostgreSQL 16 with `pgvector` extension & `GENERATED ALWAYS AS ... STORED` `tsvector` GIN index.
- **LLM & Embeddings**: OpenAI API by default, with optional OpenAI-compatible providers such as Gemini.
- **Infrastructure & CI**: Docker Compose, GitHub Actions, `pytest`.

---

## Quickstart

### 1. Clone & Configure Environment
```bash
git clone https://github.com/lbedv/hybrid-rag-reranker.git
cd hybrid-rag-reranker
cp .env.example .env
```
> **Dual-Mode Embeddings:** Leave `OPENAI_API_KEY` empty in `.env` to run in deterministic offline mode (zero API costs, ideal for local dev & CI), or provide an OpenAI API key for live embeddings and completions.

> **Alternative compatible providers:** For Gemini, set `OPENAI_API_KEY` to your Gemini API key, `OPENAI_BASE_URL` to `https://generativelanguage.googleapis.com/v1beta/openai/`, and configure `EMBEDDING_MODEL` and `COMPLETION_MODEL` to supported Gemini model IDs. Live embedding responses must match `EMBEDDING_DIM` (1536 by default); unsupported dimensions fail explicitly.

### Live Gemini API Verification

Live API smoke verification completed with Gemini embeddings (`gemini-embedding-001`, 1536 dimensions) and the completion model `gemini-3.5-flash-lite`:

- Ingestion: **100/100** sample incidents inserted; all stored vectors had 1536 dimensions.
- Live RAG: **3/3** requests returned answers with source citations.

The current retrieval results below use the expanded 48-query evaluation set:
32 tuning queries and 16 held-out test queries.

### 2. Start PostgreSQL with `pgvector`
```bash
docker compose up -d db
```

There are no database migrations. After a schema change, stop the API and recreate the local database (this deletes its data; back it up first):
```bash
docker compose exec db psql -U postgres -d postgres \
  -c "DROP DATABASE hybrid_rag WITH (FORCE);"
docker compose exec db psql -U postgres -d postgres \
  -c "CREATE DATABASE hybrid_rag;"
```
On API startup, the application recreates the extension and tables. Replace `hybrid_rag` if `DATABASE_URL` points to a differently named database.

### 3. Create Virtual Environment, Install Dependencies & Run
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Set PUBLIC_MODE=false in .env before starting if you need local ingestion.
uvicorn app.main:app --reload --port 8000
```
Interactive API documentation (Swagger UI) is available at: **http://localhost:8000/docs**

Do not disable public protections on a publicly reachable service.

### Render deployment with Neon

The repository includes a Render Blueprint and a Docker image that can also run on Cloud Run. The Blueprint selects Render's free web-service plan; check the current plan limits and pricing before creating resources. No cloud resources are created by these instructions.

1. Create a Neon project and an empty database. In the Neon SQL Editor, enable pgvector:
   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;
   ```
2. For a one-time Gemini seed from your machine, copy `.env.example` to `.env` and set `DATABASE_URL`, `OPENAI_API_KEY`, the Gemini-compatible `OPENAI_BASE_URL`, `EMBEDDING_MODEL=gemini-embedding-001`, and `EMBEDDING_DIM=1536`. Keep `.env` local and never commit it. Use a Neon connection string with TLS; change its scheme from `postgresql://` to `postgresql+psycopg://` for this project's psycopg driver.
3. Start the API locally with public mode disabled only for this local seed operation:
   ```bash
   PUBLIC_MODE=false python -m app.run
   ```
   Startup creates the application tables in the empty Neon database. In another terminal, ingest the sample set once:
   ```bash
   curl -X POST http://localhost:8080/api/v1/documents/ingest \
     -H "Content-Type: application/json" \
     -d @data/sample_incidents.json
   ```
   Expect `inserted: 100`. Stop the local process when done; the deployed service uses `PUBLIC_MODE=true`. Re-ingestion with the same embedding model is skipped by provenance, so it does not call Gemini again.
4. In Render, create a Blueprint from the repository and review `render.yaml` before applying it. Provide the Neon `DATABASE_URL` and Gemini API key when prompted; the Blueprint does not contain credentials. The service is configured for one free instance, Render Cloudflare client-IP handling, and `/health` checks. Use the same Neon database and Gemini model settings as in the local seed step.

The Render Blueprint sets `CLIENT_IP_SOURCE=render_cf_connecting_ip`: the app accepts only a single valid IP from `CF-Connecting-IP`, and falls back to the direct peer if that header is missing or invalid. It ignores `X-Forwarded-For` on Render. This relies on all public traffic passing through Render's Cloudflare edge, which must replace client-supplied `CF-Connecting-IP`; do not expose a path that bypasses that edge.

For direct Cloud Run ingress without a load balancer, set `CLIENT_IP_SOURCE=cloud_run_x_forwarded_for`. The app uses the last valid address in `X-Forwarded-For`; a single address is accepted, and leading entries are ignored. Cloud Run supplies `PORT`; the container binds to `0.0.0.0` on that port.

If deploying the same image to Cloud Run, store `DATABASE_URL` and `OPENAI_API_KEY` in Secret Manager, configure the service to use those secrets, set `CLIENT_IP_SOURCE=cloud_run_x_forwarded_for`, and set `--max 1` (or another deliberately low cap). Cloud Run provides the ingress `PORT`; deploy into a region with network access to the Neon endpoint. These are manual steps; this stage does not create cloud resources.

Manual steps required for Render: create the Neon project/database and enable pgvector; seed it from your machine as above; connect the repository in Render; review and apply the Blueprint; add the Neon connection string and Gemini key as secrets; verify `/health` and the public limits. Do not push or create a Render service until you have reviewed the Stage 2 diff and explicitly approved those actions.

---

## Usage

### Health Check
Verify API availability, PostgreSQL connectivity, and `pgvector` extension status:
```bash
curl http://localhost:8000/health
# {"status":"ok","database":"connected","pgvector":"installed"}
```

### Demo page
Open **http://localhost:8000/** to ask a question and view the generated answer with its retrieved sources. The page calls the existing `/api/v1/rag/chat` endpoint and inserts answers and source fields as text.

### Ingest Documents (Idempotent)
Ingest the included sample dataset of 100 supply chain incidents:
```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -H "Content-Type: application/json" \
  -d @data/sample_incidents.json
# {"total":100,"inserted":100,"updated":0,"skipped":0}
```
The response reports `inserted`, `updated`, and `skipped` counts. Rows are updated on conflict only when their embedding provenance changes: `offline`, the configured embedding model name, or `external` for supplied vectors. Re-ingesting rows with matching provenance skips them.

### Public demo protections

`PUBLIC_MODE` defaults to `true`: document ingestion is disabled, public search and chat queries are limited to 500 characters and `top_k` 10, and PostgreSQL enforces 5 requests per IP per minute plus 100 uncached requests per UTC day. Identical search/chat requests are cached for 24 hours. Cache hits count toward the per-IP limit but not the global daily limit. Set `PUBLIC_MODE=false` only for a trusted local environment that needs ingestion or larger API results; direct evaluation calls are not subject to the public API `top_k` cap.

The IP limiter hashes IP addresses before storing them and deletes older window counters on subsequent requests. `CLIENT_IP_SOURCE` selects `peer`, `render_cf_connecting_ip`, or `cloud_run_x_forwarded_for`. The default `peer` ignores forwarded headers. Render mode uses only a validated `CF-Connecting-IP` value and falls back to the direct peer; Cloud Run mode uses the last valid `X-Forwarded-For` address, including when it is the only entry.

### Grounded RAG Chat
Retrieve incidents and generate an answer with numbered source citations:
```bash
curl -X POST http://localhost:8000/api/v1/rag/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"What caused customs inspection holds for semiconductors?","top_k":5,"mode":"hybrid+rerank"}'
```

Responses include an `answer` and a `sources` list. `sources` contains all retrieved documents passed to the LLM, not only the documents explicitly cited in the answer. Source numbering starts at `[1]` and corresponds to the list order. Each source includes its incident severity and occurrence timestamp.

---

## Retrieval Evaluation

Start PostgreSQL, install the project dependencies, and ingest `data/sample_incidents.json` as shown above. The evaluation database must contain that sample dataset; query embeddings are cached locally in an ignored file and keyed by embedding model and backend.

Run the held-out test split:
```bash
python evaluation/simple_eval.py --split test
```

The 48-query set includes paraphrases, natural-language questions, and 12 metadata-sensitive queries with category and region filters. It is split before evaluation: 32 tuning queries and 16 held-out test queries, with no relevant incident IDs shared across splits. The script selects reranker weights using only the tuning split (grid search over 8 weight combinations), then evaluates all four modes on the test split. It reports MRR, hit@3, recall@10, nDCG@10, and mean first relevant rank. Use `--split tuning` to inspect tuning performance or `--split all` to run the full query set. Relevance labels were selected from the sample source text and metadata, not retriever output; user review is still recommended. The reference timestamp and labels are in `evaluation/queries.json`.

### Gemini tuning and held-out test

Measured on 2026-12-22 with Gemini embeddings (`gemini-embedding-001`, 1536 dimensions), after ingesting all 100 sample incidents into a disposable PostgreSQL database. Evaluation used `top_k=50` and the fixed reference time in `evaluation/queries.json`. Eight metadata-sensitive queries were reserved for tuning and four separate metadata-sensitive queries for held-out test; no relevant IDs are shared across splits.

Tuning selected `V=0.70, T=0.15, C=0.10, S=0.05`. The application defaults use those tuning-selected weights. On the 8 metadata-sensitive tuning queries, reranking improved MRR from `0.556` to `0.775`, nDCG@10 from `0.668` to `0.831`, and mean first relevant rank from `2.38` to `1.75`.

| Tuning subset | Mode | MRR | hit@3 | recall@10 | nDCG@10 | Mean first relevant rank | Mean relevant rank shift* |
|---|---|---:|---:|---:|---:|---:|---:|
| All tuning (32) | `hybrid` | 0.889 | 0.938 | 1.000 | 0.917 | 1.34 | — |
| All tuning (32) | `hybrid+rerank` | 0.944 | 0.969 | 0.997 | 0.952 | 1.19 | -0.09 |
| Metadata-sensitive (8) | `hybrid` | 0.556 | 0.750 | 1.000 | 0.668 | 2.38 | — |
| Metadata-sensitive (8) | `hybrid+rerank` | 0.775 | 0.875 | 1.000 | 0.831 | 1.75 | +0.62 |

The held-out test was run once. Its overall result is mixed: reranking tied hybrid on MRR and hit@3, but reduced recall@10 and nDCG@10. The separate metadata-sensitive subset improved with reranking; these held-out results did not change the selected weights.

| Test subset | Mode | MRR | hit@3 | recall@10 | nDCG@10 | Mean first relevant rank | Mean relevant rank shift* |
|---|---|---:|---:|---:|---:|---:|---:|
| All test (16) | `vector` | 0.877 | 0.938 | 1.000 | 0.907 | 1.44 | — |
| All test (16) | `sparse` | 0.823 | 0.875 | 0.875 | 0.823 | 2.06 | — |
| All test (16) | `hybrid` | 0.927 | 1.000 | 0.979 | 0.924 | 1.19 | — |
| All test (16) | `hybrid+rerank` | 0.927 | 1.000 | 0.951 | 0.899 | 1.19 | -0.54 |
| Metadata-sensitive (4) | `vector` | 0.508 | 0.750 | 1.000 | 0.629 | 2.75 | — |
| Metadata-sensitive (4) | `sparse` | 0.812 | 0.750 | 1.000 | 0.858 | 1.75 | — |
| Metadata-sensitive (4) | `hybrid` | 0.708 | 1.000 | 1.000 | 0.783 | 1.75 | — |
| Metadata-sensitive (4) | `hybrid+rerank` | 0.875 | 1.000 | 1.000 | 0.908 | 1.25 | +0.50 |

There were no held-out queries without a relevant result in the top 50. Positive rank shift means the reranker moved relevant documents upward; negative means it moved them down. The corpus and queries are synthetic and small, so these results do not establish that any mode generalizes or is generally superior.

The dataset is synthetic and limited in size. Offline embeddings are deterministic hash-based pseudo-vectors, not semantic embeddings; offline vector results should not be interpreted as semantic-search quality.

---

## Running Tests

Run the full test suite (unit tests, integration tests, and idempotency checks):
```bash
createdb hybrid_rag_test
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/hybrid_rag_test \
OPENAI_API_KEY= pytest -v
```
The full suite includes PostgreSQL integration tests and seeds sample incidents. Use a disposable test database, not a database containing live application embeddings. Tests disable live API clients and use deterministic offline embeddings.

*Unit tests for RRF and Metadata Reranking run offline without requiring database connections or OpenAI API keys.*
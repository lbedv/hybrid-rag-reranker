# Hybrid Search & RAG Service

[![CI](https://github.com/lbedv/hybrid-rag-reranker/actions/workflows/ci.yml/badge.svg)](https://github.com/lbedv/hybrid-rag-reranker/actions)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)

Production-grade **Hybrid Retrieval & RAG service** combining dense vector search (`pgvector`) and sparse keyword search (PostgreSQL FTS) fused via Reciprocal Rank Fusion (RRF), followed by a deterministic metadata reranker.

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

### Three Search Modes
- `vector`: Dense `pgvector` cosine similarity search only.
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

Live verification completed with Gemini embeddings (`gemini-embedding-001`, 1536 dimensions) and the completion model `gemini-3.5-flash-lite`:

- Ingestion: **100/100** sample incidents inserted; all stored vectors had 1536 dimensions.
- Held-out `test` split (4 queries, `top_k=50`):

  | Mode | MRR | hit@3 |
  |---|---:|---:|
  | `vector` | 1.000 | 1.000 |
  | `hybrid` | 1.000 | 1.000 |
  | `hybrid+rerank` | 1.000 | 1.000 |

- Live RAG: **3/3** requests returned answers with source citations.

These are results on the small synthetic dataset, not a measure of production retrieval quality.

### 2. Start PostgreSQL with `pgvector`
```bash
docker compose up -d db
```

### 3. Create Virtual Environment, Install Dependencies & Run
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Interactive API documentation (Swagger UI) is available at: **http://localhost:8000/docs**

---

## Usage

### Health Check
Verify API availability, PostgreSQL connectivity, and `pgvector` extension status:
```bash
curl http://localhost:8000/health
# {"status":"ok","database":"connected","pgvector":"installed"}
```

### Ingest Documents (Idempotent)
Ingest the included sample dataset of 100 supply chain incidents:
```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -H "Content-Type: application/json" \
  -d @data/sample_incidents.json
# {"total":100,"inserted":100,"skipped":0}
```
*Re-running the command skips existing records (`"inserted": 0, "skipped": 100`) atomically via PostgreSQL `ON CONFLICT (id) DO NOTHING`.*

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

The script selects reranker weights using only the 9-query tuning split (grid search over 8 weight combinations), then evaluates `vector`, `hybrid`, and `hybrid+rerank` on the separate 4-query test split. Use `--split tuning` to inspect tuning performance or `--split all` to run the full query set. The reference timestamp is fixed in `evaluation/queries.json`; the labeled relevant IDs are stored there as well.

Measured test results in offline fallback mode (configured model name: `text-embedding-3-small`; 4 queries, `top_k=50`):

| Mode | MRR | hit@3 | Mean first relevant rank |
|---|---:|---:|---:|
| `vector` | 0.084 | 0.000 | 18.00 |
| `hybrid` | 1.000 | 1.000 | 1.00 |
| `hybrid+rerank` | 1.000 | 1.000 | 1.00 |

Grid search selected `V=0.50, T=0.25, C=0.15, S=0.10`. Hybrid and hybrid+rerank tie on test MRR and hit@3; the reranker does not improve these held-out metrics, and its mean relevant-document rank shift is `-0.23` positions. The vector baseline misses the top 3 on all four test queries (mean first relevant rank 18). This is an observed limitation, not evidence that these weights or modes generalize.

The dataset is synthetic and limited in size. Queries were written by the author. Results demonstrate the retrieval and reranking mechanisms, not production performance on real user data. Offline embeddings are deterministic hash-based pseudo-vectors and are not semantic embeddings; use a configured OpenAI embedding key and re-ingest the dataset to measure the live embedding model.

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
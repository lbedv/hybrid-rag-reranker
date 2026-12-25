# Hybrid Search & RAG Service

[![CI](https://github.com/lbedv/hybrid-rag-reranker/actions/workflows/ci.yml/badge.svg)](https://github.com/lbedv/hybrid-rag-reranker/actions)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)

Hybrid retrieval and RAG with PostgreSQL/pgvector, full-text search, Reciprocal Rank Fusion (RRF), metadata reranking, and cited answers.

---

## Architecture

`Query → dense (pgvector) + sparse (PostgreSQL FTS) → RRF → optional metadata reranking → cited RAG answer`

Modes: `vector`, `sparse`, `hybrid`, and `hybrid+rerank`. The reranker boosts recency, category match, and severity. Stack: FastAPI, Pydantic, SQLAlchemy, PostgreSQL/pgvector, OpenAI-compatible LLM and embedding APIs.

---

## Quickstart

### Local setup
```bash
git clone https://github.com/lbedv/hybrid-rag-reranker.git
cd hybrid-rag-reranker
cp .env.example .env
docker compose up -d db
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m app.run
```
The API listens on `http://localhost:8080` (`/docs`). With no `OPENAI_API_KEY`, embeddings and completions use deterministic offline fallbacks. For Gemini, set `OPENAI_API_KEY`, `OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`, `EMBEDDING_MODEL=gemini-embedding-001`, `EMBEDDING_DIM=1536`, and `COMPLETION_MODEL=gemini-3.5-flash-lite` in your untracked `.env`.

There are no migrations; startup creates the extension and tables. Recreate a disposable local database after schema changes.

### Render + Neon

1. Create an empty Neon database and enable `vector` with `CREATE EXTENSION IF NOT EXISTS vector;`.
2. To seed it once from your machine, set the Gemini variables above plus a TLS Neon `DATABASE_URL` using the `postgresql+psycopg://` scheme. Start with `PUBLIC_MODE=false python -m app.run`, then run `curl -X POST http://localhost:8080/api/v1/documents/ingest -H 'Content-Type: application/json' -d @data/sample_incidents.json`. Expect 100 inserted rows. Keep secrets in `.env`; do not commit it.
3. Apply `render.yaml` in Render and add the Neon URL and Gemini key as secrets. Verify `/health`. The Render IP setting trusts a single `CF-Connecting-IP` value and falls back to the direct peer; this assumes all public traffic passes through Render's Cloudflare edge. The app ignores `X-Forwarded-For` on Render.

For direct Cloud Run, set `CLIENT_IP_SOURCE=cloud_run_x_forwarded_for`; the app uses the last `X-Forwarded-For` entry, including a single entry. Store credentials in Secret Manager, keep `max instances` low, and let the app bind to Cloud Run's `PORT`. No cloud resources are created by this repository's instructions.

---

## API and demo

The page at `http://localhost:8080/` asks questions through `/api/v1/rag/chat`; answers and sources are rendered as text. Other endpoints are `/health`, `/api/v1/search`, `/api/v1/documents/ingest`, `/api/v1/rag/chat`, and `/api/v1/rag/agent`.

```bash
curl -X POST http://localhost:8080/api/v1/rag/chat \
  -H 'Content-Type: application/json' \
  -d '{"query":"What caused customs inspection holds for semiconductors?","top_k":5,"mode":"hybrid+rerank"}'
```

Responses include an answer and all retrieved sources, numbered in list order. `/rag/agent` classifies intent, uses metadata reranking for recency/severity questions, and retries once with a rewritten search query after insufficient evidence while answering the original question. It returns intent, fallback/retry flags, LLM-call count, and latency. Classification failures are logged and fall back to hybrid. `/rag/chat` retains its response JSON and reports latency, call count, and cache status in headers.

`PUBLIC_MODE=true` (default) disables ingestion, limits queries to 500 characters and `top_k` 10, and enforces 5 requests/IP/minute and 100 uncached requests/day. Responses are cached for 24 hours; cache hits count toward the IP limit, not the daily limit. `CLIENT_IP_SOURCE` supports direct peer, Render `CF-Connecting-IP`, or Cloud Run `X-Forwarded-For`. Render mode assumes all traffic passes through its Cloudflare edge.

---

## Evaluation

Run the held-out evaluation after loading the 100 sample incidents:
```bash
python evaluation/simple_eval.py --split test
```

The 48 queries are split before evaluation into 32 tuning and 16 test queries (12 metadata-sensitive total; no relevant IDs shared across splits). Weights are selected only on tuning via an eight-combination grid. The evaluator reports MRR, hit@3, recall@10, nDCG@10, and mean first relevant rank. Labels come from sample content/metadata, not retrieval output; see `evaluation/queries.json`.

Gemini embedding evaluation (`gemini-embedding-001`, 1536 dimensions; 100 incidents; `top_k=50`; fixed reference time) was run on 2026-12-22. A live smoke test inserted 100/100 incidents and returned cited answers for 3/3 RAG requests. Tuning selected `V=0.70, T=0.15, C=0.10, S=0.05`.

| Tuning subset | Mode | MRR | hit@3 | recall@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| All (32) | `hybrid` | 0.889 | 0.938 | 1.000 | 0.917 |
| All (32) | `hybrid+rerank` | 0.944 | 0.969 | 0.997 | 0.952 |
| Metadata (8) | `hybrid` | 0.556 | 0.750 | 1.000 | 0.668 |
| Metadata (8) | `hybrid+rerank` | 0.775 | 0.875 | 1.000 | 0.831 |

The single held-out run was mixed: reranking tied hybrid on overall MRR/hit@3 but lowered recall@10 and nDCG@10; metadata-only results improved.

| Test subset | Mode | MRR | hit@3 | recall@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| All (16) | `vector` | 0.877 | 0.938 | 1.000 | 0.907 |
| All (16) | `sparse` | 0.823 | 0.875 | 0.875 | 0.823 |
| All (16) | `hybrid` | 0.927 | 1.000 | 0.979 | 0.924 |
| All (16) | `hybrid+rerank` | 0.927 | 1.000 | 0.951 | 0.899 |
| Metadata (4) | `hybrid` | 0.708 | 1.000 | 1.000 | 0.783 |
| Metadata (4) | `hybrid+rerank` | 0.875 | 1.000 | 1.000 | 0.908 |

### One Gemini endpoint comparison

One ungraded six-query run on 2026-12-25 compared `/rag/chat` with `/rag/agent` using Gemini. Mean end-to-end latency was **1.42 s** for chat and **4.13 s** for agent; total completion calls were **6** and **16**. Per-query source-set Jaccard was **1, 1, 1, 1, 0, 0.667** (overlap, not relevance). Both endpoints abstained on the two unanswerable questions; the agent retried each once. This small run demonstrated **no quality benefit** for the agent.

The corpus and evaluation set are synthetic and small. Offline embeddings are deterministic pseudo-vectors, not semantic embeddings; these results do not establish general performance.

---

## Running Tests

Run tests against a disposable PostgreSQL database:
```bash
createdb hybrid_rag_test
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/hybrid_rag_test \
OPENAI_API_KEY= pytest -v
```
Tests disable live API clients and use deterministic offline embeddings. Never point tests at a database containing application data.
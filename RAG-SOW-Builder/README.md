# RAG SOW Builder

A local RAG system for generating and validating Scope of Work documents.
Built to learn and demonstrate production RAG patterns — embeddings run on
your machine via Ollama (free), GPT handles text generation.

---

## What it does

Feed it PDF documents. Ask it to write a new SOW for a given trade and
market sector. It finds the most relevant historical examples from your
documents and generates a grounded draft — with citations back to the
source pages. It can also review an existing SOW draft and flag gaps.

---

## How it works

Three separate pipelines:

**Ingestion** — runs once to build the knowledge base

```
PDF → extract text per page → split into 700-token chunks
    → embed with Ollama (local, free) → store in ChromaDB
```

**Inference** — runs on every request

```
User query → embed with Ollama → find similar chunks in ChromaDB
           → send chunks + query to GPT → return draft with citations
```

**Validation** — GPT checks an existing draft against reference documents.
Each section (Scope, Inclusions, Exclusions, Clarifications) is reviewed
in parallel using `asyncio.gather()` — roughly 4x faster than sequential.

---

## Prerequisites

**Python 3.11** — required. ChromaDB and several AI packages have
compatibility issues with Python 3.12.

```bash
# Windows
py -3.11 -m venv .venv
.venv\Scripts\activate

# Mac / Linux
python3.11 -m venv .venv
source .venv/bin/activate
```

**Ollama** — for embeddings (free, runs locally)

```bash
# 1. Download from https://ollama.com and install
# 2. Pull the embedding model (if not done yet,one-time download, ~275MB)
ollama pull nomic-embed-text
# 3. Pull the generation model (if not done yet, one-time download)
ollama pull llama3.2:3b
# Ollama starts automatically after install
```

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Create your .env file
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

---

## Running

```bash
# Step 1 — ingest the sample documents
python ingestion/pipeline.py

# Step 2 — start the API
uvicorn app.main:app --reload

# Swagger UI for testing: http://localhost:8000/docs
```

---

## Ingestion commands

```bash
# Ingest the sample_docs/ folder (default)
python ingestion/pipeline.py

# Ingest a different folder
python ingestion/pipeline.py --folder /path/to/your/pdfs

# Ingest a single file
python ingestion/pipeline.py --file contract.pdf

# Check how many chunks are indexed
python ingestion/pipeline.py --stats

# Clear the index and start fresh
python ingestion/pipeline.py --reset
```

**Filename convention for automatic metadata extraction:**

```
SOW_[Trade]_[Sector]_[Location]_[Year].pdf
```

For example `SOW_Plumbing_Healthcare_CityA_2022.pdf` automatically gets
`trade=Plumbing` and `sector=Healthcare`. Files not following this pattern
still work — metadata will just be marked as Unknown.

---

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Is the server running |
| GET | `/api/v1/ready` | ChromaDB stats and cache stats |
| GET | `/api/v1/metrics` | Request stats since startup |
| POST | `/api/v1/sow/generate` | Generate a SOW draft |
| POST | `/api/v1/sow/generate/stream` | Generate with streaming tokens |
| POST | `/api/v1/sow/validate` | Validate an existing SOW draft |

**Generate request:**

```json
{
  "trade": "Plumbing",
  "market_sector": "Healthcare",
  "description": "Install hot and cold water supply lines and drainage in surgical suites"
}
```

**Validate request:**

```json
{
  "trade": "Plumbing",
  "market_sector": "Healthcare",
  "sow_text": "Install plumbing. Include pipes and fixtures as needed.",
  "validation_type": "completeness"
}
```

---

## RAGAS evaluation

RAGAS measures four aspects of the RAG pipeline quality:

| Metric | What it checks | Target |
|--------|---------------|--------|
| Faithfulness | Does the answer stay within retrieved context | > 0.85 |
| Answer Relevance | Does the answer address the actual question | > 0.80 |
| Context Recall | Did retrieval find all relevant chunks | > 0.75 |
| Context Precision | Were retrieved chunks actually useful | > 0.70 |

```bash
# Run evaluation against the local API (API must be running)
python evaluation/evaluate.py

# Save results to a file
python evaluation/evaluate.py --save evaluation/results/run1.json

# Run against a deployed instance
python evaluation/evaluate.py --url https://your-api.example.com
```

The script exits with code 1 if any metric is below threshold — useful for CI/CD pipelines.

---

## Monitoring

Every request logs a structured line including step-by-step timings, cache
hit/miss at each layer, retrieval similarity score, and estimated cost:

```
REQUEST OK | sow/generate | trade=Plumbing     sector=Healthcare  |
total=3.21s (emb=0.12 ret=0.28 gen=2.81) |
sim=0.847 chunks=5 | cache: emb=miss ret=miss llm=miss |
tokens=1842 cost=$0.00032
```

Aggregate stats are available at `GET /api/v1/metrics`.

---

## Where parallelism is and isn't used

**Ingestion — sequential, by design**

The embedding model (Ollama) runs on your local machine and processes
one text at a time. Sending parallel requests would just queue them
inside Ollama — total time would be the same or worse. For 10,000+
documents in production, the right approach is a job queue (Celery,
Azure Service Bus) distributing work across multiple machines.

**Inference — concurrent at the request level**

FastAPI handles multiple HTTP requests concurrently via async — while
one user waits for GPT, another can be embedding or retrieving.
No extra code needed; this is built into async FastAPI.

**Validation — parallel section checks**

When validating an existing SOW, each section (Scope, Inclusions,
Exclusions, Clarifications, Assumptions) is checked by a separate GPT
call. These are independent so they run concurrently with
`asyncio.gather()`. Five sequential calls at ~3s each = 15s total.
Five parallel calls = ~3s total.

**ChromaDB — thread pool executor**

ChromaDB is synchronous. To avoid blocking the async event loop, queries
run in `ThreadPoolExecutor` via `asyncio.run_in_executor()`. This lets
other requests continue while a ChromaDB query is in progress.

---

## Project structure

```
rag_sow_builder/
├── app/
│   ├── api/
│   │   ├── health.py          health, ready, metrics endpoints
│   │   ├── sow.py             generate and stream endpoints
│   │   └── validation.py      validate endpoint
│   ├── core/
│   │   ├── config.py          settings from .env
│   │   └── cache.py           three-layer in-memory cache
│   ├── models/
│   │   └── schemas.py         request and response types
│   ├── services/
│   │   ├── embedding_service.py   Ollama embeddings + cache
│   │   ├── retrieval_service.py   ChromaDB search + thread pool
│   │   └── llm_service.py         GPT generation + parallel validation
│   └── main.py
├── evaluation/
│   └── evaluate.py            RAGAS evaluation script
├── ingestion/
│   └── pipeline.py            PDF → ChromaDB
├── monitoring/
│   └── monitor.py             request metrics and logging
├── sample_docs/               five sample SOW PDFs
├── data/chromadb/             created on first ingestion run
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Swapping components for production

The local services are designed to be replaceable:

| Local | Production replacement |
|-------|----------------------|
| Ollama nomic-embed-text | Azure OpenAI text-embedding-3-small |
| ChromaDB | Azure AI Search |
| Python dict cache | Azure Cache for Redis |
| Python logging | Azure Application Insights |
| uvicorn local | Azure Container Apps |

Only the service files need to change — API, cache logic, and ingestion
pipeline stay the same.

---

## License

Personal learning project — built to demonstrate production RAG patterns.

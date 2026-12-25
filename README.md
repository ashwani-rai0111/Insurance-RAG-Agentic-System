# CorpKB Agent

Insurance company knowledge base AI assistant with agentic RAG. Query employees, departments, insurance products, benefit plans, and awards from synthetic structured data.

## Tech Stack

- **FastAPI** — REST API
- **LangChain** — document loading, chunking, embeddings wrappers, tools
- **LangGraph** — multi-step agent workflow (classify → tools → grade → generate → verify)
- **LlamaIndex** — hybrid RAG indexing/retrieval (`VectorStoreIndex` over Chroma)
- **PyTorch / sentence-transformers** — local embeddings and reranking
- **Chroma** — vector store
- **OpenAI** — answer generation

## Quick Start

### 1. Setup

```bash
cd corpkb-agent
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

### 2. Run the server

```bash
uvicorn app.main:app --reload
```

API docs: http://localhost:8000/docs

### 3. Generate synthetic data (optional)

```bash
python scripts/generate_synthetic_data.py
```

### 4. Start FastAPI and ingest synthetic data

```bash
uvicorn app.main:app --reload
```

Auto-ingests synthetic data on startup if the vector store is empty. Or ingest manually:

```bash
curl -X POST http://localhost:8000/api/v1/data/synthetic/ingest \
  -H "Content-Type: application/json" \
  -d '{"clear_existing": true}'
```

### 5. Run demo queries

```bash
python demo.py
```

### 6. Launch Gradio chat UI

Clears old data, re-ingests synthetic dataset, and opens a chat interface:

```bash
python gradio_app.py
```

Open http://127.0.0.1:7860 in your browser.

### 7. RAG evaluation dashboard

Evaluate retrieval (MRR, nDCG, Precision@K, Recall@K) and answer quality (LLM-as-judge) against `evaluation/golden_dataset.json`:

```bash
python eval_app.py
```

Open http://127.0.0.1:7861

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check + vector chunk count |
| GET | `/api/v1/data/stats` | Vector store + synthetic dataset stats |
| GET | `/api/v1/data/synthetic/summary` | Synthetic dataset record counts |
| POST | `/api/v1/data/synthetic/ingest` | Chunk & ingest synthetic JSON into Chroma |
| POST | `/api/v1/documents/upload` | Upload PDF, DOCX, or TXT (optional extra docs) |
| GET | `/api/v1/documents` | List ingested document chunks |
| POST | `/api/v1/chat/query` | Ask a question (RAG agent) |
| POST | `/api/v1/chat/stream` | Same question, streamed as server-sent events |

### Ingest synthetic insurance data

```bash
curl -X POST http://localhost:8000/api/v1/data/synthetic/ingest \
  -H "Content-Type: application/json" \
  -d '{"clear_existing": true}'
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Who are the top 3 best employees?"}'

Stream the same answer as it is written (`event: status`, `event: token`, `event: done`):

```bash
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Who are the top 3 best employees?"}'
```
```

### Check data stats

```bash
curl http://localhost:8000/api/v1/data/stats
```

## Project Structure

```
corpkb-agent/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── config.py            # Settings
│   ├── api/routes/          # Document & chat endpoints
│   ├── ingestion/           # Loaders, chunker, pipeline
│   ├── retrieval/           # Embeddings, Chroma, reranker
│   └── agent/               # LangGraph workflow
├── sample_docs/             # Demo enterprise documents
├── tests/                   # Unit tests
├── demo.py                  # Seed + demo query script
└── data/                    # Uploads & vector DB (gitignored)
```

## Running Tests

```bash
pytest tests/ -v
```

## Docker

```bash
docker compose up --build
```

## LangGraph Workflow

1. **classify_query** — route question type
2. **rewrite_query** — clarify vague or acronym-heavy questions
3. **retrieve** — vector search + cross-encoder rerank
4. **grade_documents** — filter irrelevant chunks
5. **generate_answer** — grounded answer from context
6. **verify_citations** — ensure answer is supported by sources

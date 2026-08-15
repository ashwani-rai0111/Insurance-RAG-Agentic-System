# AGENTS.md

## Cursor Cloud specific instructions

CorpKB Agent is a Python (3.12) FastAPI + LangChain/LangGraph agentic-RAG service.
Standard run/test/build commands live in `README.md`; only the non-obvious cloud caveats are captured here.

### Python environment
- Dependencies are installed into a virtualenv at `.venv` (the startup update script runs `python3 -m venv .venv` + `pip install -r requirements.txt`). Always activate it first: `source .venv/bin/activate`. It requires the `python3.12-venv` system package, which is baked into the environment snapshot (not the update script).
- There is no linter configured (no ruff/flake8/black/pyproject). The quality gate is the test suite: `pytest tests/ -v` (27 tests). Tests mock the LLM, so they do **not** need an OpenAI key.

### OpenAI key is required for LLM features
- `OPENAI_API_KEY` (set in `.env`, copied from `.env.example`) is required for anything that calls the LLM: the RAG chat endpoint `POST /api/v1/chat/query`, synthetic-data generation (`scripts/generate_synthetic_data.py`), the Gradio UI (`gradio_app.py`), and the eval dashboard (`eval_app.py`, LLM-as-judge).
- Without a key: document ingestion, the Chroma vector store, embeddings, and cross-encoder reranking all still work. The chat endpoint returns HTTP 503 with a clear message; the agent nodes are the only OpenAI-gated code path.

### Models & data
- First test/server run downloads sentence-transformers models from HuggingFace (`all-MiniLM-L6-v2` embeddings + `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker); this needs network and is then cached under `~/.cache/huggingface`.
- The synthetic dataset lives at `data/synthetic/dataset.json` (under gitignored `data/`). On startup the FastAPI app auto-ingests it into Chroma if the vector store is empty (`AUTO_INGEST_SYNTHETIC_ON_STARTUP=true`). It is normally generated with OpenAI; without a key you can hand-write a schema-valid `dataset.json` (schemas in `app/synthetic/schemas.py`) to exercise ingestion/retrieval.
- Vector DB and uploads persist under `data/` (chroma at `data/chroma`). Delete `data/chroma` to force a clean re-ingest.

### Services (all run from the activated venv)
- API (dev): `uvicorn app.main:app --reload` → http://localhost:8000 (docs at `/docs`).
- Gradio chat UI: `python gradio_app.py` → http://127.0.0.1:7860 (needs OpenAI key for answers).
- Eval dashboard: `python eval_app.py` → http://127.0.0.1:7861 (needs OpenAI key for answer scoring).
- `demo.py` drives queries against an already-running API server.

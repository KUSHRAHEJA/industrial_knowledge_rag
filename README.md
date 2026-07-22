# Industrial Knowledge Intelligence — Prototype

A hackathon prototype that ingests scattered industrial plant documents (maintenance
records, safety procedures, inspection reports, incident reports), extracts entities
into a lightweight knowledge graph, and lets you ask natural-language questions across
the whole corpus with source citations and a confidence indicator.

Built for a working demo, not production: storage is flat JSON files, the vector
"index" is an in-memory list scored with numpy cosine similarity, and the frontend is a
single dependency-free HTML file. All of that is intentional — see **What's mocked vs
real** below.

## Architecture

```
Browser (frontend/index.html)
   │  fetch() calls
   ▼
FastAPI backend (backend/main.py)
   │
   ├── ingest.py   → extract_text() [PyMuPDF for PDF, plain read for .txt]
   │                 extract_entities() [LLM call → JSON: doc_type, equipment,
   │                 personnel, dates, parameters, related_documents, summary]
   │
   ├── kg.py       → in-memory knowledge graph (nodes: Document / Equipment /
   │                 Person, edges: MENTIONS_EQUIPMENT / MENTIONS_PERSON /
   │                 REFERENCES_DOCUMENT), persisted to backend/data/kg.json
   │
   ├── rag.py      → chunk_text() → llm.embed() [NVIDIA nv-embedqa-e5-v5] →
   │                 flat vector store (backend/data/vectors.json) → cosine
   │                 similarity retrieval → llm.chat() to synthesize an answer
   │                 with inline [filename] citations
   │
   └── llm.py      → OpenAI SDK pointed at NVIDIA NIM
                      (https://integrate.api.nvidia.com/v1)
                      chat model:      meta/llama-3.1-70b-instruct
                      embedding model: nvidia/nv-embedqa-e5-v5 (1024-dim)
```

Both entity extraction and RAG answer synthesis go through the same NIM-hosted
Llama 3.1 70B Instruct model. Embeddings also come from NVIDIA NIM
(`nvidia/nv-embedqa-e5-v5`) — confirmed working during setup, so no local
sentence-transformers/torch fallback was needed.

The frontend is plain React + Babel in one HTML file (no npm/Node install required) with
tabs for Chat, Documents, and Knowledge Graph. React, ReactDOM, Babel standalone, and
d3-force (+ its d3-quadtree/d3-dispatch/d3-timer dependencies, used purely for graph
physics layout — rendering itself is plain SVG) are vendored as static files under
`frontend/vendor/` and served by FastAPI (`/vendor/...`), so the app works with no
internet access at all beyond the NVIDIA API calls the *backend* makes. The FastAPI
backend serves `index.html` directly at `/`.

## What's mocked vs real

| Piece | Status |
|---|---|
| PDF/text extraction | Real (PyMuPDF) |
| Entity extraction | Real LLM calls (Llama 3.1 70B via NVIDIA NIM) |
| Embeddings | Real (NVIDIA `nv-embedqa-e5-v5`) |
| RAG retrieval | Real, but brute-force cosine similarity over a Python list/numpy array — fine at dozens of chunks, would need a real vector DB (Chroma/FAISS/pgvector) past a few thousand |
| Knowledge graph | Real extraction, but storage is a JSON file with linear scans, not a graph DB (Neo4j etc.) |
| Confidence indicator | Real similarity scores, but the High/Medium/Low thresholds were hand-calibrated against this specific embedding model and this small sample corpus — not a statistically rigorous confidence measure |
| Document dedup on re-ingest | Deterministic id from filename hash, so re-uploading a file with the same name overwrites rather than duplicates; two different files with the same content are NOT deduplicated |
| Auth / multi-user / persistence at scale | Not implemented — single-process, single shared corpus, no login |

## Sample documents

Five synthetic-but-realistic documents are pre-loaded from `backend/sample_docs/` and
auto-ingested the first time the backend starts (subsequent restarts skip files already
ingested, tracked in `backend/data/documents.json`):

- `maintenance_record_P101.pdf` — pump bearing failure & repair
- `maintenance_record_HX204.txt` — heat exchanger fouling & cleaning
- `inspection_report_V310.pdf` — pressure vessel inspection & corrosion rate
- `safety_procedure_LOTO.txt` — lockout/tagout procedure
- `incident_report_T401.txt` — near-miss incident referencing the LOTO procedure

They deliberately cross-reference each other (shared equipment tags, shared personnel,
shared document numbers) so the knowledge graph view has real relationships to show,
and so RAG questions can require pulling context from more than one document.

## Setup

### Requirements
- Python 3.10+
- An NVIDIA API key with access to NIM (https://build.nvidia.com) — get one from your
  NVIDIA account and set it as an environment variable.
- A modern browser (React/Babel/d3-force are vendored locally in `frontend/vendor/` —
  no CDN access needed for the UI itself; only the backend needs internet, to reach
  NVIDIA's API).

### 1. Configure your API key

Create `backend/.env` (already gitignored) from the example:

```
NVIDIA_API_KEY=your-nvidia-nim-api-key-here
```

### 2. Install backend dependencies

```powershell
cd backend
pip install -r requirements.txt
```

### 3. (Optional) Regenerate the sample PDFs

Two of the five sample docs are pre-converted to PDF already. If you ever want to
regenerate them from their source `.txt`, see `backend/make_sample_pdfs.py` (not needed
for a normal run — the PDFs are already committed).

### 4. Run the backend

```powershell
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

On first startup this will auto-ingest all files in `backend/sample_docs/` (a few LLM +
embedding calls per document, so first boot takes roughly 30-90 seconds). Subsequent
restarts are instant since ingested documents and embeddings are cached in
`backend/data/*.json`.

### 5. Open the app

Just visit **http://127.0.0.1:8000/** — the FastAPI backend serves the frontend
directly, no separate frontend server or build step needed.

### 6. Try it

- **Chat tab** — ask things like "Why was P-101 vibrating?" or "What's the corrosion
  rate on V-310?" and get an answer with inline citations and a confidence badge.
- **Documents tab** — drag & drop your own PDF/.txt files to ingest them live, or
  browse the pre-loaded documents and their extracted equipment/personnel tags.
- **Graph tab** — see the extracted knowledge graph; tap a node to see its details.

## Resetting the demo

To wipe all ingested data and go back to a clean slate (just the 5 sample docs):

```powershell
Remove-Item backend\data\*.json -Force
```

Then restart the backend — it will re-ingest everything in `backend/sample_docs/` from
scratch.

## Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `NVIDIA_API_KEY` | Yes | Auth for NVIDIA NIM (chat + embeddings), read via `python-dotenv` from `backend/.env` locally, or injected directly as a platform env var in deployment |

## Deploying a public demo link

A `render.yaml` blueprint is included so anyone can spin up a public, clickable instance
on [Render](https://render.com)'s free tier:

1. Click **[Deploy to Render](https://render.com/deploy?repo=https://github.com/KUSHRAHEJA/industrial_knowledge_rag)**.
2. Sign in / sign up for Render (free) and approve access to this repo.
3. When prompted for the `NVIDIA_API_KEY` env var, paste your NVIDIA NIM key. It's stored
   as a Render secret, never committed to the repo.
4. Render builds and starts the service; you'll get a permanent `https://*.onrender.com`
   URL you can share — clicking it opens the app directly, no setup needed on the
   viewer's end.

**Free-tier caveats** (fine for a hackathon demo, worth knowing):
- The instance spins down after ~15 minutes of inactivity. The *first* request after that
  can take 30-90 seconds (Render cold start, plus the app re-ingesting the sample docs
  since free-tier storage is ephemeral and resets on restart).
- Anyone with the link can use your NVIDIA API key's quota (upload docs, ask questions).
  There's no auth/rate-limiting layer — acceptable for a time-boxed demo, not for
  leaving the link up indefinitely.
- Documents uploaded by viewers during a session are lost once the instance spins down
  again (the 5 pre-loaded sample docs always come back since they're committed to the
  repo and auto-re-ingested on startup).

## Known limitations (by design, for a hackathon prototype)

- No streaming responses — chat answers arrive as one block after the LLM finishes.
- No pagination/virtualization on the document or graph views — fine for a handful of
  documents, would need work past ~50-100.
- Entity extraction quality depends on the LLM's single-pass JSON output; there's a
  best-effort parser for stray markdown fences but no retry-on-malformed-JSON loop.
- The knowledge graph doesn't attempt entity resolution beyond exact string match on
  equipment tags / person names (e.g. "Marcus Ibe" vs "M. Ibe" would be two nodes).

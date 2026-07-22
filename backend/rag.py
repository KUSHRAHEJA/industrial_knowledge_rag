"""Chunking + embedding + in-memory cosine-similarity retrieval, and
answer synthesis with citations for the chat copilot.

Vector store is a flat JSON file (fine at hackathon scale: a handful of
documents, a few dozen chunks). Embeddings come from NVIDIA NIM's
nvidia/nv-embedqa-e5-v5 model via llm.embed().
"""
import json
import os

import numpy as np

import llm

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
VECTORS_PATH = os.path.join(DATA_DIR, "vectors.json")

CHUNK_WORDS = 180
CHUNK_OVERLAP_WORDS = 40
TOP_K = 7

_store = None  # list of {id, doc_id, filename, text, embedding}


def _load_store():
    global _store
    if _store is not None:
        return _store
    if os.path.exists(VECTORS_PATH):
        with open(VECTORS_PATH, "r", encoding="utf-8") as f:
            _store = json.load(f)
    else:
        _store = []
    return _store


def _save_store():
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(VECTORS_PATH, "w", encoding="utf-8") as f:
        json.dump(_store, f)


def chunk_text(text, chunk_words=CHUNK_WORDS, overlap_words=CHUNK_OVERLAP_WORDS):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap_words)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_words])
        if chunk.strip():
            chunks.append(chunk)
        if i + chunk_words >= len(words):
            break
    return chunks


def remove_document_chunks(doc_id):
    store = _load_store()
    store[:] = [c for c in store if c["doc_id"] != doc_id]
    _save_store()


def index_document(doc_id, filename, text):
    chunks = chunk_text(text)
    if not chunks:
        return 0
    embeddings = llm.embed(chunks, input_type="passage")
    store = _load_store()
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        store.append(
            {
                "id": f"{doc_id}::chunk{i}",
                "doc_id": doc_id,
                "filename": filename,
                "text": chunk,
                "embedding": emb,
            }
        )
    _save_store()
    return len(chunks)


def _cosine_sim_matrix(query_vec, matrix):
    q = np.array(query_vec)
    m = np.array(matrix)
    q_norm = q / (np.linalg.norm(q) + 1e-8)
    m_norm = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)
    return m_norm @ q_norm


def retrieve(query, top_k=TOP_K):
    store = _load_store()
    if not store:
        return []
    query_vec = llm.embed_one(query, input_type="query")
    sims = _cosine_sim_matrix(query_vec, [c["embedding"] for c in store])
    ranked_idx = np.argsort(-sims)[:top_k]
    results = []
    for idx in ranked_idx:
        c = store[idx]
        results.append(
            {
                "filename": c["filename"],
                "doc_id": c["doc_id"],
                "text": c["text"],
                "score": float(sims[idx]),
            }
        )
    return results


def _confidence_label(top_score):
    # Thresholds calibrated empirically for nvidia/nv-embedqa-e5-v5 cosine
    # similarity, which runs lower than typical embedding models: relevant
    # matches on this corpus land ~0.45-0.65, irrelevant queries ~0.2-0.3.
    if top_score >= 0.5:
        return "High"
    if top_score >= 0.35:
        return "Medium"
    return "Low"


ANSWER_SYSTEM_PROMPT = """You are an assistant for industrial plant field technicians. \
Answer the user's question using ONLY the provided document excerpts. \
Cite sources inline using the format [filename] right after the sentence(s) they support — \
if more than one excerpt supports the answer (e.g. the same fact appears in both a \
maintenance record and the safety procedure it references), cite all of them, not just one. \
Give a complete, informative answer: include concrete specifics from the excerpts where \
relevant — dates, parameter values/readings, document or work-order numbers, part numbers, \
names — rather than a one-line summary. A short paragraph (3-5 sentences) or a brief bullet \
list is usually the right length; don't pad with filler, but don't truncate detail that's \
actually in the source text either. \
If the excerpts don't contain enough information to answer confidently, say so plainly rather than guessing. \
Keep language plain and practical — technicians may be reading this on a phone in the field."""


def answer_question(question, top_k=TOP_K):
    hits = retrieve(question, top_k=top_k)
    if not hits:
        return {
            "answer": "No documents have been ingested yet, so I can't answer that.",
            "sources": [],
            "confidence": "Low",
        }

    context_blocks = []
    for h in hits:
        context_blocks.append(f"[{h['filename']}]\n{h['text']}")
    context = "\n\n---\n\n".join(context_blocks)

    user_msg = f"Document excerpts:\n\n{context}\n\nQuestion: {question}"

    answer = llm.chat(
        [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
        max_tokens=900,
    )

    top_score = hits[0]["score"] if hits else 0.0
    sources = [
        {
            "filename": h["filename"],
            "snippet": h["text"][:280] + ("..." if len(h["text"]) > 280 else ""),
            "score": round(h["score"], 3),
        }
        for h in hits
    ]

    return {
        "answer": answer,
        "sources": sources,
        "confidence": _confidence_label(top_score),
    }

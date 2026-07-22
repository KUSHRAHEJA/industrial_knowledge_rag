"""Document ingestion: text extraction + LLM entity extraction, wired into the
knowledge graph and the RAG vector store.
"""
import hashlib
import json
import os

import fitz  # PyMuPDF

import llm
import kg as kg_module
import rag

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DOCS_PATH = os.path.join(DATA_DIR, "documents.json")

ENTITY_EXTRACTION_PROMPT = """You are an information extraction system for industrial plant documents \
(maintenance records, safety procedures, inspection reports, incident reports).

Read the document text below and extract structured data as JSON with this exact shape:

{{
  "doc_type": "Maintenance Record" | "Safety Procedure" | "Inspection Report" | "Incident Report" | "Other",
  "equipment": [{{"tag": "P-101", "description": "Centrifugal Pump, Feed Transfer"}}],
  "personnel": [{{"name": "Marcus Ibe", "role": "Technician"}}],
  "dates": ["2026-03-02"],
  "parameters": [{{"name": "Outboard bearing vibration", "value": "7.8", "unit": "mm/s RMS"}}],
  "related_documents": ["SOP-LOTO-004"],
  "summary": "One or two sentence summary of what this document is about."
}}

Rules:
- "equipment" tags are short alphanumeric identifiers like P-101, HX-204, V-310, T-401, C-102, MCC-3B.
- "related_documents" should list document numbers/codes mentioned (e.g. SOP-LOTO-004, INS-2025-1188, WO-2026-0417), not equipment tags.
- Only include personnel who are named individuals, not job titles alone.
- If a field has no data, use an empty list (or empty string for summary parts).
- Output ONLY the JSON object, nothing else.

DOCUMENT TEXT:
---
{text}
---
"""


def extract_text(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        doc = fitz.open(file_path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_entities(text, max_chars=6000):
    prompt = ENTITY_EXTRACTION_PROMPT.format(text=text[:max_chars])
    try:
        return llm.chat_json([{"role": "user", "content": prompt}], max_tokens=1200)
    except Exception as e:
        return {
            "doc_type": "Other",
            "equipment": [],
            "personnel": [],
            "dates": [],
            "parameters": [],
            "related_documents": [],
            "summary": f"(entity extraction failed: {e})",
        }


def _doc_id_for(filename):
    return "doc:" + hashlib.sha1(filename.encode("utf-8")).hexdigest()[:12]


def _load_documents():
    if os.path.exists(DOCS_PATH):
        with open(DOCS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_documents(docs):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(DOCS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2)


def list_documents():
    return list(_load_documents().values())


def ingest_document(file_path, original_filename=None):
    filename = original_filename or os.path.basename(file_path)
    doc_id = _doc_id_for(filename)

    text = extract_text(file_path)
    if not text.strip():
        raise ValueError(f"No extractable text found in {filename}")

    extraction = extract_entities(text)

    graph = kg_module.get_graph()
    graph.remove_document(doc_id)
    graph.upsert_from_extraction(doc_id, filename, extraction)

    rag.remove_document_chunks(doc_id)
    num_chunks = rag.index_document(doc_id, filename, text)

    docs = _load_documents()
    docs[doc_id] = {
        "id": doc_id,
        "filename": filename,
        "doc_type": extraction.get("doc_type", "Other"),
        "summary": extraction.get("summary", ""),
        "equipment": [e.get("tag") for e in extraction.get("equipment", []) if e.get("tag")],
        "personnel": [p.get("name") for p in extraction.get("personnel", []) if p.get("name")],
        "num_chunks": num_chunks,
        "char_count": len(text),
    }
    _save_documents(docs)

    return docs[doc_id]

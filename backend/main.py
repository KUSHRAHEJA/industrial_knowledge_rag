import os
import shutil
import tempfile
import traceback

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from typing import List

import ingest
import kg as kg_module
import rag

BASE_DIR = os.path.dirname(__file__)
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_docs")
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "frontend"))
FRONTEND_PATH = os.path.join(FRONTEND_DIR, "index.html")

app = FastAPI(title="Industrial Knowledge Intelligence")
app.mount("/vendor", StaticFiles(directory=os.path.join(FRONTEND_DIR, "vendor")), name="vendor")


@app.on_event("startup")
def preload_sample_docs():
    existing = {d["filename"] for d in ingest.list_documents()}
    if not os.path.isdir(SAMPLE_DIR):
        return
    for fname in sorted(os.listdir(SAMPLE_DIR)):
        if fname in existing:
            continue
        path = os.path.join(SAMPLE_DIR, fname)
        try:
            print(f"[startup] ingesting sample doc: {fname}")
            ingest.ingest_document(path, original_filename=fname)
        except Exception:
            print(f"[startup] FAILED to ingest {fname}")
            traceback.print_exc()


@app.get("/")
def serve_frontend():
    return FileResponse(FRONTEND_PATH)


@app.get("/api/documents")
def get_documents():
    return {"documents": ingest.list_documents()}


@app.post("/api/upload")
async def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        try:
            doc = ingest.ingest_document(tmp_path, original_filename=file.filename)
            results.append({"filename": file.filename, "status": "ok", "document": doc})
        except Exception as e:
            results.append({"filename": file.filename, "status": "error", "error": str(e)})
        finally:
            os.remove(tmp_path)
    return {"results": results}


@app.post("/api/chat")
async def chat(payload: dict):
    question = (payload or {}).get("question", "").strip()
    if not question:
        return JSONResponse({"error": "question is required"}, status_code=400)
    try:
        result = rag.answer_question(question)
        return result
    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/graph")
def get_graph():
    return kg_module.get_graph().to_dict()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

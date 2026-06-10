import os
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="RAG Demo - AI Document Q&A")

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

USE_MOCK = os.getenv("MOCK_MODE", "1") == "1"
engine = None

if USE_MOCK:
    from mock_engine import MockRAGEngine
    engine = MockRAGEngine()
else:
    from rag_engine import RAGEngine

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str

class SetKeyRequest(BaseModel):
    key: str

@app.post("/api/set-key")
async def set_api_key(req: SetKeyRequest):
    global engine
    if not req.key.startswith("sk-"):
        raise HTTPException(status_code=400, detail="Invalid API key format")
    from rag_engine import RAGEngine
    engine = RAGEngine(req.key)
    engine.load_vector_store()
    return {"status": "ok"}

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    global engine
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in [".pdf", ".txt"]:
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    result = engine.ingest_file(file_path)
    return JSONResponse(content=result)

@app.post("/api/ask")
async def ask_question(req: AskRequest):
    global engine
    answer = engine.ask(req.question)
    return AskResponse(answer=answer)

@app.get("/api/status")
async def status():
    return {
        "api_key_set": not USE_MOCK and engine is not None,
        "engine_ready": engine is not None,
        "mock_mode": USE_MOCK
    }

frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)

"""FastAPI service: ingest docs, chat, handoff queue, embeddable widget."""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .answer import answer
from .ingest import SUPPORTED, chunk_text, load_directory, load_text
from .store import VectorStore

store = VectorStore(os.getenv("RAGBOT_DB", "ragbot.db"))
handoffs: list[dict] = []
app = FastAPI(title="Support RAG Bot", version="1.0.0")

if (kb := os.getenv("KB_DIR")) and Path(kb).is_dir():
    store.add(load_directory(Path(kb)))


class ChatIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    session_id: str | None = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": store.count()}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict:
    added = 0
    for f in files:
        suffix = Path(f.filename or "").suffix.lower()
        if suffix not in SUPPORTED:
            raise HTTPException(415, f"unsupported file type: {f.filename}")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await f.read())
        added += store.add(chunk_text(load_text(Path(tmp.name)), f.filename or "upload"))
        os.unlink(tmp.name)
    return {"added_chunks": added, "total_chunks": store.count()}


@app.post("/chat")
def chat(body: ChatIn) -> dict:
    t0 = time.perf_counter()
    a = answer(store, body.question)
    if a.handoff:
        handoffs.append({"session_id": body.session_id, "question": body.question,
                         "ts": time.time()})
    return {**a.__dict__, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.get("/handoffs")
def list_handoffs() -> list[dict]:
    return handoffs


@app.get("/", response_class=HTMLResponse)
def widget() -> str:
    return (Path(__file__).parent / "widget.html").read_text()

"""Embeddings plus a SQLite-backed vector store (no external vector DB needed)."""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Protocol

import httpx
import numpy as np

from .ingest import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset({
    "a", "an", "the", "of", "to", "and", "or", "in", "on", "for", "is", "are", "be", "with",
    "your", "you", "we", "our", "it", "this", "that", "by", "at", "as", "from", "can", "do",
    "does", "how", "what", "when", "where", "which", "who", "will", "i", "my", "me"
})


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Offline embedder: hashed unigrams + bigrams, L2-normalised. Deterministic."""

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = [w for w in TOKEN.findall(text.lower()) if w not in STOP]
        words = [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in words]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in self._tokens(t):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if "_" not in tok else 0.5
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class OpenAIEmbedder:
    dim = 1536

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.api_key, self.model = api_key, model

    def embed(self, texts: list[str]) -> np.ndarray:
        r = httpx.post("https://api.openai.com/v1/embeddings",
                       headers={"Authorization": f"Bearer {self.api_key}"},
                       json={"model": self.model, "input": texts}, timeout=60)
        r.raise_for_status()
        return np.array([d["embedding"] for d in r.json()["data"]], dtype=np.float32)


def get_embedder() -> Embedder:
    if os.getenv("EMBEDDINGS", "").lower() != "offline" and (k := os.getenv("OPENAI_API_KEY")):
        return OpenAIEmbedder(k)
    return HashingEmbedder()


@dataclass
class Hit:
    chunk: Chunk
    score: float


class VectorStore:
    def __init__(self, path: str = ":memory:", embedder: Embedder | None = None):
        self.embedder = embedder or get_embedder()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY, source TEXT, section TEXT, text TEXT,
            digest TEXT UNIQUE, vec BLOB)""")
        self._cache: tuple[np.ndarray, list[Chunk]] | None = None

    def add(self, chunks: list[Chunk]) -> int:
        new = []
        for c in chunks:
            digest = hashlib.sha256(f"{c.source}|{c.text}".encode()).hexdigest()
            if not self.db.execute("SELECT 1 FROM chunks WHERE digest=?", (digest,)).fetchone():
                new.append((c, digest))
        if not new:
            return 0
        vecs = self.embedder.embed([f"{c.section}\n{c.text}" for c, _ in new])
        self.db.executemany(
            "INSERT INTO chunks(source, section, text, digest, vec) VALUES (?,?,?,?,?)",
            [(c.source, c.section, c.text, d, v.tobytes()) for (c, d), v in zip(new, vecs)])
        self.db.commit()
        self._cache = None
        return len(new)

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _matrix(self) -> tuple[np.ndarray, list[Chunk]]:
        if self._cache is None:
            rows = self.db.execute("SELECT source, section, text, vec FROM chunks").fetchall()
            chunks = [Chunk(s, sec, t) for s, sec, t, _ in rows]
            mat = (np.vstack([np.frombuffer(v, dtype=np.float32) for *_, v in rows])
                   if rows else np.zeros((0, self.embedder.dim), dtype=np.float32))
            self._cache = (mat, chunks)
        return self._cache

    def search(self, query: str, k: int = 4) -> list[Hit]:
        mat, chunks = self._matrix()
        if not chunks:
            return []
        q = self.embedder.embed([query])[0]
        scores = mat @ q
        top = np.argsort(-scores)[:k]
        return [Hit(chunks[i], float(scores[i])) for i in top]

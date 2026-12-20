# Support RAG Bot

A customer-support chatbot that answers from your own help docs, cites its sources, and hands off to a human when it isn't sure.

## Features
- **Ingest** Markdown, TXT and PDF files (CLI or `POST /ingest` upload). Chunking follows headings and skips duplicates on re-ingest.
- **Retrieval** runs on an SQLite vector store, so there's no extra infrastructure. Embeddings come from OpenAI when a key is set, otherwise from a deterministic offline hashing embedder.
- **Answers** come from Claude or OpenAI when a key is set, otherwise from an extractive fallback. Every answer carries `[n]` citations.
- **Confidence gate:** a low retrieval score or an off-topic question goes to the `/handoffs` queue instead of producing a made-up answer.
- **Embeddable chat widget** served at `/`.
- Docker, CI (ruff + pytest on 3.11/3.12) and a health check.

## Quick start
```bash
pip install -e ".[dev]"
KB_DIR=data/kb uvicorn ragbot.api:app --reload      # open http://localhost:8000
# or the CLI
support-rag-bot ingest data/kb
support-rag-bot ask "How long do refunds take?"
```

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/ingest` | multipart upload of `.md/.txt/.pdf` |
| POST | `/chat` | `{question, session_id}` → `{text, citations, confidence, handoff, latency_ms}` |
| GET | `/handoffs` | questions waiting for a human |
| GET | `/health` | liveness + chunk count |

## Configuration
| Env var | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | — | which LLM to use; offline mode if neither is set |
| `EMBEDDINGS` | auto | `offline` forces the hashing embedder |
| `MIN_SCORE` | `0.12` | retrieval score below which the bot hands off |
| `RAGBOT_DB` | `ragbot.db` | SQLite path |
| `KB_DIR` | — | folder to ingest at startup |

## Architecture
```
docs ─► ingest (heading-aware chunks) ─► embedder ─► SQLite vectors
question ─► embed ─► top-k cosine ─► confidence gate ─► LLM w/ numbered context ─► cited answer
                                          └──────► handoff queue
```

## Tests
`pytest -q` runs 7 tests covering chunking, de-duplication, retrieval accuracy, citations, handoff and the API, all offline.

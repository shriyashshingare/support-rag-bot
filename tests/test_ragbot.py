import os
from pathlib import Path

os.environ["LLM_PROVIDER"] = "offline"
os.environ["EMBEDDINGS"] = "offline"
os.environ["RAGBOT_DB"] = ":memory:"
os.environ["KB_DIR"] = str(Path(__file__).parents[1] / "data" / "kb")

from fastapi.testclient import TestClient

from ragbot.answer import answer
from ragbot.ingest import chunk_text, load_directory
from ragbot.store import HashingEmbedder, VectorStore

KB = Path(os.environ["KB_DIR"])


def store() -> VectorStore:
    s = VectorStore(":memory:", HashingEmbedder())
    s.add(load_directory(KB))
    return s


def test_chunking_keeps_sections():
    chunks = chunk_text("# A\n\nfirst para\n\n## B\n\nsecond para", "x.md")
    assert [c.section for c in chunks] == ["A", "B"]


def test_long_paragraph_is_split():
    chunks = chunk_text("word " * 600, "x.md", max_chars=500, overlap=0)
    assert len(chunks) >= 5 and all(len(c.text) <= 520 for c in chunks)


def test_dedup_on_reingest():
    s = store()
    n = s.count()
    assert s.add(load_directory(KB)) == 0 and s.count() == n


def test_retrieval_finds_right_section():
    hits = store().search("how long does a refund take", k=1)
    assert hits[0].chunk.section == "How refunds work"


def test_answer_has_citation():
    a = answer(store(), "How long does express shipping take?")
    assert not a.handoff and "1 to 2 business days" in a.text
    assert a.citations and a.citations[0]["source"] == "shipping.md"


def test_off_topic_goes_to_human():
    a = answer(store(), "What is the airspeed velocity of a swallow?")
    assert a.handoff


def test_api_roundtrip():
    from ragbot.api import app
    c = TestClient(app)
    assert c.get("/health").json()["chunks"] > 0
    r = c.post("/chat", json={"question": "how do I cancel my subscription"}).json()
    assert "billing.md" in [x["source"] for x in r["citations"]]
    c.post("/chat", json={"question": "zzqx unrelated gibberish", "session_id": "s1"})
    assert c.get("/handoffs").json()[-1]["session_id"] == "s1"
    assert c.post("/ingest", files={"files": ("a.exe", b"x")}).status_code == 415

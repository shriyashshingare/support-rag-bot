"""CLI: `support-rag-bot ingest ./kb` then `support-rag-bot ask "question"`."""
import argparse
import json
from pathlib import Path

from .answer import answer
from .ingest import load_directory
from .store import VectorStore


def main() -> None:
    ap = argparse.ArgumentParser(prog="support-rag-bot")
    ap.add_argument("--db", default="ragbot.db")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").add_argument("directory", type=Path)
    sub.add_parser("ask").add_argument("question")
    args = ap.parse_args()
    store = VectorStore(args.db)
    if args.cmd == "ingest":
        print(f"added {store.add(load_directory(args.directory))} chunks; total {store.count()}")
    else:
        print(json.dumps(answer(store, args.question).__dict__, indent=2))


if __name__ == "__main__":
    main()

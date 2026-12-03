import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .config import Settings, load_environment
from .embedding import Embedder
from .pipeline import build_index
from .storage import Store
from .tools import PlaceTools, SCHEMAS
from .vector import VectorStore


def load_json(value):
    return json.loads(Path(value[1:]).read_text() if value.startswith("@") else value)


def main():
    load_environment()
    parser = argparse.ArgumentParser(description="Local Qdrant POI retrieval and Ollama embeddings")
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--collection")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check Ollama metadata and a real batch embedding")
    ingest = sub.add_parser("ingest", help="Import the prepared POI corpus into SQLite")
    ingest.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    index = sub.add_parser("index", help="Embed and persist vectors; safe to resume")
    index.add_argument("--batch-size", type=int, default=32)
    index.add_argument("--concurrency", type=int, default=2, help="Concurrent HTTP embedding batches (1..8); local writes remain serial")
    index.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None, help="Force a terminal progress bar, or --no-progress for JSON batch logs (default: auto-detect terminal)")
    index.add_argument("--max-chunks", type=int, help="Partial build for transport checks; not a searchable full index")
    sub.add_parser("status", help="Inspect stored counts and Qdrant completeness")
    sub.add_parser("tools", help="Print two Agent-facing tool definitions")
    call = sub.add_parser("call", help="Call a tool using a JSON object or @file.json")
    call.add_argument("name", choices=[s["name"] for s in SCHEMAS])
    call.add_argument("arguments")
    call.add_argument("--scope", help="Application-owned scope JSON or @file.json")
    call.add_argument("--compact", action="store_true", help="Print the grouped model-facing result with short evidence IDs")
    from .qa_cli import add_qa_commands, run_qa
    add_qa_commands(sub)
    args = parser.parse_args()
    settings = Settings()
    if args.runtime_dir:
        settings = replace(settings, runtime_dir=args.runtime_dir, qdrant_path=args.runtime_dir / "qdrant")
    if args.data_dir:
        settings.data_dir = args.data_dir
    if args.collection:
        settings.collection = args.collection
    try:
        if args.command in ("ask","chat"):
            run_qa(args,settings)
            return
        elif args.command == "tools":
            result = SCHEMAS
        elif args.command == "call":
            with PlaceTools(settings, scope=load_json(args.scope) if args.scope else None) as tools:
                result = tools.call(args.name, load_json(args.arguments))
                if args.compact:
                    from .evidence import EvidenceLedger
                    ledger = EvidenceLedger()
                    ledger.register(args.name, result)
                    result = ledger.new_evidence()
        elif args.command == "index":
            if args.batch_size < 1 or args.batch_size > 128 or (args.max_chunks is not None and args.max_chunks < 1):
                raise ValueError("batch-size must be 1..128; max-chunks must be positive")
            settings.batch_size = args.batch_size
            settings.concurrency = args.concurrency
            settings.progress = args.progress
            result = build_index(settings, args.max_chunks)
        else:
            store = Store(settings.db_path)
            try:
                if args.command == "ingest":
                    result = store.ingest(settings.data_dir, settings.chunk_chars, settings.chunk_overlap, progress=args.progress)
                elif args.command == "doctor":
                    embedder = Embedder(settings, store)
                    try:
                        model = embedder.check_model()
                        vectors = embedder.embed(["A quiet cafe with Wi-Fi.", "The library opens at nine."])
                        result = {"model": model, "batch_dimensions": [len(v) for v in vectors],
                                  "qdrant_mode": "local_disk", "qdrant_path": str(settings.qdrant_path)}
                    finally:
                        embedder.close()
                elif args.command == "status":
                    result = store.stats()
                    result["last_index_run"] = store.meta("last_index_run")
                    try:
                        vector = VectorStore(settings)
                    except RuntimeError as exc:
                        if "already accessed" not in str(exc):
                            raise
                        result["qdrant"] = {"path": str(settings.qdrant_path), "busy": True,
                                            "message": "Another process holds the local Qdrant directory; SQLite counts above are readable."}
                    else:
                        try:
                            info = vector.info()
                            result["qdrant"] = {"path": str(settings.qdrant_path), "collection": settings.collection,
                                                "points": info.points_count if info else 0,
                                                "manifest": vector.manifest() if info else None}
                        finally:
                            vector.close()
            finally:
                store.close()
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (Exception, KeyboardInterrupt) as exc:
        message = ("Interrupted; trajectory saved." if args.command in ("ask","chat") else "Interrupted; completed batches and embedding cache are preserved. Re-run index to resume.") if isinstance(exc, KeyboardInterrupt) else str(exc)
        print(f"Error: {message}", file=sys.stderr)
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)


if __name__ == "__main__":
    main()

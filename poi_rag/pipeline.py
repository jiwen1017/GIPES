import json
import time
import shlex
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from tqdm import tqdm

from .embedding import Embedder
from .storage import Store
from .vector import VectorStore


def build_index(settings, max_chunks=None):
    if not 1 <= settings.concurrency <= 8 or not 1 <= settings.batch_size <= 128:
        raise ValueError("concurrency must be 1..8 and batch_size must be 1..128")
    if max_chunks is not None and max_chunks < 1:
        raise ValueError("max_chunks must be positive")
    store = Store(settings.db_path)
    embedder = Embedder(settings, store)
    vector = None
    pool = None
    progress = None
    started = time.monotonic()
    try:
        if not store.meta("dataset"):
            command = shlex.join(["uv", "run", "python", "main.py", "--runtime-dir", str(settings.runtime_dir),
                                  "--data-dir", str(settings.data_dir), "ingest"])
            raise ValueError(f"No original-record import found in {settings.db_path.resolve()}. First run: {command}")
        model = embedder.check_model()
        embedder.embed(["POI retrieval embedding dimension check."])
        embedder.pin()
        vector = VectorStore(settings)
        marker = vector.ensure(model, store.meta("dataset"))
        processed = 0
        scheduled = 0
        after = 0
        total = store.stats()["chunks"]
        initial = store.conn.execute("SELECT count(*) FROM uploaded WHERE collection_token=?", (marker["token"],)).fetchone()[0]
        progress = tqdm(total=total, initial=initial, desc="Indexing vectors", unit="chunk", dynamic_ncols=True,
                        miniters=1, disable=None if settings.progress is None else not settings.progress,
                        postfix={"concurrency": settings.concurrency})
        pool = ThreadPoolExecutor(max_workers=settings.concurrency, thread_name_prefix="poi-embed")
        futures = {}
        exhausted = False
        while futures or not exhausted:
            while not exhausted and len(futures) < settings.concurrency:
                n = settings.batch_size if max_chunks is None else min(settings.batch_size, max_chunks-scheduled)
                if n <= 0:
                    exhausted = True
                    break
                rows = store.pending(marker["token"], n, after)
                if not rows:
                    exhausted = True
                    break
                scheduled += len(rows)
                after = rows[-1]["point_id"]
                texts = dict.fromkeys(row["text"] for row in rows)
                cached = {text: store.cached(model["digest"], text) for text in texts}
                missing = [text for text, embedding in cached.items() if embedding is None]
                future = pool.submit(embedder.fetch, missing)
                futures[future] = (rows, cached, missing, time.monotonic())
            if not futures:
                break
            ready, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in ready:
                rows, cached, missing, embedding_started = futures.pop(future)
                vectors = future.result()
                embedding_seconds = time.monotonic()-embedding_started
                # All cache writes and all Qdrant access stay on the calling thread.
                embedder.check_model()
                with store.conn:
                    for text, embedding in zip(missing, vectors):
                        store.cache(model["digest"], text, embedding)
                        cached[text] = embedding
                points = []
                for row in rows:
                    payload = {"kind": "chunk", "evidence_id": row["evidence_id"], "review_id": row["review_id"],
                               "source_type": row["source_type"], "place_id": row["place_id"],
                               "category": row["category_group"], "split": row["split"], "chunk_index": row["chunk_index"]}
                    if row["lat"] is not None and row["lon"] is not None:
                        payload["location"] = {"lat": row["lat"], "lon": row["lon"]}
                    points.append({"id": row["point_id"], "vector": cached[row["text"]], "payload": payload})
                upload_started = time.monotonic()
                vector.upsert(points)
                upload_seconds = time.monotonic()-upload_started
                with store.conn:
                    store.conn.executemany("INSERT OR IGNORE INTO uploaded VALUES (?,?)", [(marker["token"], r["point_id"]) for r in rows])
                processed += len(rows)
                progress.update(len(rows))
                done = store.conn.execute("SELECT count(*) FROM uploaded WHERE collection_token=?", (marker["token"],)).fetchone()[0]
                if progress.disable:
                    print(json.dumps({"uploaded": done, "total": total, "this_run": processed,
                                      "concurrency": settings.concurrency, "embedding_s": round(embedding_seconds, 2),
                                      "write_s": round(upload_seconds, 2), "elapsed_s": round(time.monotonic()-started, 1)}, ensure_ascii=False), flush=True)
        remaining = store.pending(marker["token"], 1)
        if not remaining:
            embedder.check_model()
            vector.complete(marker, total)
        result = {"complete": not bool(remaining), "processed_this_run": processed, "total_chunks": total,
                  "collection": settings.collection, "model": model, "concurrency": settings.concurrency,
                  "elapsed_s": round(time.monotonic()-started, 1)}
        with store.conn:
            store.set_meta("last_index_run", result)
        return result
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        if progress is not None:
            progress.close()
        if vector:
            vector.close()
        embedder.close()
        store.close()

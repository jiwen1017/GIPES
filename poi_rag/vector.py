"""Persistent local on-disk Qdrant vector store."""

import uuid
import numpy as np

from qdrant_client import QdrantClient, models

MANIFEST_ID = "00000000-0000-0000-0000-000000000001"


class VectorStore:
    def __init__(self, settings):
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(settings.qdrant_path))
        self.collection = settings.collection

    def close(self):
        self.client.close()

    def info(self):
        if not self.client.collection_exists(self.collection):
            return None
        return self.client.get_collection(self.collection)

    def manifest(self):
        points = self.client.retrieve(self.collection, [MANIFEST_ID], with_payload=True, with_vectors=False)
        return points[0].payload if points else None

    def ensure(self, model, dataset):
        info = self.info()
        if info is None:
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(size=model["dimensions"], distance=models.Distance.COSINE))
            info = self.info()
        params = info.config.params.vectors
        if not isinstance(params, models.VectorParams) or params.size != model["dimensions"] or params.distance != models.Distance.COSINE:
            raise ValueError("Existing Qdrant collection uses incompatible vectors")
        expected = {"model": model, "dataset": dataset}
        marker = self.manifest()
        if marker:
            if marker.get("identity") != expected:
                raise ValueError("Qdrant collection model/dataset mismatch; choose a new collection")
        else:
            if info.points_count:
                raise ValueError("Refusing to use a nonempty collection without a POI manifest")
            marker = {"kind": "manifest", "identity": expected, "token": str(uuid.uuid4()), "complete": False}
            vector = [0.0] * model["dimensions"]
            vector[0] = 1.0
            self.upsert([{"id": MANIFEST_ID, "vector": vector, "payload": marker}])
        return marker

    def check_identity(self, model, dataset):
        if not self.info():
            raise ValueError("Qdrant collection not built; run `uv run python main.py index`")
        marker = self.manifest()
        if not marker or marker.get("identity") != {"model": model, "dataset": dataset}:
            raise ValueError("Qdrant model/dataset mismatch")
        if not marker.get("complete"):
            raise ValueError("Qdrant index is incomplete; resume the index command before searching")
        return marker

    def upsert(self, points):
        self.client.upsert(self.collection, [models.PointStruct.model_validate(p) for p in points], wait=True)

    def complete(self, marker, expected_chunks):
        count = self.client.count(self.collection, count_filter=models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchValue(value="chunk"))]), exact=True).count
        if count != expected_chunks:
            raise ValueError(f"Qdrant contains {count} chunks, expected {expected_chunks}; do not use this index")
        self.client.set_payload(self.collection, {**marker, "complete": True, "chunks": count}, points=[MANIFEST_ID], wait=True)

    def query(self, vector, filters, limit):
        points = self.client.query_points(self.collection, query=vector, query_filter=models.Filter.model_validate(filters), limit=limit, with_payload=True, with_vectors=False).points
        return [{"id": str(p.id), "score": p.score, "payload": p.payload} for p in points]

    def rank_candidates(self, vector, candidates, batch_size=256):
        """Retrieve explicit IDs and score only these vectors, in bounded batches."""
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if query.ndim != 1 or not np.isfinite(query).all() or not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid query vector")
        query = query/norm
        grouped, scored = {}, 0
        iterator = iter(candidates)
        while True:
            batch = []
            for _ in range(batch_size):
                row = next(iterator, None)
                if row is None:
                    break
                batch.append(row)
            if not batch:
                break
            ids = [r["point_id"] for r in batch]
            points = self.client.retrieve(self.collection, ids, with_payload=False, with_vectors=True)
            by_id = {p.id: p.vector for p in points}
            if set(by_id) != set(ids):
                raise ValueError("Candidate vectors missing from Qdrant; rebuild or verify the index")
            vectors = np.asarray([by_id[pid] for pid in ids], dtype=np.float32)
            if vectors.shape != (len(batch), len(query)) or not np.isfinite(vectors).all():
                raise ValueError("Candidate vector dimensions/values are invalid")
            norms = np.linalg.norm(vectors, axis=1)
            if np.any(norms <= 0) or not np.isfinite(norms).all():
                raise ValueError("Invalid candidate vector norm")
            scores = np.clip((vectors @ query)/norms, -1, 1)
            scored += len(batch)
            for row, score in zip(batch, scores):
                rid, eid, value = row["review_id"], row["evidence_id"], float(score)
                item = grouped.setdefault(rid, {"review_id":rid, "place_id":row["place_id"], "score":value, "matches":{}})
                item["score"] = max(item["score"], value)
                item["matches"][eid] = max(item["matches"].get(eid, -float("inf")), value)
        ranked = sorted(grouped.values(), key=lambda r:(-r["score"], r["review_id"]))
        for item in ranked:
            matches = sorted(item.pop("matches").items(), key=lambda pair:(-pair[1], pair[0]))
            item["matched_evidence_ids"] = [eid for eid, _ in matches]
        return ranked, scored

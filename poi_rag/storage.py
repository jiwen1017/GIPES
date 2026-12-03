"""Original records, lossless source links, chunks and resumable embedding cache."""

from array import array
import json
import math
from pathlib import Path
import sqlite3
import uuid
from tqdm import tqdm

from .geo import bounding_box, category_values, ranges, within

STORAGE_FORMAT = 1
UNSUPPORTED_STORAGE = "Unsupported index storage format. Import into a new runtime directory."
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS places (
 place_id TEXT PRIMARY KEY, name TEXT NOT NULL, lat REAL, lon REAL,
 category_group TEXT NOT NULL, split TEXT NOT NULL, raw_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS reviews (
 review_id TEXT PRIMARY KEY, place_id TEXT NOT NULL REFERENCES places(place_id),
 raw_json TEXT NOT NULL, source_file TEXT NOT NULL, source_line INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS reviews_place ON reviews(place_id);
CREATE TABLE IF NOT EXISTS sources (
 evidence_id TEXT PRIMARY KEY, review_id TEXT NOT NULL REFERENCES reviews(review_id),
 source_type TEXT NOT NULL, text TEXT NOT NULL, time_ms INTEGER);
CREATE INDEX IF NOT EXISTS sources_review ON sources(review_id);
CREATE TABLE IF NOT EXISTS chunks (
 point_id INTEGER PRIMARY KEY, evidence_id TEXT NOT NULL REFERENCES sources(evidence_id),
 chunk_index INTEGER NOT NULL, text TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(evidence_id);
CREATE TABLE IF NOT EXISTS embedding_cache (
 model_revision TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL,
 PRIMARY KEY(model_revision, text)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS uploaded (
 collection_token TEXT NOT NULL, point_id INTEGER NOT NULL,
 PRIMARY KEY(collection_token, point_id));
CREATE INDEX IF NOT EXISTS places_location ON places(lat,lon);
CREATE INDEX IF NOT EXISTS places_category_location ON places(category_group,lat,lon);
CREATE TABLE IF NOT EXISTS place_types (
 place_id TEXT NOT NULL REFERENCES places(place_id), value TEXT NOT NULL,
 PRIMARY KEY(value,place_id));
CREATE TABLE IF NOT EXISTS place_chunks (
 place_id TEXT NOT NULL REFERENCES places(place_id), point_id INTEGER NOT NULL REFERENCES chunks(point_id),
 PRIMARY KEY(place_id,point_id));
CREATE UNIQUE INDEX IF NOT EXISTS place_chunks_point ON place_chunks(point_id);
"""


def read_dataset(conn):
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_schema WHERE type='table' AND name IN ('meta', 'chunks')")}
    if "chunks" in tables:
        columns = {row[1]: row[2] for row in conn.execute("PRAGMA table_info(chunks)")}
        if columns.get("point_id") != "INTEGER":
            raise ValueError(UNSUPPORTED_STORAGE)
    if "meta" not in tables:
        return None
    row = conn.execute("SELECT value FROM meta WHERE key='dataset'").fetchone()
    if row is None:
        return None
    dataset = json.loads(row[0])
    if not isinstance(dataset, dict) or dataset.get("storage_format") != STORAGE_FORMAT:
        raise ValueError(UNSUPPORTED_STORAGE)
    return dataset


def split_text(text, size=2400, overlap=200):
    """Character-bounded overlapping chunks; exact original text stays in sources."""
    if size < 64 or not 0 <= overlap < size:
        raise ValueError("chunk size must be >=64 and 0 <= overlap < size")
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n", ". ", " "):
                boundary = text.rfind(sep, start + size // 2, end)
                if boundary >= 0:
                    end = boundary + len(sep)
                    break
        yield text[start:end]
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


class Store:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=60)
        self.conn.row_factory = sqlite3.Row
        try:
            read_dataset(self.conn)
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.executescript(SCHEMA)
        except Exception:
            self.conn.close()
            raise

    def close(self):
        self.conn.close()

    def meta(self, key):
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self, key, value):
        self.conn.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value, ensure_ascii=False)))

    def stats(self):
        result = {table: self.conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("places", "reviews", "sources", "chunks", "embedding_cache", "uploaded")}
        result["dataset"] = self.meta("dataset")
        result["model"] = self.meta("model")
        return result

    def _place_types(self, place_id, raw):
        self.conn.executemany("INSERT OR IGNORE INTO place_types VALUES (?,?)",
                              [(place_id, value.casefold()) for value in (raw.get("category") or []) if isinstance(value, str)])

    @staticmethod
    def _jsonl(path):
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected an object in {path.name}:{number}")
                yield value

    def _insert_source(self, eid, rid, kind, text, time_ms, place_id, chunk_chars, overlap):
        self.conn.execute("INSERT INTO sources VALUES (?,?,?,?,?)", (eid, rid, kind, text, time_ms))
        for i, chunk in enumerate(split_text(text, chunk_chars, overlap)):
            embedded = ("Customer review: " if kind == "review" else "Owner response: ") + chunk
            pid = self.conn.execute(
                "INSERT INTO chunks(evidence_id,chunk_index,text) VALUES (?,?,?)", (eid, i, embedded)
            ).lastrowid
            self.conn.execute("INSERT INTO place_chunks VALUES (?,?)", (place_id, pid))

    def ingest(self, data_dir, chunk_chars=2400, overlap=200, progress=None):
        data_dir = Path(data_dir).resolve()
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        files = manifest["files"]
        expected_files = ("pois.json", "reviews.jsonl", "sources.jsonl")
        if not isinstance(files, list) or len(files) != len(expected_files) or any(name not in files for name in expected_files):
            raise ValueError("Expected pois.json, reviews.jsonl, and sources.jsonl in the import manifest. Run prepare_corpus.py first.")
        inputs = {}
        for filename in files:
            target = (data_dir / filename).resolve()
            if not target.is_relative_to(data_dir):
                raise ValueError(f"Manifest file escapes data directory: {filename}")
            stat = target.stat()
            inputs[filename] = {"bytes": stat.st_size}
            if filename != "sources.jsonl":
                inputs[filename]["modified_ns"] = stat.st_mtime_ns
        config = {"path": str(data_dir), "inputs": inputs, "counts": manifest["counts"],
                  "chunk_chars": chunk_chars, "overlap": overlap}
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            previous = self.meta("dataset")
            if previous:
                if previous["config"] != config:
                    raise ValueError("Corpus or chunk configuration changed; use a new runtime directory and collection")
                return self.stats()
            if self.conn.execute("SELECT 1 FROM places LIMIT 1").fetchone():
                raise ValueError("Nonempty original-record store without a dataset identity; use a new runtime")
            pois = json.loads((data_dir / "pois.json").read_text(encoding="utf-8"))
            for p in pois:
                if p.get("place_id", p["gmap_id"]) != p["gmap_id"]:
                    raise ValueError("place_id and gmap_id must identify the same original place")
                split = p.get("split") or "unassigned"
                lat, lon = p.get("latitude"), p.get("longitude")
                for v, bound in ((lat, 90), (lon, 180)):
                    if v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > bound):
                        raise ValueError(f"Invalid location: {p['gmap_id']}")
                self.conn.execute("INSERT INTO places VALUES (?,?,?,?,?,?,?)",
                                  (p["gmap_id"], p["name"], lat, lon, p["group"], split, json.dumps(p, ensure_ascii=False)))
                self._place_types(p["gmap_id"], p)
            self._ingest_jsonl(data_dir, manifest, chunk_chars, overlap, progress)
            actual = self.stats()
            counts = manifest["counts"]
            if any(actual[key] != counts[key] for key in ("places", "reviews", "sources")):
                raise ValueError("Imported counts differ from manifest")
            source_counts = dict(self.conn.execute("SELECT source_type,count(*) FROM sources GROUP BY source_type"))
            if source_counts.get("reply", 0) != counts["owner_replies"] or source_counts.get("review", 0) != counts["reviews"]:
                raise ValueError("Imported review/reply source counts differ from manifest")
            self.set_meta("dataset", {"storage_format": STORAGE_FORMAT, "id": str(uuid.uuid4()), "config": config})
        return self.stats()

    def _ingest_jsonl(self, data_dir, manifest, chunk_chars, overlap, progress):
        counts = manifest["counts"]
        review_places = {row["place_id"]: row["category_group"] for row in self.conn.execute("SELECT place_id,category_group FROM places")}
        for r in tqdm(self._jsonl(data_dir/"reviews.jsonl"), total=counts["reviews"], desc="Importing reviews", unit="review", disable=not progress if progress is not None else None):
            pid, rid = r["gmap_id"], r["review_id"]
            if pid not in review_places or r.get("group", review_places.get(pid)) != review_places.get(pid):
                raise ValueError(f"Invalid review/place join: {rid}")
            self.conn.execute("INSERT INTO reviews VALUES (?,?,?,?,?)",
                              (rid, pid, json.dumps(r, ensure_ascii=False), r["source_file"], r["source_line"]))
        for s in tqdm(self._jsonl(data_dir/"sources.jsonl"), total=counts["sources"], desc="Importing sources and chunks", unit="source", disable=not progress if progress is not None else None):
            eid, rid, kind = s["evidence_id"], s["review_id"], s["source_type"]
            row = self.conn.execute("SELECT * FROM reviews WHERE review_id=?", (rid,)).fetchone()
            if row is None or row["place_id"] != s["place_id"] or kind not in {"review", "reply"} or eid != f"{rid}:{kind}":
                raise ValueError(f"Invalid source/review/place join: {eid}")
            original = json.loads(row["raw_json"])
            part = original if kind == "review" else original.get("resp") or {}
            if s.get("text") != part.get("text") or s.get("time_ms") != part.get("time") or not isinstance(s.get("text"), str) or not s["text"].strip():
                raise ValueError(f"Source differs from original review/response: {eid}")
            if (s["source_file"], s["source_line"]) != (row["source_file"], row["source_line"]):
                raise ValueError(f"Source provenance mismatch: {eid}")
            if kind == "reply" and s.get("parent_evidence_id") != f"{rid}:review":
                raise ValueError(f"Invalid reply parent: {eid}")
            self._insert_source(eid, rid, kind, s["text"], s.get("time_ms"), s["place_id"], chunk_chars, overlap)

    def select_places(self, *filters):
        """Intersect every filter at place level; exact distance follows SQL bounding boxes."""
        clauses, values, geo = [], [], []
        for f in filters:
            for key, column in (("place_ids", "p.place_id"), ("allowed_place_ids", "p.place_id"), ("categories", "p.category_group"), ("splits", "p.split")):
                if f.get(key) is not None:
                    items = category_values(f[key]) if key == "categories" else f[key]
                    if not items:
                        return []
                    clauses.append(column+" IN ("+",".join("?" for _ in items)+")")
                    values.extend(items)
            if f.get("place_types") is not None:
                types = [s.casefold() for s in f["place_types"]]
                if not types:
                    return []
                clauses.append("EXISTS (SELECT 1 FROM place_types t WHERE t.place_id=p.place_id AND t.value IN ("+",".join("?" for _ in types)+"))")
                values.extend(types)
            for constraint in ranges(f):
                geo.append(constraint)
                low, high, longitude = bounding_box(constraint["center"], constraint["radius_m"])
                clauses.append("p.lat BETWEEN ? AND ?")
                values.extend([low, high])
                clauses.append("("+" OR ".join("p.lon BETWEEN ? AND ?" for _ in longitude)+")")
                values.extend(x for pair in longitude for x in pair)
        sql = "SELECT p.* FROM places p"+(" WHERE "+" AND ".join(clauses) if clauses else "")+" ORDER BY p.place_id"
        return [p for p in self.conn.execute(sql, values) if all(within({"lat":p["lat"], "lon":p["lon"]}, c) for c in geo)]

    def candidate_chunks(self, place_ids):
        # Limit the number of bound place IDs per query.
        for start in range(0, len(place_ids), 400):
            batch = place_ids[start:start+400]
            yield from self.conn.execute("SELECT pc.point_id,pc.place_id,s.review_id,s.evidence_id FROM place_chunks pc JOIN chunks c USING(point_id) JOIN sources s USING(evidence_id) WHERE pc.place_id IN ("+",".join("?" for _ in batch)+") ORDER BY pc.point_id", batch)

    def cached(self, model_revision, text):
        row = self.conn.execute("SELECT vector FROM embedding_cache WHERE model_revision=? AND text=?", (model_revision, text)).fetchone()
        if not row:
            return None
        a = array("f")
        a.frombytes(row[0])
        return a.tolist()

    def cache(self, model_revision, text, vector):
        self.conn.execute("INSERT OR REPLACE INTO embedding_cache VALUES (?,?,?)",
                          (model_revision, text, array("f", vector).tobytes()))

    def pending(self, token, limit, after=0):
        return self.conn.execute("""
        SELECT c.*,s.review_id,s.source_type,r.place_id,p.category_group,p.split,p.lat,p.lon
        FROM chunks c JOIN sources s USING(evidence_id)
        JOIN reviews r USING(review_id) JOIN places p USING(place_id)
        WHERE c.point_id>? AND NOT EXISTS(SELECT 1 FROM uploaded u WHERE u.collection_token=? AND u.point_id=c.point_id)
        ORDER BY c.point_id LIMIT ?""", (after, token, limit)).fetchall()

    def bundle(self, review_id):
        row = self.conn.execute("SELECT r.*,p.name,p.lat,p.lon,p.category_group,p.split FROM reviews r JOIN places p USING(place_id) WHERE review_id=?", (review_id,)).fetchone()
        if row is None:
            raise ValueError(f"Missing original review: {review_id}")
        sources = []
        for s in self.conn.execute("SELECT * FROM sources WHERE review_id=? ORDER BY source_type DESC", (review_id,)):
            item = {"evidence_id": s["evidence_id"], "place_id": row["place_id"], "source_type": s["source_type"],
                    "text": s["text"], "time_ms": s["time_ms"],
                    "source_file": row["source_file"], "source_line": row["source_line"]}
            if s["source_type"] == "reply":
                item["parent_evidence_id"] = f"{review_id}:review"
            sources.append(item)
        return {"review_id": review_id, "place_id": row["place_id"], "place_name": row["name"],
                "categories": [row["category_group"]], "split": row["split"],
                "location": {"lat": row["lat"], "lon": row["lon"]}, "sources": sources}

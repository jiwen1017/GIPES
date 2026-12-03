import math

from .http import JSONClient


class Embedder:
    def __init__(self, settings, store):
        self.model = settings.model
        self.store = store
        self.http = JSONClient(settings.ollama_url, timeout=180)
        self.identity = None

    def close(self):
        self.http.close()

    def check_model(self):
        tags = self.http.request("GET", "/api/tags")
        model = next((m for m in tags.get("models", []) if m.get("name") == self.model or m.get("model") == self.model), None)
        if not model or not model.get("digest"):
            raise ValueError(f"Model {self.model!r} not installed on embedding server")
        show = self.http.request("POST", "/api/show", body={"model": self.model})
        info = show.get("model_info", {})
        dimensions = next((v for k, v in info.items() if k.endswith(".embedding_length")), None)
        context = next((v for k, v in info.items() if k.endswith(".context_length")), None)
        if not isinstance(dimensions, int) or dimensions < 1:
            raise ValueError("Embedding dimensions missing from Ollama model metadata")
        identity = {"name": self.model, "digest": model["digest"], "dimensions": dimensions,
                    "context_length": context, "embedding_format": 1}
        if self.identity is not None and self.identity != identity:
            raise ValueError("Embedding model changed during this session; the batch was not cached")
        pinned = self.store.meta("model")
        if pinned and identity != pinned:
            raise ValueError("Embedding model/version changed. Use a new runtime directory and collection.")
        self.identity = identity
        return identity

    def pin(self):
        if self.identity is None:
            self.check_model()
        with self.store.conn:
            self.store.set_meta("model", self.identity)

    def embed(self, texts):
        if not texts:
            return []
        if self.identity is None:
            self.check_model()
        key = self.identity["digest"]
        cached = {text: self.store.cached(key, text) for text in dict.fromkeys(texts)}
        missing = [text for text, vector in cached.items() if vector is None]
        if missing:
            vectors = self.fetch(missing)
            self.check_model()
            with self.store.conn:
                for text, vector in zip(missing, vectors):
                    self.store.cache(key, text, vector)
                    cached[text] = vector
        return [cached[text] for text in texts]

    def fetch(self, texts):
        """Network/validation only. Safe for pool workers; never touches SQLite/Qdrant."""
        if not texts:
            return []
        if self.identity is None:
            raise ValueError("Check model identity before dispatching embedding workers")
        data = self.http.request("POST", "/api/embed", body={
            "model": self.model, "input": texts, "truncate": False,
            "keep_alive": "30m", "options": {"num_ctx": self.identity["context_length"] or 8192},
        })
        vectors = data.get("embeddings", [])
        if len(vectors) != len(texts):
            raise ValueError("Embedding response count mismatch; no batch was cached")
        for vector in vectors:
            if len(vector) != self.identity["dimensions"] or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector):
                raise ValueError("Invalid embedding dimension/value")
            if sum(x*x for x in vector) <= 0:
                raise ValueError("Embedding service returned a zero vector")
        return vectors

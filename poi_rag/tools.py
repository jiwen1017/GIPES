"""The only two Agent-facing tools: get_place_details and search_comment."""

from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator

from .config import Settings
from .embedding import Embedder
from .storage import Store
from .vector import VectorStore
from .geo import distance_m, ranges

SCHEMAS = json.loads(Path(__file__).with_name("tool_schemas.json").read_text())
VALIDATORS = {s["name"]: Draft202012Validator(s["parameters"]) for s in SCHEMAS}


def normalize_arguments(name, arguments):
    """Treat an empty optional merchant filter as omitted in spatial discovery.

    Keep required IDs and all other filters intact. Validation still rejects
    missing/invalid ranges, so normalization cannot turn this into a global query.
    """
    args = deepcopy(arguments)
    if name == "search_comment" and isinstance(args, dict) and args.get("place_ids") == []:
        has_range = (args.get("center") is not None and args.get("radius_m") is not None) or args.get("geo_constraints")
        if has_range:
            args.pop("place_ids")
    return args


class PlaceTools:
    def __init__(self, settings=None, *, scope=None):
        self.settings = settings or Settings()
        self.store = Store(self.settings.db_path)
        self.vector = None
        self.embedder = None
        self.scope = dict(scope or {})
        unknown = set(self.scope) - {"center", "radius_m", "min_radius_m", "min_inclusive", "geo_constraints", "categories", "place_types", "allowed_place_ids", "splits"}
        if unknown:
            self.close()
            raise ValueError(f"Unknown application scope fields: {sorted(unknown)}")
        scope_schema = {"type": "object", "properties": {
            **{k: SCHEMAS[1]["parameters"]["properties"][k] for k in ("center", "radius_m", "min_radius_m", "min_inclusive", "geo_constraints", "categories", "place_types")},
            "allowed_place_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "splits": {"type": "array", "items": {"enum": ["train", "validation", "test"]}, "minItems": 1},
        }, "dependentRequired": {"center": ["radius_m"], "radius_m": ["center"], "min_radius_m":["center","radius_m"], "min_inclusive":["min_radius_m"]}}
        try:
            Draft202012Validator(scope_schema).validate(self.scope)
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.vector:
            self.vector.close()
        if self.embedder:
            self.embedder.close()
        self.store.close()

    def call(self, name, arguments):
        if name not in VALIDATORS:
            raise ValueError(f"Unknown tool: {name}")
        arguments = normalize_arguments(name, arguments)
        VALIDATORS[name].validate(arguments)
        return getattr(self, name)(**arguments)

    def _allowed(self, p):
        return bool(self.store.select_places({"place_ids":[p["place_id"]]}, self.scope))

    def get_place_details(self, place_ids, fields=None):
        if not self.store.meta("dataset"):
            raise ValueError("Dataset not imported; run the ingest command")
        args = {"place_ids": place_ids}
        if fields is not None:
            args["fields"] = fields
        VALIDATORS["get_place_details"].validate(args)
        fields = fields or ["name", "address", "location", "categories"]
        found, missing = [], []
        for pid in place_ids:
            p = self.store.conn.execute("SELECT * FROM places WHERE place_id=?", (pid,)).fetchone()
            if p is None or not self._allowed(p):
                missing.append(pid)
                continue
            raw = json.loads(p["raw_json"])
            values = {"name": raw.get("name"), "address": raw.get("address"),
                      "location": {"lat": p["lat"], "lon": p["lon"]} if p["lat"] is not None and p["lon"] is not None else None,
                      "categories": raw.get("category"), "hours": raw.get("hours"), "facilities": raw.get("MISC"),
                      "price": raw.get("price"), "rating": raw.get("avg_rating"), "review_count": raw.get("num_of_reviews")}
            found.append({"place_id": pid, "evidence_id": f"poi:{pid}:metadata",
                          "place_name": values["name"], "location": values["location"], "categories": values["categories"],
                          "fields": {f: values[f] for f in fields},
                          "source": {"file": "pois.json", "source_lines": raw.get("source_lines", []), "url": raw.get("url")},
                          "split": p["split"]})
        return {"places": found, "not_found_or_outside_scope": missing}

    def _search_scope(self, args):
        constraints = [deepcopy(c) for f in (args, self.scope) for c in ranges(f)]
        view = {"ranges": {f"R{i+1}": c for i, c in enumerate(constraints)}}
        filters = {k: deepcopy(args[k]) for k in ("place_ids", "categories", "place_types") if k in args}
        fixed = {k: deepcopy(self.scope[k]) for k in ("allowed_place_ids", "categories", "place_types", "splits") if k in self.scope}
        if filters:
            view["filters"] = filters
        if fixed:
            view["fixed_filters"] = fixed
        return view

    def search_comment(self, query, place_ids=None, center=None, radius_m=None, categories=None, top_n=6,
                       place_types=None, min_radius_m=None, min_inclusive=None, geo_constraints=None):
        args = {"query": query, "top_n": top_n}
        args.update({k: v for k, v in {"place_ids": place_ids, "center": center, "radius_m": radius_m, "categories": categories,
                                     "place_types":place_types, "min_radius_m":min_radius_m, "min_inclusive":min_inclusive,
                                     "geo_constraints":geo_constraints}.items() if v is not None})
        args = normalize_arguments("search_comment", args)
        VALIDATORS["search_comment"].validate(args)
        place_ids = args.get("place_ids")
        if not query.strip():
            raise ValueError("query must contain non-whitespace text")
        if not self.store.meta("dataset"):
            raise ValueError("Dataset not imported; run the ingest command")
        search_scope = self._search_scope(args)
        candidates = self.store.select_places(args, self.scope)
        place_types_by_id = {p["place_id"]: json.loads(p["raw_json"]).get("category") for p in candidates}
        selected_places = [p["place_id"] for p in candidates]
        base_retrieval = {"method":"dense_cosine", "execution":"place_prefilter_then_exact_cosine",
                          "candidate_places":len(selected_places), "scored_chunks":0, "candidate_chunks":0,
                          "scope_applied":self.scope, "review_reply_grouped":True,
                          "merchant_diversification":place_ids is None, "no_result_does_not_prove_absence":True}
        if not selected_places:
            return {"query":query,"search_scope":search_scope,"results":[],"returned":0,"top_n":top_n,
                    "empty_reason":"no_places_in_scope","retrieval":{**base_retrieval,"index_checked":False}}
        if self.embedder is None:
            self.embedder = Embedder(self.settings, self.store)
        model = self.embedder.check_model()
        if self.vector is None:
            self.vector = VectorStore(self.settings)
        marker = self.vector.check_identity(model, self.store.meta("dataset"))
        embedding = self.embedder.embed([query])[0]
        ranked, scored = self.vector.rank_candidates(embedding, self.store.candidate_chunks(selected_places))
        # Regional discovery spreads the first pass across places. ID-specific search is score-only.
        selected, deferred, counts = [], [], Counter()
        if place_ids is None:
            per_place = max(1, math.ceil(top_n / 3))
            for candidate in ranked:
                if counts[candidate["place_id"]] < per_place:
                    selected.append(candidate)
                    counts[candidate["place_id"]] += 1
                else:
                    deferred.append(candidate)
            selected = (selected + deferred)[:top_n]
        else:
            selected = ranked[:top_n]
        results = []
        origin = center or self.scope.get("center")
        for candidate in selected:
            bundle = self.store.bundle(candidate["review_id"])
            bundle.update({k: v for k, v in candidate.items() if k not in ("place_id", "review_id")})
            bundle["distance_m"] = round(distance_m(origin, bundle["location"]), 1) if origin and bundle["location"]["lat"] is not None and bundle["location"]["lon"] is not None else None
            bundle["distances_m"] = {key: round(distance_m(c["center"], bundle["location"]), 1)
                                     for key, c in search_scope["ranges"].items()}
            bundle["place_types"] = place_types_by_id[bundle["place_id"]]
            results.append(bundle)
        return {"query": query, "search_scope":search_scope, "results": results, "returned": len(results), "top_n": top_n,
                **({"empty_reason":"no_comments_found"} if not results else {}),
                "retrieval": {**base_retrieval, "model":model["name"], "model_digest":model["digest"],
                              "scored_chunks":scored, "candidate_chunks":scored, "total_index_chunks":marker["chunks"],
                              "index_checked":True, "index_complete":True}}

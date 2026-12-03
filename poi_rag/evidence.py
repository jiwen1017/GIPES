"""Stable short citation IDs, immutable active snapshots, and paired sources."""

from copy import deepcopy
import json


class EvidenceLedger:
    def __init__(self):
        self.ids = {}
        self.all_sources = {}
        self.active = {}
        self.observations = []
        self.pending = None

    def alias(self, original):
        if original not in self.ids:
            self.ids[original] = f"E{len(self.ids)+1}"
        return self.ids[original]

    def register(self, tool, result):
        groups = []
        if tool == "search_comment":
            for group in result["results"]:
                rows = []
                for source in group["sources"]:
                    item = deepcopy(source)
                    item["evidence_id"] = self.alias(source["evidence_id"])
                    item["place_name"] = group["place_name"]
                    item["location"] = group["location"]
                    for key in ("categories", "place_types", "distance_m", "distances_m"):
                        if key in group:
                            item[key] = deepcopy(group[key])
                    if "search_scope" in result:
                        item["search_scope"] = deepcopy(result["search_scope"])
                    if item.get("parent_evidence_id"):
                        item["parent_evidence_id"] = self.alias(item["parent_evidence_id"])
                    item["original_evidence_id"] = source["evidence_id"]
                    rows.append(item)
                groups.append(rows)
        elif tool == "get_place_details":
            for place in result["places"]:
                original = place["evidence_id"]
                item = {**deepcopy(place),"evidence_id":self.alias(original),"original_evidence_id":original,"source_type":"metadata"}
                groups.append([item])
        new = {s["evidence_id"]:s for group in groups for s in group}
        for eid,source in new.items():
            archived=deepcopy(source)
            if archived.get("source_type")=="metadata" and eid in self.all_sources:
                archived["fields"]={**self.all_sources[eid].get("fields",{}),**archived.get("fields",{})}
            self.all_sources[eid]=archived
        self.pending = self._tool_view(tool, result, new)
        return new, groups

    @staticmethod
    def visible(source):
        keys = ("evidence_id", "source_type", "text", "time_ms", "parent_evidence_id", "fields")
        return {k: deepcopy(source[k]) for k in keys if k in source}

    def _tool_view(self, tool, result, sources):
        view = {"tool": tool, "status": "ok", "places": []}
        if tool == "search_comment":
            view["query"] = result.get("query")
            view["search_scope"] = deepcopy(result.get("search_scope", {"ranges": {}}))
            by_place = {}
            for group in result["results"]:
                pid = group["place_id"]
                if pid not in by_place:
                    place = {"place_id": pid, "name": group["place_name"],
                             "location": deepcopy(group["location"]),
                             "categories": deepcopy(group.get("categories", [])),
                             "distances_m": deepcopy(group.get("distances_m", {})), "evidence": []}
                    if group.get("place_types") is not None:
                        place["place_types"] = deepcopy(group["place_types"])
                    by_place[pid] = place
                    view["places"].append(place)
                for source in group["sources"]:
                    eid = self.ids[source["evidence_id"]]
                    if not any(s["evidence_id"] == eid for s in by_place[pid]["evidence"]):
                        by_place[pid]["evidence"].append(self.visible(sources[eid]))
            if not view["places"]:
                view.update(status="empty", empty_reason=result.get("empty_reason", "no_comments_found"))
        else:
            for row in result["places"]:
                item = sources[self.ids[row["evidence_id"]]]
                fields = deepcopy(item["fields"])
                identity = {"place_id": row["place_id"]}
                for key, raw_key, field in (("name", "place_name", "name"), ("location", "location", "location"),
                                            ("categories", "categories", "categories")):
                    if raw_key in row or field in fields:
                        identity[key] = deepcopy(row.get(raw_key, fields.get(field)))
                        fields.pop(field, None)
                # Identity is shared once per place; the E-ID attributes requested metadata.
                evidence = self.visible(item)
                evidence["fields"] = fields
                identity["evidence"] = [evidence]
                view["places"].append(identity)
            missing = result.get("not_found_or_outside_scope", [])
            if missing:
                view["not_found_or_outside_scope"] = deepcopy(missing)
                view["status"] = "partial" if view["places"] else "empty"
        return view

    def new_evidence(self):
        """Return the current tool result in the evidence selector's input format."""
        return deepcopy(self.pending)

    def context(self):
        return deepcopy(self.observations)

    def append(self, keep, groups, max_chars):
        selected = set(keep)
        proposed = deepcopy(self.active)
        for group in groups:
            if selected.intersection(s["evidence_id"] for s in group):
                for source in group:
                    eid = source["evidence_id"]
                    item = deepcopy(source)
                    if item.get("source_type") == "metadata" and eid in proposed:
                        item["fields"] = {**proposed[eid].get("fields",{}),**item.get("fields",{})}
                    proposed[eid] = item
        observation = deepcopy(self.pending)
        included = {s["evidence_id"] for group in groups
                    if selected.intersection(s["evidence_id"] for s in group) for s in group}
        for place in observation["places"]:
            place["evidence"] = [s for s in place["evidence"] if s["evidence_id"] in included]
        observations = [*self.observations, observation]
        if len(json.dumps(observations,ensure_ascii=False)) > max_chars:
            return False
        self.active = proposed
        # Keep place metadata and computed distances even when the selector drops evidence.
        self.observations = observations
        return True

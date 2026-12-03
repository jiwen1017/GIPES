"""Generate evidence records and an import manifest for the POI corpus."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


DEFAULT_CORPUS = Path(__file__).resolve().parent / "data/corpus"


def write_sources(reviews_path, sources_path):
    counts = {"reviews": 0, "owner_replies": 0, "sources": 0}
    with reviews_path.open(encoding="utf-8") as reviews, sources_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as sources:
        for line in reviews:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["reviews"] += 1
            review_id = row["review_id"]
            for kind, original in (("review", row), ("reply", row.get("resp") or {})):
                review_text = original.get("text")
                if not isinstance(review_text, str) or not review_text.strip():
                    continue
                source = {
                    "evidence_id": f"{review_id}:{kind}",
                    "review_id": review_id,
                    "place_id": row["gmap_id"],
                    "place_alias": row["place_alias"],
                    "source_type": kind,
                    "text": review_text,
                    "time_ms": original.get("time"),
                    "source_file": row["source_file"],
                    "source_line": row["source_line"],
                }
                if kind == "reply":
                    source["parent_evidence_id"] = f"{review_id}:review"
                    counts["owner_replies"] += 1
                sources.write(json.dumps(source, ensure_ascii=False) + "\n")
                counts["sources"] += 1
    return counts


def prepare(directory):
    with (directory / "pois.json").open(encoding="utf-8") as handle:
        places = json.load(handle)
    if not isinstance(places, list):
        raise ValueError("pois.json must contain a list of places")
    files = ["pois.json", "reviews.jsonl", "sources.jsonl"]
    with TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary)
        sources = staged / "sources.jsonl"
        counts = {"places": len(places), **write_sources(directory / "reviews.jsonl", sources)}
        manifest = staged / "manifest.json"
        manifest.write_text(
            json.dumps({"counts": counts, "files": files}, indent=2) + "\n", encoding="utf-8"
        )
        sources.replace(directory / sources.name)
        manifest.replace(directory / manifest.name)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CORPUS)
    args = parser.parse_args()
    try:
        counts = prepare(args.data_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

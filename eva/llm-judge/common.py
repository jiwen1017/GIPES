"""Prepare judge inputs using the evidence shown to the final answer model."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import math
import re
from pathlib import Path


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def file_stamp(path):
    info = path.stat()
    return {'bytes': info.st_size, 'modified_ns': info.st_mtime_ns}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def records(path):
    path = Path(path)
    if path.suffix == '.jsonl':
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    value = json.loads(path.read_text(encoding='utf-8'))
    return value if isinstance(value, list) else [value]


def question_order(row):
    qid = row['question_id']
    return (0, int(qid)) if qid.isdecimal() else (1, qid)


def find_answers(path):
    path = Path(path).resolve()
    if path.is_dir() and (path/'answers').is_dir():
        root, files = path, sorted((path/'answers').glob('*.json'))
    elif path.is_dir():
        root, files = (path.parent if path.name == 'answers' else path), sorted(path.glob('*.json'))
    else:
        root, files = path.parent, [path]
    return root, files


def load_answers(path, trace_root=None):
    root, files = find_answers(path)
    rows = [row for f in files for row in records(f)]
    seen = set()
    for row in rows:
        qid = row.get('question_id')
        if not isinstance(qid, str) or not qid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in qid):
            raise ValueError('Missing or unsafe question_id in answer input')
        if qid in seen:
            raise ValueError(f'Duplicate question_id: {qid}')
        seen.add(qid)
    if not rows:
        raise ValueError('No answer records found')
    return rows, Path(trace_root).resolve() if trace_root else root


def location_equal(a, b):
    try:
        return all(isinstance(a[k], (int, float)) and isinstance(b[k], (int, float))
                   and math.isfinite(a[k]) and math.isfinite(b[k]) and abs(a[k] - b[k]) <= 1e-7 for k in ('lat', 'lon'))
    except (KeyError, TypeError):
        return False


def clean_context(context, include_review_dates=False):
    """Extract model-visible places and evidence from the recorded answer context.

    Strips operational status, timestamps, and redundant broad categories, and
    resolves a search center name only when visible metadata uniquely matches it.
    """
    if not isinstance(context, list):
        raise ValueError('Final answer context is not a list')
    known = [p for observation in context for p in observation.get('places', []) if p.get('location')]
    output = []
    for index, observation in enumerate(context, 1):
        entry = {'round': index, 'tool': observation.get('tool')}
        if 'query' in observation:
            entry['query'] = observation['query']
        ranges = observation.get('search_scope', {}).get('ranges', {})
        if ranges:
            entry['search_ranges'] = {}
            for key, spec in ranges.items():
                item = {k: spec[k] for k in ('center', 'radius_m', 'min_radius_m', 'min_inclusive') if k in spec}
                matches = {p['place_id']: p for p in known if p.get('place_id') and location_equal(p['location'], spec.get('center'))}
                if len(matches) == 1:
                    match = next(iter(matches.values()))
                    item['center_place_id'] = match['place_id']
                    item['center_name'] = match.get('name')
                entry['search_ranges'][key] = item
        filters = {k: v for k, v in observation.get('search_scope', {}).items() if k != 'ranges'}
        if filters:
            entry['search_filters'] = filters
        entry['places'] = []
        for place in observation.get('places', []):
            item = {k: place[k] for k in ('place_id', 'name', 'location', 'distances_m') if k in place}
            if 'place_types' in place:
                item['place_types'] = place['place_types']
            elif 'categories' in place:
                item['categories'] = place['categories']
            # Preserve the exact evidence list shown to the final answer model.
            item['evidence'] = [{k: e[k] for k in ('evidence_id', 'source_type', 'parent_evidence_id', 'text', 'fields') if k in e}
                                for e in place.get('evidence', [])]
            if include_review_dates:
                for source, original in zip(item['evidence'], place.get('evidence', [])):
                    timestamp = original.get('time_ms')
                    if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
                        source['review_date'] = datetime.fromtimestamp(timestamp/1000, tz=timezone.utc).date().isoformat()
            entry['places'].append(item)
        if 'empty_reason' in observation:
            entry['empty_reason'] = observation['empty_reason']
        if 'not_found_or_outside_scope' in observation:
            entry['not_found_or_outside_scope'] = observation['not_found_or_outside_scope']
        output.append(entry)
    return output


def prepare(row, root):
    """Prepare the judge input and locate the trace that supports it."""
    answer = row.get('answer')
    if not isinstance(answer, str) or not answer.strip():
        return None, {'skip_reason': 'no_generated_answer'}
    trace_name = row.get('trace_file')
    if not trace_name:
        raise ValueError('No trace_file: cannot recover the final model context')
    path = Path(trace_name)
    if not path.is_absolute():
        path = root/path
    trace = json.loads(path.read_text(encoding='utf-8'))
    if trace.get('result', {}).get('answer') is not None and trace['result']['answer'] != answer:
        raise ValueError('Answer does not match the selected trace')
    calls = [event for event in trace.get('events', [])
             if event.get('kind') == 'model' and event.get('role') == 'answer_generation']
    if not calls:
        raise ValueError('Trace has no final answer model input')
    data = calls[-1]['input']
    question = data['question']
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Missing question in final answer input')
    # Include review dates only when the question specifies years for reviews or reports.
    needs_dates = bool(re.search(r'\b(?:19|20)\d{2}\b', question) and
                       re.search(r'\b(?:reviews?|reports?|complaints?|accounts?)\b', question, re.I))
    payload = {'question': question, 'retrieved_context': clean_context(data['context'], needs_dates), 'generated_answer': answer}
    return payload, {'trace_path': str(path.resolve()), 'trace_stat': file_stamp(path)}

#!/usr/bin/env python3
"""Run batch spatial QA evaluation with concurrent model calls and saved traces."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
import traceback

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from poi_rag.agent import AgentRunner
from poi_rag.config import AgentSettings, Settings, load_environment
from poi_rag.storage import read_dataset
from poi_rag.tools import PlaceTools

DEFAULT_DATA = ROOT / 'data/test.jsonl'
SCHEMA = 'spatial_qa_run'
SAFE_ID = re.compile(r'^[A-Za-z0-9_-]+$')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def origin_for(row):
    origin = row.get('origin')
    if not isinstance(origin, dict):
        raise ValueError(f"{row['question_id']}: missing origin metadata")
    lat, lon = origin.get('lat'), origin.get('lon')
    if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)) or not math.isfinite(lat) or not math.isfinite(lon) or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"{row['question_id']}: invalid origin coordinates")
    if not isinstance(origin.get('place_id'), str) or not origin['place_id']:
        raise ValueError(f"{row['question_id']}: missing origin place ID")
    return {'place_id': origin['place_id'], 'lat': lat, 'lon': lon}


def public_input(row):
    qid = row['question_id']
    question = row.get('question')
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f'{qid}: missing question text')
    if not isinstance(row.get('type'), str) or not row['type'].strip():
        raise ValueError(f'{qid}: missing question type')
    origin = origin_for(row)
    reviews = row.get('supplied_reviews', [])
    if not isinstance(reviews, list) or any(not isinstance(text, str) for text in reviews):
        raise ValueError(f'{qid}: invalid supplied reviews')
    if reviews:
        question += '\n\nReview(s) supplied in the question:\n' + json.dumps(reviews, ensure_ascii=False)
    named = row.get('mentioned_place_ids', [])
    if not isinstance(named, list) or any(not isinstance(place_id, str) or not place_id for place_id in named):
        raise ValueError(f'{qid}: invalid named place IDs')
    context = {'center': {'lat': origin['lat'], 'lon': origin['lon']}, 'radius_m': 3000,
               'place_ids': list(dict.fromkeys([origin['place_id'], *named]))}
    return question, context


class ReadOnlyStore:
    """Per-question connection for the Agent's metadata and known-place lookups."""
    def __init__(self, db_path):
        self.conn = sqlite3.connect(Path(db_path).resolve().as_uri() + '?mode=ro', uri=True, timeout=60)
        self.conn.row_factory = sqlite3.Row

    def meta(self, key):
        row = self.conn.execute('SELECT value FROM meta WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def close(self):
        self.conn.close()


class SharedRetrieval:
    """Own exactly one SQLite/Qdrant/embedding client in one dedicated thread."""
    def __init__(self, settings):
        self.settings = settings
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='retrieval')
        self.service = None

    def _call(self, name, args):
        if self.service is None:
            self.service = PlaceTools(self.settings)
        return self.service.call(name, args)

    def call(self, name, args):
        return self.executor.submit(self._call, name, args).result()

    def close(self):
        if self.service is not None:
            self.executor.submit(self.service.close).result()
        self.executor.shutdown(wait=True)


class ToolProxy:
    def __init__(self, settings, shared):
        self.store = ReadOnlyStore(settings.db_path)
        self.scope = {}
        self.shared = shared

    def call(self, name, args):
        return self.shared.call(name, args)

    def close(self):
        self.store.close()


def export_retrievals(trace_path, directory):
    """Persist every raw tool result and matching action, including failed calls."""
    if not trace_path.exists():
        return 0
    trace = json.loads(trace_path.read_text(encoding='utf-8'))
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    action = None
    for event in trace.get('events', []):
        if event.get('kind') == 'action':
            action = event
        elif event.get('kind') in ('tool_result', 'tool_error'):
            count += 1
            atomic_json(directory / f'{count:03d}.json', {'action': action, 'event': event})
            action = None
    return count


def process_one(row, settings, options, shared, output):
    qid = row['question_id']
    answer_path = output / 'answers' / f'{qid}.json'
    trace_dir = output / 'traces' / qid
    trace_dir.mkdir(parents=True, exist_ok=True)
    previous = sorted(trace_dir.glob('attempt_*.json'))
    attempt = max([int(p.stem.split('_')[-1]) for p in previous] or [0]) + 1
    trace = trace_dir / f'attempt_{attempt:03d}.json'
    retrieval_dir = output / 'retrievals' / qid / f'attempt_{attempt:03d}'
    started = time.monotonic()
    question, context = public_input(row)
    result = {'question_id': qid, 'type': row['type'], 'question': row['question'],
              'model_input': question, 'initial_search_context': context, 'attempt': attempt,
              'started_utc': utc_now(), 'status': 'error'}
    try:
        proxy = ToolProxy(settings, shared)
        with AgentRunner(settings, options, search_context=context, tools=proxy) as agent:
            answer = agent.ask(question, trace_path=trace)
        result.update(status=('partial' if answer['stop_reason'] in {'tool_error', 'invalid_action', 'invalid_selection', 'context_budget_exhausted', 'repeat_guard'} else 'complete'),
                      answer=answer['answer'], sources=answer['sources'],
                      stop_reason=answer['stop_reason'], tool_calls=answer['tool_calls'])
    except Exception as exc:
        result['error'] = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
    finally:
        result['elapsed_s'] = round(time.monotonic() - started, 3)
        result['finished_utc'] = utc_now()
        result['trace_file'] = str(trace.relative_to(output)) if trace.exists() else None
        try:
            result['retrieval_event_count'] = export_retrievals(trace, retrieval_dir)
        except Exception as exc:
            result['status'] = 'error'
            result['artifact_error'] = f'{type(exc).__name__}: {exc}'
        atomic_json(output / 'attempts' / qid / f'attempt_{attempt:03d}.json', result)
        atomic_json(answer_path, result)
    return result


def aggregate(output, ordered_rows):
    rows = []
    for item in ordered_rows:
        path = output / 'answers' / (item['question_id'] + '.json')
        if path.exists():
            rows.append(json.loads(path.read_text(encoding='utf-8')))
    target = output / 'results.jsonl'
    tmp = target.with_suffix('.jsonl.tmp')
    tmp.write_text(''.join(json.dumps(x, ensure_ascii=False, allow_nan=False) + '\n' for x in rows), encoding='utf-8')
    tmp.replace(target)
    summary = {'selected': len(ordered_rows), 'recorded': len(rows),
               'complete': sum(x['status'] == 'complete' for x in rows),
               'error': sum(x['status'] == 'error' for x in rows),
               'partial': sum(x['status'] == 'partial' for x in rows),
               'missing': len(ordered_rows) - len(rows), 'updated_utc': utc_now()}
    atomic_json(output / 'summary.json', summary)
    return summary


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--runtime-dir', type=Path, help='Use this runtime directory instead of POI_RUNTIME_DIR')
    p.add_argument('--qdrant-path', type=Path)
    p.add_argument('--collection', help='Override POI_COLLECTION')
    p.add_argument('--base-url', help='OpenAI-compatible endpoint; or set POI_LLM_BASE_URL')
    p.add_argument('--model', help='Set the served model ID for all stages')
    p.add_argument('--reasoner-model', help='Override the model for evidence analysis and answer generation')
    p.add_argument('--planner-model', help='Override the model for retrieval planning')
    p.add_argument('--selector-model', help='Override the model for evidence selection')
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--max-retrievals', type=int, default=5)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--timeout', type=float, default=180.0)
    thinking = p.add_mutually_exclusive_group()
    thinking.add_argument('--thinking', dest='thinking', action='store_true', help='Explicitly enable thinking')
    thinking.add_argument('--no-thinking', dest='thinking', action='store_false', help='Explicitly disable thinking')
    p.set_defaults(thinking=None)
    p.add_argument('--limit', type=int, help='Only run the first N questions, for a smoke test')
    p.add_argument('--ids', nargs='+', help='Only run specified question IDs, preserving dataset order')
    p.add_argument('--resume', action='store_true', help='Resume matching run; keep successful results and retry errors')
    p.add_argument('--validate-only', action='store_true', help='Validate input and print counts without contacting services or creating output')
    return p.parse_args()


def main():
    args = parse_args()
    if args.concurrency < 1 or args.max_retrievals < 0 or (args.limit is not None and args.limit < 1):
        raise SystemExit('concurrency and limit must be positive; max-retrievals must be nonnegative')
    load_environment()
    dataset, output = args.dataset.resolve(), args.output_dir.resolve()
    rows = read_jsonl(dataset)
    ids = [x.get('question_id') for x in rows]
    if any(not isinstance(x, str) or not SAFE_ID.fullmatch(x) for x in ids) or len(ids) != len(set(ids)):
        raise SystemExit('Dataset has duplicate or unsafe question IDs')
    if args.ids:
        requested = set(args.ids)
        unknown = requested - set(ids)
        if unknown:
            raise SystemExit(f'Unknown question IDs: {sorted(unknown)}')
        rows = [x for x in rows if x['question_id'] in requested]
    if args.limit is not None:
        rows = rows[:args.limit]
    for row in rows:
        public_input(row)
    if args.validate_only:
        print(json.dumps({'validated_questions': len(rows),
                          'supplied_review_questions': sum(bool(x.get('supplied_reviews')) for x in rows)}, ensure_ascii=False))
        return
    defaults = Settings()
    runtime = (args.runtime_dir or defaults.runtime_dir).resolve()
    qdrant = (args.qdrant_path or (runtime / 'qdrant' if args.runtime_dir else defaults.qdrant_path)).resolve()
    if not (runtime / 'poi.sqlite3').is_file() or not qdrant.is_dir():
        raise SystemExit('Missing runtime SQLite database or Qdrant directory; check --runtime-dir/--qdrant-path')
    settings = replace(defaults, runtime_dir=runtime, qdrant_path=qdrant,
                       **({'collection': args.collection} if args.collection else {}))
    opts = replace(AgentSettings(), max_retrievals=args.max_retrievals, temperature=args.temperature,
                   timeout=args.timeout,
                   **({'enable_thinking': args.thinking} if args.thinking is not None else {}),
                   **({'base_url': args.base_url} if args.base_url else {}),
                   **({'model': args.model, 'reasoner_model': '', 'planner_model': '', 'selector_model': ''} if args.model else {}),
                   **({'reasoner_model': args.reasoner_model} if args.reasoner_model else {}),
                   **({'planner_model': args.planner_model} if args.planner_model else {}),
                   **({'selector_model': args.selector_model} if args.selector_model else {}))
    # No secret is persisted, even when it is set in .env.
    opt_data = asdict(opts)
    opt_data.pop('api_key', None)
    readonly = ReadOnlyStore(settings.db_path)
    try:
        try:
            database_identity = read_dataset(readonly.conn)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if not database_identity:
            raise SystemExit('SQLite database has no imported dataset identity')
        for item in rows:
            origin = origin_for(item)
            found = readonly.conn.execute('SELECT lat, lon FROM places WHERE place_id=?', (origin['place_id'],)).fetchone()
            if (found is None or found['lat'] is None or found['lon'] is None
                    or abs(found['lat'] - origin['lat']) > 1e-7 or abs(found['lon'] - origin['lon']) > 1e-7):
                raise SystemExit(f"{item['question_id']}: origin missing or does not match runtime database")
            _, context = public_input(item)
            for place_id in context['place_ids'][1:]:
                if not readonly.conn.execute('SELECT 1 FROM places WHERE place_id=?', (place_id,)).fetchone():
                    raise SystemExit(f"{item['question_id']}: explicitly named place missing from runtime database")
    finally:
        readonly.close()
    dataset_stat = dataset.stat()
    identity = {'schema': SCHEMA, 'dataset_path': str(dataset),
                'dataset_bytes': dataset_stat.st_size, 'dataset_modified_ns': dataset_stat.st_mtime_ns,
                'selected_ids': [x['question_id'] for x in rows], 'runtime_dir': str(runtime),
                'qdrant_path': str(qdrant), 'collection': settings.collection, 'database_identity': database_identity,
                'embedding_model': settings.model, 'embedding_url': settings.ollama_url,
                'agent_settings': opt_data,
                'input_contract': 'question + origin coordinates/ID + explicitly named place IDs + supplied reviews',
                'retrieval_concurrency': 'one shared serialized local Qdrant worker; model calls may run concurrently'}
    manifest_path = output / 'run_manifest.json'
    if manifest_path.exists():
        if not args.resume:
            raise SystemExit('Output directory already has a run; use --resume or choose a new directory')
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old.get('identity') != identity:
            raise SystemExit('Run settings, dataset, or database differ from the saved run; choose a new output directory')
    else:
        if output.exists() and any(output.iterdir()):
            raise SystemExit('Output directory is not empty and has no run manifest')
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, {'identity': identity, 'created_utc': utc_now(), 'initial_concurrency': args.concurrency})
    pending = []
    for item in rows:
        path = output / 'answers' / (item['question_id'] + '.json')
        if path.exists():
            previous = json.loads(path.read_text(encoding='utf-8'))
            if previous.get('status') == 'complete':
                continue
        pending.append(item)
    print(json.dumps({'selected': len(rows), 'pending': len(pending), 'concurrency': args.concurrency}), flush=True)
    shared = SharedRetrieval(settings)
    counts = {'complete': len(rows) - len(pending), 'partial': 0, 'error': 0}
    progress = tqdm(total=len(rows), initial=counts['complete'], desc='Questions processed',
                    unit='question', dynamic_ncols=True, file=sys.stderr)
    progress.set_postfix(counts, refresh=True)
    try:
        pool = ThreadPoolExecutor(max_workers=args.concurrency, thread_name_prefix='question')
        futures = {}
        try:
            futures = {pool.submit(process_one, row, settings, opts, shared, output): row['question_id'] for row in pending}
            for future in as_completed(futures):
                item = future.result()
                counts[item['status']] += 1
                progress.update(1)
                progress.set_postfix(counts, refresh=False)
                tqdm.write(json.dumps({'question_id': item['question_id'], 'status': item['status'],
                                       'stop_reason': item.get('stop_reason'), 'elapsed_s': item['elapsed_s']}, ensure_ascii=False), file=sys.stdout)
        except KeyboardInterrupt:
            for future in futures:
                future.cancel()
            print('Interrupted: cancelling queued questions; waiting for active calls to finish.', file=sys.stderr, flush=True)
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    finally:
        progress.close()
        shared.close()
        print(json.dumps(aggregate(output, rows), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

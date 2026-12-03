#!/usr/bin/env python3
"""Score each saved answer with one judge request per dimension."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
try:
    import fcntl
except ImportError:
    fcntl = None
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator
from tqdm import tqdm
from common import atomic_json, compact, load_answers, prepare, question_order
from prompts import DIMENSIONS, DIMENSION_SCHEMAS, SCORE_SCHEMA, SYSTEM_PROMPTS

ROOT = Path(__file__).resolve().parents[2]
SCORES_VALIDATOR = Draft202012Validator(SCORE_SCHEMA)
DIMENSION_VALIDATORS = {name: Draft202012Validator(schema) for name, schema in DIMENSION_SCHEMAS.items()}


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_score(value, validator):
    error = next(validator.iter_errors(value), None)
    if error is not None:
        raise ValueError(error.message[:500])


def parse_score(text, dimension):
    if not isinstance(text, str):
        raise ValueError('Judge returned no text')
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)[:-3].strip()
    value = json.loads(text, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'Invalid number {x}')))
    validate_score(value, DIMENSION_VALIDATORS[dimension])
    return value


def usage_stats(usage):
    usage = usage if isinstance(usage, dict) else {}
    cached = usage.get('prompt_tokens_details') or {}
    cached = cached.get('cached_tokens') if isinstance(cached, dict) else None
    if cached is None:
        cached = usage.get('prompt_cache_hit_tokens')
    def num(value):
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
    return {k: num(v) for k, v in {
        'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': usage.get('completion_tokens'),
        'total_tokens': usage.get('total_tokens'), 'cached_prompt_tokens': cached}.items()}


def score_dimension(dimension, payload, client, config, log_path):
    body = {'model': config['model'], 'temperature': config['temperature'], 'max_tokens': config['max_tokens'],
            'stream': False, 'messages': [{'role': 'system', 'content': SYSTEM_PROMPTS[dimension]},
                                         {'role': 'user', 'content': payload}]}
    if config['json_mode']:
        body['response_format'] = {'type': 'json_object'}
    if config['thinking'] is not None:
        if urlsplit(config['base_url']).hostname == 'api.deepseek.com':
            body['thinking'] = {'type': 'enabled' if config['thinking'] else 'disabled'}
        else:
            body['chat_template_kwargs'] = {'enable_thinking': config['thinking']}
    log = {'dimension': dimension, 'request': body, 'started_utc': now()}
    started = time.monotonic()
    try:
        response = client.post('chat/completions', json=body)
        log['http_status'] = response.status_code
        if response.is_error:
            detail = response.text
            secret = client.headers.get('Authorization', '').removeprefix('Bearer ').strip()
            if secret:
                detail = detail.replace(secret, '[REDACTED]')
            log['error_response'] = detail[:4000]
            raise ValueError(f'Judge HTTP {response.status_code}: {detail[:500]}')
        data = response.json()
        log.update(response=data, usage=usage_stats(data.get('usage')))
        choices = data.get('choices') or []
        if not choices:
            raise ValueError('Judge returned no choices')
        choice = choices[0]
        if choice.get('finish_reason') == 'length':
            raise ValueError('Judge output reached max_tokens; no truncated score accepted')
        log['assessment'] = parse_score(choice.get('message', {}).get('content'), dimension)
    except Exception as exc:
        log['error'] = f'{type(exc).__name__}: {exc}'
    log['elapsed_s'] = round(time.monotonic() - started, 3)
    atomic_json(log_path, log)
    return log


def score_one(entry, client, config, output):
    qid, payload = entry['question_id'], entry['payload']
    started = time.monotonic()
    result_path = output/'scores'/f'{qid}.json'
    result = {k: entry[k] for k in ('question_id', 'type', 'source_execution_status', 'source_stop_reason', 'provenance')}
    result.update(started_utc=now(), status='error')
    if payload is None:
        result.update(status=entry['preparation_status'], reason=entry['preparation_reason'], elapsed_s=0)
        atomic_json(result_path, result)
        return result
    attempts_dir = output/'attempts'/qid
    directory = attempts_dir/'attempt_001'
    directory.mkdir(parents=True)
    atomic_json(output/'inputs'/f'{qid}.json', payload)

    message = compact(payload)
    scores = {}
    errors = {}
    calls = []
    for number, dimension in enumerate(DIMENSIONS, 1):
        log = score_dimension(dimension, message, client, config, directory/f'call_{number:03d}.json')
        calls.append({k: log[k] for k in ('dimension', 'elapsed_s', 'usage', 'error', 'http_status') if k in log})
        if 'error' in log:
            errors[dimension] = log['error']
        else:
            scores[dimension] = log['assessment']
            result['judge_model'] = log['response'].get('model', config['model'])
    if errors:
        result['errors'] = errors
    else:
        result.update(status='scored', scores=scores)
    result.update(attempt=1, calls=calls, elapsed_s=round(time.monotonic()-started, 3), finished_utc=now())
    atomic_json(attempts_dir/'attempt_001.json', result)
    atomic_json(result_path, result)
    return result


def collect(output, entries):
    rows = []
    for entry in entries:
        path = output/'scores'/f"{entry['question_id']}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding='utf-8')))
    target = output/'scores.jsonl'
    temp = target.with_suffix('.jsonl.tmp')
    temp.write_text(''.join(compact(x)+'\n' for x in rows), encoding='utf-8')
    temp.replace(target)
    summary = {'selected': len(entries), 'recorded': len(rows), 'missing': len(entries)-len(rows),
               'statuses': dict(Counter(x['status'] for x in rows)), 'updated_utc': now()}
    atomic_json(output/'progress.json', summary)
    return summary


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', '--input-path', type=Path, required=True, help='Experiment directory, answers directory, or results.jsonl')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--trace-root', type=Path, help='Base for relative trace_file paths; normally detected from input')
    p.add_argument('--base-url', '--baseurl', default=os.environ.get('JUDGE_BASE_URL'))
    p.add_argument('--model', default=os.environ.get('JUDGE_MODEL'))
    p.add_argument('--api-key', '--key', default=os.environ.get('JUDGE_API_KEY', ''))
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--max-tokens', type=int, default=4096)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--timeout', type=float, default=180.0)
    thinking = p.add_mutually_exclusive_group()
    thinking.add_argument('--thinking', dest='thinking', action='store_true', help='Explicitly enable thinking')
    thinking.add_argument('--no-thinking', dest='thinking', action='store_false', help='Explicitly disable thinking')
    p.set_defaults(thinking=None)
    p.add_argument('--json-mode', action='store_true', help='Send response_format=json_object when supported by the service')
    p.add_argument('--limit', type=int)
    p.add_argument('--validate-only', action='store_true', help='Prepare and validate all selected inputs, without writing outputs or calling the model')
    return p.parse_args()


def main():
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env', override=False)
    args = arguments()
    if args.concurrency < 1 or args.max_tokens < 1 or args.timeout <= 0 or (args.limit is not None and args.limit < 1):
        raise SystemExit('Concurrency, max-tokens, timeout and limit must be positive')
    raw, trace_root = load_answers(args.input, args.trace_root)
    raw.sort(key=question_order)
    if args.limit:
        raw = raw[:args.limit]
    entries = []
    for row in raw:
        entry = {'question_id': row['question_id'], 'type': row.get('type', 'unknown'),
                 'source_execution_status': row.get('status'), 'source_stop_reason': row.get('stop_reason')}
        try:
            payload, provenance = prepare(row, trace_root)
            entry.update(payload=payload, provenance=provenance, preparation_status='skipped',
                         preparation_reason=provenance.get('skip_reason'))
        except Exception as exc:
            entry.update(payload=None, provenance={}, preparation_status='input_error',
                         preparation_reason=f'{type(exc).__name__}: {exc}')
        entries.append(entry)
    prepared = Counter('ready' if e['payload'] is not None else e['preparation_status'] for e in entries)
    print(compact({'selected': len(entries), 'preparation': dict(prepared)}), flush=True)
    if args.validate_only:
        return 2 if prepared['input_error'] else 0
    if not args.base_url or not args.model:
        raise SystemExit('Provide --base-url and --model, or set JUDGE_BASE_URL and JUDGE_MODEL')
    base_url = args.base_url.rstrip('/') + '/'
    config = {'base_url': base_url, 'model': args.model, 'max_tokens': args.max_tokens,
              'temperature': args.temperature, 'timeout': args.timeout,
              'thinking': args.thinking, 'json_mode': args.json_mode}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Acquire a non-blocking lock on POSIX systems to prevent concurrent writes
    # to the same output directory.
    with (output/'.score.lock').open('a+') as lock:
        if fcntl is not None:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit('Another scoring process is writing this output directory')
        if any(p.name != '.score.lock' for p in output.iterdir()):
            raise SystemExit('Use a new or empty output directory for each scoring run')
        identity = {'schema': 'spatial_judge_per_dimension', 'source': str(args.input.resolve()), 'config': config,
                    'inputs': [{k: v for k, v in e.items() if k != 'payload'} for e in entries]}
        atomic_json(output/'judge_manifest.json', {'identity': identity, 'created_utc': now(), 'initial_concurrency': args.concurrency})
        headers = {'Authorization': 'Bearer '+args.api_key} if args.api_key else {}
        limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
        counts = Counter()
        with httpx.Client(base_url=base_url, headers=headers, timeout=args.timeout, limits=limits, trust_env=False) as client:
            pool = ThreadPoolExecutor(max_workers=args.concurrency)
            futures = []
            with tqdm(total=len(entries), desc='Questions scored', unit='question', dynamic_ncols=True) as bar:
                try:
                    futures = [pool.submit(score_one, entry, client, config, output) for entry in entries]
                    for future in as_completed(futures):
                        result = future.result()
                        counts[result['status']] += 1
                        bar.update(1)
                        bar.set_postfix({k: counts[k] for k in ('scored', 'error', 'skipped', 'input_error')}, refresh=False)
                except KeyboardInterrupt:
                    for future in futures:
                        future.cancel()
                    raise
                finally:
                    pool.shutdown(wait=True, cancel_futures=True)
                    print(compact(collect(output, entries)), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

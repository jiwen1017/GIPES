#!/usr/bin/env python3
"""Summarize validated judge scores, coverage, and recorded usage without model calls."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from common import atomic_json, records
from prompts import DIMENSIONS
from score import SCORES_VALIDATOR, usage_stats, validate_score



LEVEL_TYPES = {
    'L1': ('spatial_basic', 'single_condition', 'single_multi_condition', 'candidate_comparison'),
    'L2': ('two_place_chain', 'two_place_multi_condition'),
    'L3': ('three_place_chain',),
}
AUXILIARY_TYPES = ('different_reports', 'condition_not_satisfied', 'insufficient_evidence')
LEVEL_NAMES = {'L1': 'Single-stop and parallel comparison', 'L2': 'Two-stop chain', 'L3': 'Three-stop chain',
               'Other': 'Unassigned or separate auxiliary types'}


def level_for(typ, auxiliary_in_l1=True):
    for level, types in LEVEL_TYPES.items():
        if typ in types:
            return level
    if auxiliary_in_l1 and typ in AUXILIARY_TYPES:
        return 'L1'
    return 'Other'


def dimension_stats(rows, expected=None):
    scored = [r for r in rows if r.get('status') == 'scored']
    result = {}
    for name in DIMENSIONS:
        values = [r['scores'][name]['score'] for r in scored if r['scores'][name]['score'] is not None]
        normalized = [value / 4.0 for value in values]
        normalized_avg = statistics.mean(normalized) if normalized else None
        avg = statistics.mean(values) if values else None
        result[name] = {'mean_0_to_1': normalized_avg, 'mean_0_to_4': avg,
                        'percent_of_max': normalized_avg*100 if normalized_avg is not None else None,
                        'stddev_0_to_1': statistics.stdev(normalized) if len(normalized)>1 else (0.0 if normalized else None),
                        'valid_n': len(values), 'null_n': len(scored)-len(values),
                        'coverage': len(values)/(expected or len(rows)) if (expected or len(rows)) else None,
                        'stddev': statistics.stdev(values) if len(values)>1 else (0.0 if values else None),
                        'distribution': {str(k): values.count(k) for k in range(5)}}
    return result


def summarize_rows(rows, expected=None, expected_by_type=None, auxiliary_in_l1=True):
    ids = [x['question_id'] for x in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate question IDs in scoring results')
    for row in rows:
        if row.get('status') not in {'scored', 'error', 'input_error', 'skipped'}:
            raise ValueError('Input is not a judge scoring result')
        if row.get('status') == 'scored':
            validate_score(row['scores'], SCORES_VALIDATOR)
    n = len(rows) if expected is None else expected
    if len(rows) > n:
        raise ValueError('More score records than expected inputs')
    by_type = {}
    for typ in sorted({r.get('type', 'unknown') for r in rows} | set(expected_by_type or {})):
        group = [r for r in rows if r.get('type', 'unknown') == typ]
        expected_group = expected_by_type.get(typ, len(group)) if expected_by_type else len(group)
        by_type[typ] = {'expected': expected_group, 'recorded': len(group), 'missing': expected_group-len(group),
                        'statuses': dict(Counter(r['status'] for r in group)),
                        'metrics': dimension_stats(group, expected_group)}
    by_level = {}
    levels = ['L1', 'L2', 'L3']
    type_counts = expected_by_type if expected_by_type is not None else Counter(r.get('type', 'unknown') for r in rows)
    if any(level_for(typ, auxiliary_in_l1) == 'Other' for typ in type_counts):
        levels.append('Other')
    for level in levels:
        group = [r for r in rows if level_for(r.get('type', 'unknown'), auxiliary_in_l1) == level]
        expected_group = sum(count for typ, count in type_counts.items() if level_for(typ, auxiliary_in_l1) == level)
        by_level[level] = {'name': LEVEL_NAMES[level], 'expected': expected_group, 'recorded': len(group),
                           'missing': expected_group-len(group),
                           'statuses': dict(Counter(r['status'] for r in group)),
                           'metrics': dimension_stats(group, expected_group)}
    return {'expected': n, 'recorded': len(rows), 'missing': n-len(rows),
            'statuses': dict(Counter(r.get('status', 'unknown') for r in rows)),
            'metrics': dimension_stats(rows, n), 'by_type': by_type, 'by_level': by_level,
            'grouping': {'level_types': LEVEL_TYPES, 'auxiliary_types': AUXILIARY_TYPES,
                         'auxiliary_types_in_l1': auxiliary_in_l1}}



def usage_summary(rows, root):
    files = sorted((root/'attempts').glob('*/attempt_*/call_*.json')) if root else []
    calls = []
    if files:
        for path in files:
            log = json.loads(path.read_text(encoding='utf-8'))
            usage = log.get('response', {}).get('usage')
            calls.append({'usage': usage_stats(usage), 'elapsed_s': log.get('elapsed_s')})
    else:
        calls = [c for r in rows for c in r.get('calls', [])]
    totals = {}
    for name in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_prompt_tokens'):
        reported = [c.get('usage', {}).get(name) for c in calls]
        values = [v for v in reported if isinstance(v, int) and not isinstance(v, bool)]
        totals[name] = {'reported_total': sum(values) if values else None, 'reporting_calls': len(values),
                        'unreported_calls': len(calls)-len(values)}
    paired = [c['usage'] for c in calls if isinstance(c.get('usage', {}).get('cached_prompt_tokens'), int)
              and isinstance(c.get('usage', {}).get('prompt_tokens'), int)]
    denom = sum(c['prompt_tokens'] for c in paired)
    elapsed = [r['elapsed_s'] for r in rows if isinstance(r.get('elapsed_s'), (int, float))]
    return {'call_scope': 'all saved HTTP calls' if files else 'result summary calls only',
            'recorded_http_calls': len(calls), 'tokens': totals,
            'cache_hit_fraction_on_reporting_calls': sum(c['cached_prompt_tokens'] for c in paired)/denom if denom else None,
            'mean_question_elapsed_s': statistics.mean(elapsed) if elapsed else None}


def load_scores(path, auxiliary_in_l1=True):
    path = path.resolve()
    if path.is_dir() and (path/'scores').is_dir():
        root, files = path, sorted((path/'scores').glob('*.json'))
    elif path.is_dir():
        root, files = (path.parent if path.name == 'scores' else path), sorted(path.glob('*.json'))
    else:
        root, files = path.parent, [path]
    rows = [r for file in files for r in records(file)]
    if not rows:
        raise ValueError(f'No scoring results: {path}')
    if any('question_id' not in row or 'status' not in row for row in rows):
        raise ValueError('Input must contain per-question scoring results, not a manifest or summary')
    manifest = root/'judge_manifest.json'
    expected = None
    expected_by_type = None
    if manifest.exists():
        inputs = json.loads(manifest.read_text(encoding='utf-8'))['identity']['inputs']
        expected = len(inputs)
        expected_by_type = Counter(x.get('type', 'unknown') for x in inputs)
    report = summarize_rows(rows, expected, expected_by_type, auxiliary_in_l1)
    report['usage'] = usage_summary(rows, root)
    report['source'] = str(path)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', '--input-path', type=Path, nargs='+', required=True,
                   help='Scoring output directory, scores directory, or scores.jsonl; multiple runs may be compared')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--auxiliary-types', choices=('l1', 'separate'), default='l1',
                   help='Include different_reports, condition_not_satisfied, and insufficient_evidence in L1 or Other')
    args = p.parse_args()
    reports = []
    for path in args.input:
        reports.append(load_scores(path, auxiliary_in_l1=args.auxiliary_types == 'l1'))
    output = args.output_dir.resolve()

    if any(output == p.resolve() or output == p.resolve().parent for p in args.input):
        raise SystemExit('Choose a separate summary output directory')
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'summary.json', {'scale': [0, 1], 'runs': reports})
    lines = ['| Run | Group | Correctness | Completeness | Spatial constraints |',
             '| --- | --- | ---: | ---: | ---: |']
    for report in reports:
        source = Path(report['source'])
        label = source.parent.name if source.name in ('scores', 'scores.jsonl') else source.name
        groups = [('Overall', report), *report['by_level'].items()]
        for group_name, group in groups:
            means = [group['metrics'][name]['mean_0_to_1'] for name in DIMENSIONS]
            values = ' | '.join(f'{value:.4f}' if value is not None else 'N/A' for value in means)
            lines.append(f'| {label} | {group_name} | {values} |')
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

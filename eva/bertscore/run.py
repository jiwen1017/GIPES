#!/usr/bin/env python3
"""Compute per-question and L1/L2/L3 BERTScore using a local transformer."""
from __future__ import annotations
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'eva' / 'llm-judge'))
from common import atomic_json, file_stamp, find_answers, load_answers, question_order, records
from summarize import level_for

DEFAULT_MODEL = ROOT/'models/bert-large-uncased-whole-word-masking'
DEFAULT_REFERENCES = ROOT/'data/test.jsonl'
METRICS = ('precision', 'recall', 'f1')


def read_references(path):
    rows = records(path)
    refs = {}
    for r in rows:
        qid = r.get('question_id')
        if not qid or qid in refs or not isinstance(r.get('answer'), str) or not r['answer'].strip():
            raise ValueError(f'Invalid or duplicate reference question: {qid}')
        refs[qid] = r
    return refs


def prepare_pairs(answers, refs, tokenizer, max_positions, policy):
    pairs = []
    for answer in answers:
        qid = answer['question_id']
        if qid not in refs:
            raise ValueError(f'{qid}: no reference answer')
        ref = refs[qid]
        if answer.get('type') and answer['type'] != ref.get('type'):
            raise ValueError(f'{qid}: answer and reference types differ')
        candidate = answer.get('answer')
        row = {'question_id': qid, 'type': ref['type'], 'level': level_for(ref['type']),
               'source_status': answer.get('status')}
        if not isinstance(candidate, str) or not candidate.strip():
            row.update(status='skipped', reason='no_generated_answer')
            pairs.append((row, None, None))
            continue
        reference = ref['answer']
        c_len = len(tokenizer.encode(candidate.strip(), add_special_tokens=True, truncation=False, verbose=False))
        r_len = len(tokenizer.encode(reference.strip(), add_special_tokens=True, truncation=False, verbose=False))
        row.update(candidate_tokens=c_len, reference_tokens=r_len,
                   candidate_truncated=c_len > max_positions, reference_truncated=r_len > max_positions)
        if policy == 'skip' and (row['candidate_truncated'] or row['reference_truncated']):
            row.update(status='skipped', reason='exceeds_max_positions')
            pairs.append((row, None, None))
            continue
        row['status'] = 'pending'
        pairs.append((row, candidate, reference))
    return pairs


def summary(rows, expected_ids):
    seen = {r['question_id'] for r in rows}
    result = {'expected': len(expected_ids), 'recorded': len(rows), 'missing': len(set(expected_ids)-seen),
              'statuses': dict(Counter(r['status'] for r in rows)), 'groups': {}}
    for label in ('Overall', 'L1', 'L2', 'L3', 'Other'):
        selected = rows if label == 'Overall' else [r for r in rows if r['level'] == label]
        expected = len(expected_ids) if label == 'Overall' else sum(x['level'] == label for x in expected_ids.values())
        if label == 'Other' and not selected and not expected:
            continue
        scored = [r for r in selected if r['status'] == 'scored']
        untruncated = [r for r in scored if not r['candidate_truncated'] and not r['reference_truncated']]
        def means(seq):
            return {k: statistics.mean(r['scores'][k] for r in seq) if seq else None for k in METRICS}
        result['groups'][label] = {'expected': expected, 'recorded': len(selected),
            'scored': len(scored), 'missing': expected-len(selected), 'skipped': sum(r['status']=='skipped' for r in selected),
            'candidate_truncated': sum(r.get('candidate_truncated',False) for r in scored),
            'reference_truncated': sum(r.get('reference_truncated',False) for r in scored),
            'mean_all_scored': means(scored), 'untruncated_scored': len(untruncated),
            'mean_untruncated_only': means(untruncated)}
    return result


def write_outputs(output, expected):
    rows = []
    for qid in expected:
        path = output/'per_question'/f'{qid}.json'
        if path.exists():
            rows.append(json.loads(path.read_text(encoding='utf-8')))
    tmp = output/'results.jsonl.tmp'
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
    tmp.replace(output/'results.jsonl')
    data = summary(rows, expected)
    atomic_json(output/'summary.json', data)
    lines = ['| Group | Precision | Recall | F1 |', '| --- | ---: | ---: | ---: |']
    for group, g in data['groups'].items():
        means = [g['mean_all_scored'][name] for name in METRICS]
        values = ' | '.join(f'{value:.4f}' if value is not None else 'N/A' for value in means)
        lines.append(f'| {group} | {values} |')
    (output/'summary.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path, help='Experiment run directory, answers directory, or results.jsonl')
    p.add_argument('--references', type=Path, default=DEFAULT_REFERENCES)
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL, help='Path to a local BERT model directory')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--num-layers', type=int, default=24)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--device', default='auto', help='auto, cpu, cuda or mps')
    p.add_argument('--long-text', choices=('truncate','skip'), default='truncate')
    p.add_argument('--limit', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--validate-only', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1 or args.num_layers < 1 or (args.limit is not None and args.limit < 1):
        p.error('batch-size, num-layers and limit must be positive')
    answers, _ = load_answers(args.input)
    answers.sort(key=question_order)
    if args.limit:
        answers = answers[:args.limit]
    refs = read_references(args.references)
    model_path = args.model.resolve()
    if not (model_path/'config.json').is_file():
        raise SystemExit(f'Local model config.json not found in {model_path}. Set --model to the model directory.')
    config = json.loads((model_path/'config.json').read_text())
    max_positions = int(config['max_position_embeddings'])
    if args.num_layers > int(config['num_hidden_layers']):
        raise SystemExit('num-layers exceeds the transformer layer count')
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer
        from tqdm import tqdm
    except ImportError as exc:
        raise SystemExit(f'Missing BERTScore dependencies. Run with `uv run --locked --extra bertscore`: {exc}') from exc
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True, use_fast=False)
    pairs = prepare_pairs(answers, refs, tokenizer, max_positions, args.long_text)
    counts = Counter(r['status'] for r,_,_ in pairs)
    print(json.dumps({'questions':len(pairs),'eligible':counts['pending'],'skipped':counts['skipped'],
                      'candidate_over_limit':sum(r.get('candidate_truncated',False) for r,_,_ in pairs),
                      'reference_over_limit':sum(r.get('reference_truncated',False) for r,_,_ in pairs),
                      'max_positions':max_positions}, ensure_ascii=False),
          file=sys.stdout if args.validate_only else sys.stderr, flush=True)
    if args.validate_only:
        return
    try:
        from bert_score import BERTScorer
    except ImportError as exc:
        raise SystemExit(f'Missing bert-score. Run with `uv run --locked --extra bertscore`: {exc}') from exc
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    weights = next((model_path/n for n in ('model.safetensors','pytorch_model.bin') if (model_path/n).is_file()), None)
    if weights is None:
        raise SystemExit('No local model weights found')
    _, answer_files = find_answers(args.input)
    identity = {'input':str(args.input.resolve()), 'references':str(args.references.resolve()),
                'reference_file':file_stamp(args.references), 'model':str(model_path),
                'model_files':{p.name: file_stamp(p) for p in (model_path/'config.json', weights, model_path/'vocab.txt')},
                'answer_files':{str(p): file_stamp(p) for p in answer_files},
                'num_layers':args.num_layers, 'long_text':args.long_text, 'max_positions':max_positions,
                'idf':False, 'rescale_with_baseline':False, 'use_fast_tokenizer':False,
                'bert_score_distribution_version':importlib.metadata.version('bert-score'),
                'transformers_version':transformers.__version__, 'torch_version':str(torch.__version__),
                'question_ids':[row['question_id'] for row, _, _ in pairs]}
    output=args.output_dir.resolve();manifest=output/'manifest.json'
    if manifest.exists():
        if not args.resume: raise SystemExit('Output exists; use --resume or a new output directory')
        if json.loads(manifest.read_text())['identity'] != identity:raise SystemExit('Input, model, settings or versions changed; use a new output directory')
    else:
        if output.exists() and any(output.iterdir()):raise SystemExit('Output directory is not empty')
        output.mkdir(parents=True,exist_ok=True)
        atomic_json(manifest, {'identity': identity, 'device': device, 'batch_size': args.batch_size})
    expected={r['question_id']:r for r,_,_ in pairs}
    pending=[]
    for row,candidate,reference in pairs:
        dest=output/'per_question'/f"{row['question_id']}.json"
        if dest.exists():continue
        if candidate is None:atomic_json(dest,row)
        else:pending.append((row,candidate,reference))
    if pending:
        scorer=BERTScorer(model_type=str(model_path), num_layers=args.num_layers, batch_size=args.batch_size,
                          device=device, idf=False, rescale_with_baseline=False, use_fast_tokenizer=False)
        try:
            for start in tqdm(range(0,len(pending),args.batch_size),desc='BERTScore',unit='batch'):
                batch=pending[start:start+args.batch_size]
                precision,recall,f1=scorer.score([x[1] for x in batch],[x[2] for x in batch],batch_size=args.batch_size)
                for (row,_,_),pv,rv,fv in zip(batch,precision.tolist(),recall.tolist(),f1.tolist()):
                    row.update(status='scored',scores={'precision':pv,'recall':rv,'f1':fv})
                    atomic_json(output/'per_question'/f"{row['question_id']}.json",row)
        finally:
            write_outputs(output,expected)
    else:
        write_outputs(output,expected)


if __name__ == '__main__':main()

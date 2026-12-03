"""Custom SFT loss scale for POI planner actions and selector IDs."""
import json
import re
from typing import Any

from swift.loss_scale import LossScale, loss_scale_map

_ID = re.compile(r'"E[0-9]+"')


def _top_level_fields(text: str):
    """Return decoded top-level fields and their value character spans.

    Ignore malformed JSON and duplicate keys. JSONDecoder supplies exact value
    boundaries, so nested query strings containing 'action' never get weighted.
    """
    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError('duplicate JSON key')
            out[key] = value
        return out

    try:
        obj = json.loads(text, object_pairs_hook=unique)
        if not isinstance(obj, dict):
            return None
        decoder = json.JSONDecoder(object_pairs_hook=unique)
        pos = 0
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text) or text[pos] != '{':
            return None
        pos += 1
        spans = {}
        while True:
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] == '}':
                break
            key, pos = decoder.raw_decode(text, pos)
            if not isinstance(key, str):
                return None
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos == len(text) or text[pos] != ':':
                return None
            pos += 1
            while pos < len(text) and text[pos].isspace():
                pos += 1
            start = pos
            _, pos = decoder.raw_decode(text, pos)
            spans[key] = (start, pos)
            while pos < len(text) and text[pos].isspace():
                pos += 1
            if pos < len(text) and text[pos] == ',':
                pos += 1
                continue
            if pos < len(text) and text[pos] == '}':
                break
            return None
        return obj, spans
    except (ValueError, TypeError, RecursionError):
        return None


def weighted_spans(context: Any):
    """Find exact target-value spans. Non-target or invalid outputs remain 1x."""
    if not isinstance(context, str):
        return []
    # Some chat templates prepend an empty <think></think> block.
    prefix = re.match(r'\s*<think>\s*</think>\s*', context)
    offset = prefix.end() if prefix else 0
    parsed = _top_level_fields(context[offset:])
    if parsed is None:
        return []
    obj, raw_spans = parsed
    spans = {key: (start + offset, end + offset) for key, (start, end) in raw_spans.items()}
    if set(obj) == {'action'} and obj['action'] == 'answer':
        start, end = spans['action']
        return [(start + 1, end - 1)] if context[start:end] == '"answer"' else []
    if (set(obj) == {'action', 'tool', 'arguments'} and obj['action'] == 'retrieve'
            and isinstance(obj['tool'], str) and isinstance(obj['arguments'], dict)):
        start, end = spans['action']
        return [(start + 1, end - 1)] if context[start:end] == '"retrieve"' else []
    if set(obj) == {'keep'} and isinstance(obj['keep'], list):
        if not all(isinstance(v, str) and re.fullmatch(r'E[0-9]+', v) for v in obj['keep']):
            return []
        start, end = spans['keep']
        matches = list(_ID.finditer(context, start, end))
        if [m.group()[1:-1] for m in matches] != obj['keep']:
            return []
        return [(m.start() + 1, m.end() - 1) for m in matches]
    return []


def split_with_weights(context: Any):
    """Split response into contiguous text chunks with either 1x or 2x scale."""
    spans = weighted_spans(context)
    if not spans:
        return [context], [1.0]
    pieces, scales, pos = [], [], 0
    for start, end in spans:
        if start > pos:
            pieces.append(context[pos:start]); scales.append(1.0)
        pieces.append(context[start:end]); scales.append(2.0)
        pos = end
    if pos < len(context):
        pieces.append(context[pos:]); scales.append(1.0)
    return pieces, scales


class POIDecisionLossScale(LossScale):
    """Keep ms-swift's default response masking and scale target spans 2x."""
    is_binary = False

    def get_loss_scale(self, context, **kwargs):
        return split_with_weights(context)


loss_scale_map['poi_decision_2x'] = POIDecisionLossScale

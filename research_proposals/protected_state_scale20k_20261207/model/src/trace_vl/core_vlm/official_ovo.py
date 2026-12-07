"""Pinned OVO multiple-choice prompts/results, separate from stream inference.

This does not implement FAR or certify an official full-benchmark score. The
upstream substring score and a strict single-letter score are both retained.
"""
from __future__ import annotations

import ast
import hashlib
import math
import re
from collections import defaultdict
from pathlib import Path

from .score_ovo import BACKWARD, REALTIME

REVISION = 'c34093f9a072d93f9e1c6b923446dfba71f4528e'
UPSTREAM_BLOBS = {
    'constant.py': 'b9a03ca03b7e94a93b6fc8173e5b20a9638dbfc1',
    'utils/OVOBench.py': '958b5a60edf3af4b4bc709a312ef605faa85f2b3',
    'utils/OVOBenchScore.py': 'bc40620f343c27d7880c5831d4587b6c4c84c1ba',
}


def git_blob(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()


class OVOMCProtocol:
    """Load the exact upstream template as data, without executing source code."""

    def __init__(self, upstream):
        self.upstream = Path(upstream)
        for name, expected in UPSTREAM_BLOBS.items():
            if git_blob((self.upstream / name).read_bytes()) != expected:
                raise ValueError(f'pinned OVO source changed: {name}')
        tree = ast.parse((self.upstream / 'constant.py').read_text())
        values = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'BR_PROMPT_TEMPLATE' for t in node.targets)]
        if len(values) != 1 or not isinstance(values[0], str):
            raise ValueError('upstream MC template is missing or ambiguous')
        self.template = values[0]

    def prompt(self, question, options):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('a nonempty MC question is required')
        if (not isinstance(options, list) or not 2 <= len(options) <= 26
                or any(not isinstance(v, str) or not v.strip() for v in options)):
            raise ValueError('2..26 nonempty options are required')
        formatted = '; '.join(f'{chr(65 + i)}. {v}' for i, v in enumerate(options)) + ';'
        return self.template.format(question, formatted)

    def inference_record(self, *, question, options, query_time):
        """Free-text native packing avoids adding the old internal MC template.

        The placeholder answer satisfies packing validation only; it is never
        read by the generation forward. Gold is deliberately not an argument.
        """
        if type(query_time) not in (int, float) or not math.isfinite(query_time) or query_time < 0:
            raise ValueError('a finite nonnegative query time is required')
        return {'question': self.prompt(question, options), 'answer_text': 'unused',
                'query_time': query_time}


def _validate_row(row):
    if (not isinstance(row.get('id'), str) or not row['id']
            or row.get('task') not in (*BACKWARD, *REALTIME)
            or not isinstance(row.get('question'), str) or not row['question'].strip()
            or not isinstance(row.get('video'), str) or not row['video']):
        raise ValueError('unique source identity and a supported MC task are required')
    options, gold = row.get('options'), row.get('answer')
    if (not isinstance(options, list) or not 2 <= len(options) <= 26
            or any(not isinstance(v, str) or not v.strip() for v in options)
            or type(gold) is not int or not 0 <= gold < len(options)):
        raise ValueError('invalid MC options/gold')


def result(row, response):
    _validate_row(row)
    if response is not None and not isinstance(response, str):
        raise ValueError('response must be generated text or null')
    return {k: row[k] for k in ('id', 'video', 'task', 'question')} | {
        'response': response, 'ground_truth': chr(65 + row['answer'])}


def summarize(rows, predictions):
    """Exact coverage; null/ambiguous generation stays in the denominator."""
    expected, observed = {}, {}
    for row in rows:
        _validate_row(row)
        if row['id'] in expected:
            raise ValueError('duplicate question')
        expected[row['id']] = row
    for prediction in predictions:
        if prediction['id'] in observed:
            raise ValueError('duplicate prediction')
        observed[prediction['id']] = prediction
    if not expected or expected.keys() != observed.keys():
        raise ValueError('prediction/question coverage differs')
    groups = defaultdict(list)
    bundle = {'backward': [], 'realtime': [], 'forward': []}
    for key, row in expected.items():
        item = result(row, observed[key]['response'])
        response, gold = item['response'], item['ground_truth']
        upstream = int(response is not None and gold in response)
        strict = int(response is not None and re.fullmatch(r'\s*' + gold + r'\s*', response) is not None)
        groups[row['task']].append((upstream, strict))
        bundle['backward' if row['task'] in BACKWARD else 'realtime'].append(item)
    tasks = {task: {'n': len(values), 'upstream_percent': 100 * sum(v[0] for v in values) / len(values),
                    'strict_percent': 100 * sum(v[1] for v in values) / len(values)}
             for task, values in groups.items()}
    macros = {}
    for name, required in (('backward', BACKWARD), ('realtime', REALTIME)):
        macros[name] = {metric: sum(tasks[t][metric] for t in required) / len(required)
                        if all(t in tasks for t in required) else None
                        for metric in ('upstream_percent', 'strict_percent')}
    return {'questions': len(expected), 'per_task': tasks, 'category_macros': macros,
            'upstream_results': bundle, 'upstream_revision': REVISION,
            'official_overall': None, 'scope': 'MC-only; data coverage/context must be declared separately.'}

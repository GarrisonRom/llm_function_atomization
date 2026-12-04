"""Inspect saved MCQ responses using a narrow descriptive format rule.

Only accepts a complete '<ID>: <exact candidate text>' response for the
specified example. This is an exploratory reading, not a replacement scorer.
"""
import collections
import json
import re
from pathlib import Path

root = Path('outputs/experiments/scale_four_operations_v0_1')
def read(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f]

data = read(root / 'data/choose_candidate_validation.jsonl')
base = read(root / 'evaluation/choose/base/predictions.jsonl')
judge = read(root / 'evaluation/choose/cross_judge_sft/predictions.jsonl')
if len(data) != len(base) or len(base) != len(judge):
    raise RuntimeError('Different lengths')

def normalize(row, response):
    text = response.strip()
    ids = row['context']['ids']
    if text in ids:
        return text, 'id_only'
    options = {}
    segment = row['instruction'].rsplit('\nCandidates:\n', 1)
    if len(segment) != 2:
        return None, 'unparsed'
    for line in segment[1].splitlines():
        match = re.fullmatch(r'([A-Z]):\s*(.*)', line.strip())
        if match and match.group(1) in ids:
            options[match.group(1)] = match.group(2)
    match = re.fullmatch(r'([A-Z]):\s*(.*)', text)
    if match and match.group(1) in options and match.group(2) == options[match.group(1)]:
        return match.group(1), 'id_and_exact_candidate'
    return None, 'unparsed'

totals = collections.Counter()
examples = {}
for row, b, j in zip(data, base, judge, strict=True):
    if row['sample_id'] != b['sample_id'] or row['sample_id'] != j['sample_id']:
        raise RuntimeError('Mismatched sample IDs')
    if row['task_kind'] != 'mcq':
        continue
    totals['mcq_n'] += 1
    bid, bf = normalize(row, b['final_output'])
    jid, jf = normalize(row, j['final_output'])
    target = row['context']['answer']
    for name, predicted, fmt in [('base',bid,bf),('judge',jid,jf)]:
        totals[name+'_'+fmt] += 1
        if predicted is not None:
            totals[name+'_recoverable_reference_match'] += int(predicted == target)
            totals[name+'_recoverable_reference_disagree'] += int(predicted != target)
    if bid is not None and jid is not None:
        totals['both_recoverable'] += 1
        if bid == target and jid == target:
            totals['both_correct'] += 1
        elif bid == target:
            totals['base_correct_judge_wrong'] += 1
        elif jid == target:
            totals['base_wrong_judge_correct'] += 1
        else:
            totals['both_wrong'] += 1
    category = ('same_correct' if bid == jid == target else
                'base_correct_judge_wrong' if bid == target and jid is not None and jid != target else
                'base_wrong_judge_correct' if bid is not None and bid != target and jid == target else None)
    if category and category not in examples:
        examples[category] = {'sample_id':row['sample_id'], 'reference':target,
                              'instruction':row['instruction'], 'base_output':b['final_output'],
                              'judge_output':j['final_output'], 'base_score':b['score'], 'judge_score':j['score']}
print('TOTALS', json.dumps(dict(totals), ensure_ascii=False))
for name, example in examples.items():
    print('EXAMPLE', name, json.dumps(example, ensure_ascii=False))

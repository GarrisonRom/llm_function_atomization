#!/usr/bin/env python3
"""Separately assess option-only format and conservatively recognizable choice content.

This development diagnostic was added after inspecting early base predictions.
It does not alter the frozen original evaluator or claim independent ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
MARKERS = ('\nCandidates:\n', '\n候选项:\n', '\n候选项：\n')
CHOICE = re.compile(r'([A-Za-z]|[1-9][0-9]*)\s*[:：]\s*(.+)')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parse_choices(prompt, target):
    markers = [marker for marker in MARKERS if marker in prompt]
    if len(markers) != 1:
        raise ValueError('candidate section missing or ambiguous')
    section = prompt.rsplit(markers[0], 1)[1]
    found = [CHOICE.fullmatch(line) for line in section.splitlines() if line.strip()]
    if any(item is None for item in found) or len(found) < 2:
        raise ValueError('candidate section has unsupported lines')
    choices = {item.group(1): item.group(2) for item in found}
    if len(choices) != len(found) or target.strip() not in [value.strip() for value in choices.values()]:
        raise ValueError('duplicate choice ID or reference missing from choices')
    return choices


def score(choices, target, response):
    if not isinstance(response, str) or not choices:
        raise ValueError('invalid response or candidate set')
    stripped = response.strip()
    possible = set()
    for label, content in choices.items():
        if stripped == content.strip() or stripped == label:
            possible.add(content.strip())
    match = CHOICE.fullmatch(stripped)
    if match and match.group(1) in choices and match.group(2).strip() == choices[match.group(1)].strip():
        possible.add(choices[match.group(1)].strip())
    recognized = len(possible) == 1
    answer = next(iter(possible)) if recognized else None
    return {'candidate_text_only_format': response in choices.values(),
            'exact_reference_match': response == target,
            'choice_content_recognized': recognized,
            'recognized_content_reference_match': (answer == target.strip()) if recognized else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True)
    parser.add_argument('--view', choices=('original', 'reworded'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.mode not in cfg['conditions']:
        raise ValueError('unknown condition')
    run = ROOT / cfg['run_directory']
    reference = ROOT / cfg['data_directory'] / 'development_both_views.jsonl.gz'
    manifest = json.loads((reference.parent / 'manifest.json').read_text(encoding='utf8'))
    if sha(reference) != manifest['files'][reference.name]['sha256']:
        raise ValueError('reference digest mismatch')
    gen = run / ('generation' if args.view == 'original' else 'generation_reworded_v0_1') / args.mode
    result = json.loads((gen / 'result.json').read_text(encoding='utf8'))
    predictions_path = gen / 'predictions.jsonl'
    if (result.get('status') != 'complete' or result.get('mode') != args.mode
            or result.get('data_sha256') != sha(reference)
            or result.get('prediction_sha256') != sha(predictions_path)):
        raise ValueError('incomplete or mismatched prediction file')
    if args.view == 'reworded' and (result.get('view') != 'reworded_v0_1' or result.get('rewording_sha256') != sha(ROOT / 'configs/data/functional_skill_rewording_v0_1.json')):
        raise ValueError('reworded generation provenance mismatch')
    predictions = {}
    with predictions_path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            sample = row['sample_id']
            if sample in predictions or not isinstance(row.get('response'), str):
                raise ValueError('duplicate or invalid prediction')
            predictions[sample] = row['response']
    if len(predictions) != 2600:
        raise ValueError('unexpected prediction count')
    selected = []
    with gzip.open(reference, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['task_family'] == 'source_multiple_choice' and row['operation'] == 'produce':
                selected.append(row)
    if len(selected) != 100 or len({row['sample_id'] for row in selected}) != 100:
        raise ValueError('unexpected multiple-choice Produce subset')
    dest = run / 'supplemental_reworded_v0_1' / args.view / 'produce_option_content' / args.mode
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    buckets = defaultdict(Counter)
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in selected:
            choices = parse_choices(row['prompt'], row['target'])
            metrics = score(choices, row['target'], predictions[row['sample_id']])
            detail = {key: row[key] for key in ('sample_id', 'pair_id', 'split', 'task_family', 'operation',
                       'source_dataset', 'language', 'group_keys', 'material_sha256')}
            detail.update({'metrics': metrics, 'details': {'source_reference_status': 'candidate_unreviewed',
                            'rule': 'only exact candidate text, candidate ID, or ID plus exact candidate text'}})
            out.write(json.dumps(detail, ensure_ascii=False, separators=(',', ':')) + '\n')
            for key in ((row['split'], row['task_family'], row['operation']),
                        (row['split'], row['task_family'], row['operation'], row['source_dataset'], row['language'])):
                for metric, value in metrics.items():
                    counts = buckets[(*key, metric)]
                    counts['applicable'] += 1
                    if value is None:
                        counts['unavailable'] += 1
                    else:
                        counts['measured'] += 1
                        counts['matched' if value else 'not_matched'] += 1
    report = {'status': 'candidate_contract_evaluation_not_human_reviewed', 'samples': len(selected),
              'references_sha256': sha(reference), 'predictions_sha256': sha(predictions_path),
              'evaluator_sha256': sha(Path(__file__)), 'per_sample_sha256': sha(partial / 'per_sample.jsonl'),
              'summary': [{'keys': list(key), **dict(value)} for key, value in sorted(buckets.items())],
              'limitations': ['Post-hoc diagnostic created after early Base examples were inspected; not a prespecified final test.',
                              'Source labels are candidate references and are not independently verified.',
                              'Unrecognized outputs are unknown for content; descriptions and reasoning are not semantically judged.',
                              'Strict format still requires the complete candidate text only.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('PRODUCE_CONTENT_EVALUATED', args.mode, len(selected), flush=True)


if __name__ == '__main__':
    main()

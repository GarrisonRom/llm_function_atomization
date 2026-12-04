#!/usr/bin/env python3
"""Describe instruction, target format and observable labels in candidate data."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
SPLITS = ('candidate_train', 'candidate_validation')
OPS = ('produce', 'judge', 'choose', 'change')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def target_description(target):
    try:
        parsed = json.loads(target)
    except (json.JSONDecodeError, TypeError):
        return 'non_json', None
    if not isinstance(parsed, dict):
        return 'json_non_object', None
    shape = 'json_keys:' + ','.join(sorted(parsed))
    found = [(key, parsed[key]) for key in ('verdict', 'choice', 'decision') if key in parsed]
    if len(found) != 1 or not isinstance(found[0][1], (str, int, float, bool)):
        return shape, None
    return shape, found[0][0] + '=' + str(found[0][1])


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    data = base / 'data'
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['status'] != 'complete_candidate_labels_unreviewed' or manifest['config_sha256'] != digest(CONFIG):
        raise ValueError('candidate data/config mismatch')
    destination = base / 'instruction_template_audit_v1_1'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)

    groups = defaultdict(lambda: {'instructions': Counter(), 'variants': Counter(),
                                  'formats': Counter(), 'labels': Counter()})
    all_ids = set()
    for split in SPLITS:
        info = manifest['files'][split]
        source = data / info['path']
        if digest(source) != info['sha256']:
            raise ValueError('prepared partition hash mismatch: ' + split)
        with gzip.open(source, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                sample_id = row['sample_id']
                if sample_id in all_ids or row['split'] != split or row['operation'] not in OPS:
                    raise ValueError('duplicate or invalid sample: ' + sample_id)
                all_ids.add(sample_id)
                prompt = row['prompt']
                spans = [span for span in row['input_spans'] if span['role'] == 'task_instruction']
                if len(spans) != 1:
                    raise ValueError('expected one instruction span: ' + sample_id)
                span = spans[0]
                start, end = span['start'], span['end']
                if span['field'] != 'prompt' or not (0 <= start < end <= len(prompt)):
                    raise ValueError('invalid instruction span: ' + sample_id)
                instruction = ' '.join(prompt[start:end].split())
                if not instruction:
                    raise ValueError('empty instruction: ' + sample_id)
                shape, label = target_description(row['target'])
                keys = [
                    ('family', split, row['task_family'], row['operation']),
                    ('family_source_language', split, row['task_family'], row['operation'],
                     row['source_dataset'], row['language']),
                ]
                for key in keys:
                    stats = groups[key]
                    stats['instructions'][instruction] += 1
                    stats['variants'][str(row['instruction_variant'])] += 1
                    stats['formats'][shape] += 1
                    stats['labels'][label if label is not None else '(not_available)'] += 1
        print('INSTRUCTION_AUDIT_READ', split, len(all_ids), flush=True)
    if len(all_ids) != manifest['rows']:
        raise ValueError('prepared row count mismatch')

    summaries = []
    for key, stats in sorted(groups.items()):
        n = sum(stats['instructions'].values())
        if any(sum(stats[name].values()) != n for name in ('variants', 'formats', 'labels')):
            raise ValueError('group count mismatch')
        instructions = sorted(stats['instructions'].items(), key=lambda x: (-x[1], x[0]))
        summaries.append({
            'keys': list(key), 'rows': n, 'unique_normalized_instruction_spans': len(instructions),
            'most_frequent_instruction_count': instructions[0][1],
            'most_frequent_instruction': instructions[0][0],
            'instruction_counts': [{'text': text, 'count': count} for text, count in instructions],
            'instruction_variant_counts': dict(sorted(stats['variants'].items())),
            'reference_target_format_counts': dict(sorted(stats['formats'].items())),
            'reference_target_label_counts': dict(sorted(stats['labels'].items())),
        })
    report = {
        'status': 'complete_automatic_candidates_unreviewed', 'samples': len(all_ids),
        'prepared_manifest_sha256': digest(manifest_path), 'config_sha256': digest(CONFIG),
        'audit_script_sha256': digest(Path(__file__)), 'groups': summaries,
        'elapsed_seconds': round(time.monotonic() - started, 2),
        'limitations': [
            'Exact normalized task-instruction repetition does not mean material is duplicated.',
            'Different text can have the same semantics; no semantic template equivalence is claimed.',
            'Targets are dataset references, not model-generated answers or independently reviewed truth.',
            'Only three simple JSON label keys are recognized; unavailable is not a negative label.',
            'Balanced candidate sampling does not represent the original corpus distribution.',
            'No held-out test answers were read.',
        ],
    }
    partial.mkdir(parents=True)
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    print('INSTRUCTION_AUDIT_COMPLETE', len(all_ids), str(destination / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()

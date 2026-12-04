#!/usr/bin/env python3
"""Freeze equal-size focus and random control masks on training targets only.

The control mask is sampled from other unambiguous output tokens. Samples
without a strict focus span, or without enough alternative tokens, are neutral
for BOTH interventions. No development or test references are read.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_training_ordinary_v1_1.json'
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/matched_training_v1_1/span_masks_v1_1'
FOCUS = {'judge': 'conclusion', 'choose': 'decision', 'change': 'modified_content'}
EXCLUDED = {'boundary', 'unknown', 'eos'}
SEED = 'matched-span-control-2026-11-18-v1'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(op, epoch, sid, position):
    return hashlib.sha256('|'.join((SEED, op, str(epoch), sid, str(position))).encode('utf8')).digest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    data = ROOT / cfg['data_directory']
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if DEST.exists() or DEST.with_name(DEST.name + '.partial').exists():
        raise FileExistsError(DEST)
    partial = DEST.with_name(DEST.name + '.partial'); partial.mkdir(parents=True)
    counts, files, stats = Counter(), {}, Counter()
    for op, focus_role in FOCUS.items():
        source = data / f'train_{op}.jsonl.gz'
        if sha(source) != manifest['files'][source.name]['sha256']:
            raise ValueError('training data mismatch')
        with gzip.open(source, 'rt', encoding='utf8') as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) != 2500 or len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError('unexpected training sample count')
        output = partial / f'{op}.jsonl.gz'
        with output.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0, filename='') as zipped:
                for row in rows:
                    if row['operation'] != op or row['split'] != 'candidate_train':
                        raise ValueError('wrong training split or operation')
                    roles = row['tokenized']['target_roles']
                    focus = [i for i, role in enumerate(roles) if role == focus_role]
                    eligible = [i for i, role in enumerate(roles) if role not in EXCLUDED]
                    alternative = [i for i in eligible if roles[i] != focus_role]
                    reason = ('missing_strict_focus' if not focus else
                              'insufficient_alternative_tokens' if len(alternative) < len(focus) else 'eligible')
                    if reason == 'eligible':
                        masks = []
                        for epoch in range(cfg['train_epochs']):
                            control = sorted(alternative, key=lambda i: rank(op, epoch, row['sample_id'], i))[:len(focus)]
                            masks.append({'epoch': epoch, 'focus_indices': focus, 'random_indices': sorted(control),
                                          'eligible_indices': eligible})
                    else:
                        masks = []
                    item = {'sample_id': row['sample_id'], 'pair_id': row['pair_id'], 'operation': op,
                            'task_family': row['task_family'], 'source_dataset': row['source_dataset'],
                            'language': row['language'], 'target_tokens': len(roles), 'focus_role': focus_role,
                            'strict_focus_tokens': len(focus), 'alternative_tokens': len(alternative),
                            'eligibility': reason, 'epoch_masks': masks}
                    zipped.write((json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf8'))
                    key = (op, row['task_family'], row['source_dataset'], row['language'], reason)
                    counts[key] += 1
                    stats[(op, reason)] += 1
        files[output.name] = {'sha256': sha(output), 'rows': len(rows), 'source_sha256': sha(source)}
    report = {'status': 'complete_automatic_spans_unreviewed', 'seed': SEED, 'focus_roles': FOCUS,
              'excluded_roles': sorted(EXCLUDED), 'epochs': cfg['train_epochs'],
              'script_sha256': sha(Path(__file__)), 'training_config_sha256': sha(CONFIG),
              'data_manifest_sha256': sha(manifest_path), 'files': files,
              'samples_by_stratum': [{'keys': list(k), 'count': v} for k, v in sorted(counts.items())],
              'samples_by_operation_and_eligibility': [{'keys': list(k), 'count': v} for k, v in sorted(stats.items())],
              'produce_status': 'not included: current answer role does not identify a narrower focus span',
              'limitations': ['Automatic roles are unreviewed.', 'Focus tokens and random controls can share task format or lexical correlations.',
                              'Neutral samples remain ordinary SFT in both interventions.',
                              'Masks are experimental hypotheses, not validated functional directions.',
                              'No development or final-test data were accessed.']}
    (partial / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, DEST)
    print('SPAN_MASKS_PREPARED', json.dumps(report['samples_by_operation_and_eligibility'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

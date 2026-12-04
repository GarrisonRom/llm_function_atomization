#!/usr/bin/env python3
"""Audit co-occurrence of observable judge and choose target labels per material."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
SPLITS = ('candidate_train', 'candidate_validation')
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def label(row):
    try:
        target = json.loads(row['target'])
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(target, dict):
        return None
    keys = ('verdict',) if row['operation'] == 'judge' else ('choice', 'decision')
    found = [(key, target[key]) for key in keys if key in target]
    if len(found) != 1 or not isinstance(found[0][1], (str, int, float, bool)):
        return None
    return found[0][0] + '=' + str(found[0][1])


def summarize_table(table, n_groups):
    n = sum(table.values())
    judge, choice = Counter(), Counter()
    for (j, c), count in table.items():
        judge[j] += count
        choice[c] += count
    if n:
        information = sum(count / n * math.log(count * n / (judge[j] * choice[c]))
                          for (j, c), count in table.items())
        best_j_to_c = sum(max(table[(j, c)] for c in choice) for j in judge) / n
        best_c_to_j = sum(max(table[(j, c)] for j in judge) for c in choice) / n
        majority_j, majority_c = max(judge.values()) / n, max(choice.values()) / n
    else:
        information = best_j_to_c = best_c_to_j = majority_j = majority_c = None
    return {'groups': n_groups, 'groups_with_both_json_labels': n,
            'groups_without_both_labels': n_groups - n,
            'judge_marginal': dict(sorted(judge.items())), 'choose_marginal': dict(sorted(choice.items())),
            'label_pairs': [{'judge': j, 'choose': c, 'groups': count}
                            for (j, c), count in sorted(table.items())],
            'mutual_information_nats_descriptive': information,
            'in_sample_best_judge_to_choice_mapping_accuracy': best_j_to_c,
            'in_sample_best_choice_to_judge_mapping_accuracy': best_c_to_j,
            'in_sample_majority_judge_rate': majority_j, 'in_sample_majority_choice_rate': majority_c}


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    data = base / 'data'
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['status'] != 'complete_candidate_labels_unreviewed' or manifest['config_sha256'] != sha(CONFIG):
        raise ValueError('candidate data/config mismatch')
    destination = base / 'paired_target_label_audit_v1_1'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    totals, tables, seen_pairs = Counter(), defaultdict(Counter), set()

    def process(rows, split):
        if (len(rows) != 4 or tuple(r['operation'] for r in rows) != OPS
                or any(r['split'] != split or r['pair_id'] != rows[0]['pair_id']
                       or r['task_family'] != rows[0]['task_family']
                       or r['material_sha256'] != rows[0]['material_sha256']
                       or r['group_keys'] != rows[0]['group_keys'] for r in rows)):
            raise ValueError('invalid four-operation group')
        first = rows[0]
        if first['pair_id'] in seen_pairs:
            raise ValueError('duplicate pair ID')
        seen_pairs.add(first['pair_id'])
        j, c = label(rows[1]), label(rows[2])
        keys = [('family', split, first['task_family']),
                ('family_source_language', split, first['task_family'], first['source_dataset'], first['language'])]
        for key in keys:
            totals[key] += 1
            if j is not None and c is not None:
                tables[key][(j, c)] += 1

    for split in SPLITS:
        info = manifest['files'][split]
        path = data / info['path']
        if sha(path) != info['sha256']:
            raise ValueError('prepared partition hash mismatch: ' + split)
        rows = []
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if rows and row['pair_id'] != rows[0]['pair_id']:
                    process(rows, split)
                    rows = []
                rows.append(row)
        if rows:
            process(rows, split)
        print('PAIRED_LABELS_READ', split, len(seen_pairs), flush=True)
    if len(seen_pairs) != manifest['groups']:
        raise ValueError('prepared group count mismatch')
    report = {'status': 'complete_descriptive_not_causal', 'groups': len(seen_pairs),
              'prepared_manifest_sha256': sha(manifest_path), 'config_sha256': sha(CONFIG),
              'audit_script_sha256': sha(Path(__file__)),
              'tables': [{'keys': list(key), **summarize_table(tables[key], count)}
                         for key, count in sorted(totals.items())],
              'elapsed_seconds': round(time.monotonic() - started, 2),
              'limitations': ['Only JSON verdict and choice/decision fields are recognized.',
                              'Table judge text lacks a single extracted label and is not scored as negative.',
                              'Mappings are calculated and evaluated on the same groups; they are descriptive, not a predictor.',
                              'Label pairing may be determined by the dataset construction and is not a model result.',
                              'Balanced candidate groups are not a representative source-population sample.',
                              'No held-out test answers were read.']}
    partial.mkdir(parents=True)
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    print('PAIRED_LABELS_COMPLETE', len(seen_pairs), str(destination / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()

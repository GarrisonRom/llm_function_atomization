#!/usr/bin/env python3
"""Freeze a stratified, shared training view for the location pilot."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/lora_location_pilot_v0_1.json'
SOURCE = ROOT / 'outputs/experiments/scale_four_operations_v0_1/data'
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/lora_location_pilot/data'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    source_manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
    by_stratum = collections.defaultdict(list)
    validation_groups = set()
    hashes = {}
    for op in OPS:
        for split in ('candidate_train', 'candidate_validation'):
            p = SOURCE / f'{op}_{split}.jsonl'
            digest = sha(p)
            if digest != source_manifest['files'][p.name]['sha256']:
                raise ValueError('source hash mismatch ' + str(p))
            hashes[p.name] = digest
            rows = read(p)
            if len({r['sample_id'] for r in rows}) != len(rows):
                raise ValueError('duplicate IDs ' + str(p))
            if split == 'candidate_validation':
                validation_groups.update(g for row in rows for g in row.get('group_keys', []))
            else:
                for row in rows:
                    if row['operation'] != op:
                        raise ValueError('operation mismatch')
                    by_stratum[row['stratum']].append(row)
    quotas = dict(cfg['train_strata_quotas'])
    for prefix, total in cfg['distributed_strata_quotas'].items():
        if prefix == 'change/redact/non_english':
            strata = sorted(s for s in by_stratum if s.startswith('change/redact/') and s != 'change/redact/en')
        else:
            strata = sorted(s for s in by_stratum if s.startswith(prefix))
        if not strata:
            raise ValueError('no strata for ' + prefix)
        base, extra = divmod(total, len(strata))
        for i, stratum in enumerate(strata):
            if stratum in quotas:
                raise ValueError('duplicate quota ' + stratum)
            quotas[stratum] = base + int(i < extra)
    selected, seen = [], set()
    for stratum, requested in sorted(quotas.items()):
        rows = [r for r in by_stratum[stratum] if not (set(r.get('group_keys', [])) & validation_groups)]
        rows.sort(key=lambda r: hashlib.sha256((cfg['sampling_salt'] + '|' + r['sample_id']).encode('utf8')).hexdigest())
        if len(rows) < requested:
            raise ValueError(f'insufficient nonleaking rows {stratum}: {len(rows)} < {requested}')
        for row in rows[:requested]:
            if row['sample_id'] in seen:
                raise ValueError('duplicate selected ID')
            seen.add(row['sample_id'])
            selected.append(row)
    counts = collections.Counter(r['operation'] for r in selected)
    if set(counts) != set(OPS) or any(counts[op] != cfg['examples_per_operation'] for op in OPS):
        raise ValueError('incorrect operation quotas ' + str(counts))
    selected.sort(key=lambda r: hashlib.sha256(('initial-order-v1|' + r['sample_id']).encode('utf8')).hexdigest())
    DEST.mkdir(parents=True)
    dest = DEST / 'mixed_candidate_train.jsonl'
    with dest.open('x', encoding='utf8', newline='\n') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = {'status': 'frozen', 'split': 'candidate_train', 'samples': len(selected),
                'operation_counts': dict(counts), 'strata_counts': dict(sorted(collections.Counter(r['stratum'] for r in selected).items())),
                'language_counts': dict(sorted(collections.Counter(r['language'] for r in selected).items())),
                'sample_sha256': sha(dest), 'config_sha256': sha(CONFIG),
                'source_manifest_sha256': sha(SOURCE / 'manifest.json'), 'source_file_sha256': hashes,
                'validation_group_overlap': 0, 'group_check_scope': 'all four candidate validation views versus selected training rows',
                'script_sha256': sha(Path(__file__)),
                'limitations': ['Group IDs are a proxy for overlap and cannot detect all duplicate or paraphrased content.',
                                'References and natural language explanations are not independently human verified.']}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('LOCATION_DATA_FROZEN', json.dumps({'samples': len(selected), 'operations': dict(counts),
          'languages': manifest['language_counts'], 'sample_sha256': manifest['sample_sha256']}), flush=True)


if __name__ == '__main__':
    main()

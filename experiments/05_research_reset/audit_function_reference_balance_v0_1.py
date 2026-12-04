#!/usr/bin/env python3
"""Summarize fixed reference-set label, language, and source balance."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'
DEST = BASE / 'audits/reference_balance_v0_1.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as hnd:
        for block in iter(lambda: hnd.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest = json.loads((BASE / 'data/manifest.json').read_text(encoding='utf8'))
    source = BASE / 'data/references.jsonl'
    if sha(source) != manifest['references_sha256']:
        raise ValueError('reference manifest mismatch')
    rows = [json.loads(line) for line in source.read_text(encoding='utf8').splitlines() if line.strip()]
    if len(rows) != manifest['reference_count'] or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('reference count or ID mismatch')
    groups = {}
    for op, task in sorted({(r['operation'], r['task_kind']) for r in rows}):
        selected = [r for r in rows if (r['operation'], r['task_kind']) == (op, task)]
        rec = {'samples': len(selected), 'languages': dict(collections.Counter(r['language'] for r in selected)),
               'sources': dict(collections.Counter(r['source']['dataset_id'] for r in selected))}
        if task == 'mcq':
            rec['answer_labels'] = dict(collections.Counter(r['target'].strip() for r in selected))
        groups[op + '/' + task] = rec
    report = {'status': 'complete', 'reference_sha256': sha(source), 'manifest_sha256': sha(BASE / 'data/manifest.json'),
        'script_sha256': sha(Path(__file__)), 'groups': groups,
        'limitations': ['Reference subset is small and was not explicitly stratified by answer label.',
            'Reported answer-label balance is a potential confound, not evidence of an actual training effect.',
            'A function reference at each step also combines another subtask, so label balance alone does not determine its direction.',
            'Source labels and candidate functional spans are not independently human reviewed.']}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('x', encoding='utf8', newline='\n') as hnd:
        json.dump(report, hnd, ensure_ascii=False, indent=2)
        hnd.write('\n')
    print('REFERENCE_BALANCE_AUDIT_COMPLETE', str(DEST), sha(DEST), flush=True)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

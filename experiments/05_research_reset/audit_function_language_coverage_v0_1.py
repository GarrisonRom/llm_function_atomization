#!/usr/bin/env python3
"""Summarize language coverage across frozen train/reference and candidate dev."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2'
SOURCE = ROOT / 'outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/data'
DEST = BASE / 'audits/language_coverage_v0_1.json'
OPS = ('produce', 'judge', 'choose', 'change')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with path.open(encoding='utf8') as h:
        return [json.loads(line) for line in h if line.strip()]


def main():
    if DEST.exists():raise FileExistsError(DEST)
    frozen=json.loads((BASE/'data/manifest.json').read_text(encoding='utf8'))
    origin=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
    paths={'train':[BASE/'data/train.jsonl'],'references':[BASE/'data/references.jsonl'],
           'candidate_development':[SOURCE/(op+'_candidate_validation.jsonl') for op in OPS]}
    if sha(paths['train'][0])!=frozen['train_sha256'] or sha(paths['references'][0])!=frozen['references_sha256']:
        raise ValueError('train/reference provenance mismatch')
    for path in paths['candidate_development']:
        if sha(path)!=origin['files'][path.name]['sha256']:raise ValueError('dev provenance mismatch')
    coverage={}
    for split,files in paths.items():
        groups=collections.defaultdict(collections.Counter)
        for path in files:
            for row in read(path):groups[row['operation']][row['language']]+=1
        coverage[split]={key:dict(sorted(val.items())) for key,val in sorted(groups.items())}
    report={'status':'complete','coverage':coverage,'file_sha256':{str(p.relative_to(ROOT)):sha(p) for files in paths.values() for p in files},
        'script_sha256':sha(Path(__file__)), 'limitations':['Language metadata depends on upstream records.',
            'Language counts alone do not validate translation quality or cross-language generalization.',
            'Task contracts and content distribution differ between operations and languages.',
            'Candidate development was previously used and is not a final independent test.']}
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with DEST.open('x',encoding='utf8',newline='\n') as h:
        json.dump(report,h,ensure_ascii=False,indent=2);h.write('\n')
    print('LANGUAGE_COVERAGE_AUDIT_COMPLETE',str(DEST),sha(DEST),flush=True)
    print(json.dumps(coverage,ensure_ascii=False),flush=True)


if __name__=='__main__':main()

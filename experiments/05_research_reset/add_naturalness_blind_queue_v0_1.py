#!/usr/bin/env python3
"""Add a naturalness review field to a new copy of the existing blind queue."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/experiments/research_reset_v0_1/blind_review'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/naturalness_review_v0_1'
RUBRIC=ROOT/'related_work/human_likeness_evaluation.md'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    source_manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
    source=SOURCE/'blind_queue.jsonl'
    if sha(source)!=source_manifest['queue_sha256']:
        raise ValueError('source blind queue changed')
    rows=[json.loads(x) for x in source.read_text(encoding='utf8').splitlines() if x.strip()]
    for row in rows:
        # A task-level eligibility hint is not a verdict: review the actual answer.
        likely_text=row['task_kind'] in ('anli_judge','table_judge')
        for answer in row['answers']:
            answer['review']['naturalness']={'task_usually_requests_free_text':likely_text,
                'applicability':None,'rating_1_to_5':None,'basis':None,'reviewer':None,'status':'pending'}
    DEST.mkdir(parents=True)
    out=DEST/'blind_queue_with_naturalness.jsonl'
    with out.open('x',encoding='utf8',newline='\n') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'status':'prepared_unreviewed','cases':len(rows),'answers':sum(len(r['answers']) for r in rows),
              'human_reviewed':0,'queue_sha256':sha(out),'source_queue_sha256':sha(source),
              'rubric_sha256':sha(RUBRIC),'script_sha256':sha(Path(__file__)),
              'notes':['Applicability must be judged from the response and task; do not punish short required outputs.',
                       'No naturalness rating or human-likeness score has been computed.',
                       'The fixed sample is targeted, not a representative population sample.']}
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('NATURALNESS_QUEUE_READY',json.dumps({k:manifest[k] for k in ('cases','answers','human_reviewed')}),flush=True)


if __name__=='__main__': main()

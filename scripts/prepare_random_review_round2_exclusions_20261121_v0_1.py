#!/usr/bin/env python3
"""Freeze known row, ID and group exclusions from the first random audit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
FIRST=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_1'
REVIEW=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_2'
OUT=ROOT/'outputs/data_audits/random_master_round2_exclusions_20261121_v0_1'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    m=json.loads((FIRST/'selection_manifest.json').read_text(encoding='utf-8'))
    s=FIRST/'sampled_records.jsonl'
    if sha(s)!=m['sampled_sha256']: raise ValueError('sample hash mismatch')
    r=json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf-8'))
    if sha(REVIEW/'reviews.jsonl')!=r['outputs']['reviews.jsonl']: raise ValueError('review hash mismatch')
    data=[]
    for x in map(json.loads,s.read_text(encoding='utf-8').splitlines()):
        data.append({k:x[k] for k in ('pool','source_path','source_sha256','source_line','sample_id','recorded_group_keys','review_item')})
    OUT.mkdir(parents=True)
    f=OUT/'exclusion_keys.jsonl'
    f.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in data),encoding='utf-8')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'row_count':len(data),
            'distinct_sample_ids':len({x['sample_id'] for x in data}),
            'distinct_recorded_groups':len({g for x in data for g in (x['recorded_group_keys'] or [])}),
            'sample_sha256':sha(s),'review_manifest_sha256':sha(REVIEW/'review_manifest.json'),
            'exclusion_keys_sha256':sha(f),'script_sha256':sha(Path(__file__)),
            'limits':['Recorded group keys may be incomplete; exclusion does not establish semantic independence.',
                      'Only the first 114 sampled training-side rows are represented.']}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__': main()

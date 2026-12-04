#!/usr/bin/env python3
"""Select an unbiased initial review batch within the already drawn sample."""
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import random
import secrets

ROOT=Path(__file__).resolve().parents[1]
ROUND=ROOT/'outputs/data_audits/random_master_quality_round2_20261121_v0_1'
OUT=ROOT/'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    source=ROUND/'sampled_records.jsonl'
    m=json.loads((ROUND/'selection_manifest.json').read_text(encoding='utf-8'))
    if sha(source)!=m['sampled_sha256']:raise ValueError('sample hash mismatch')
    strata=defaultdict(list)
    for row in map(json.loads,source.read_text(encoding='utf-8').splitlines()):
        strata[(row['pool'],row['record']['operation'])].append(row)
    seed=secrets.token_hex(32); rng=random.Random(int(seed,16))
    selected=[]
    for key,rows in sorted(strata.items()):
        if len(rows)!=64:raise ValueError(f'unexpected stratum size {key}')
        selected.extend(rng.sample(rows,7))
    selected.sort(key=lambda x:(x['pool'],x['record']['operation'],x['source_line_one_based']))
    for i,row in enumerate(selected,1):row['direct_review_item']=i
    OUT.mkdir(parents=True)
    result=OUT/'selected_records.jsonl'
    result.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'seed_hex':seed,
              'algorithm':'uniform random.sample of 7 of 64 within each of seven strata',
              'selected_count':len(selected),'selected_sha256':sha(result),
              'round2_selection_manifest_sha256':sha(ROUND/'selection_manifest.json'),
              'round2_sample_sha256':sha(source),'script_sha256':sha(Path(__file__)),
              'status':'selection_only_not_reviewed','limits':['The remaining 399 rows are pending.',
                  'The batch is a sample of the already filtered training-side frame, not a final independent test.',
                  'Material groups may repeat; source rights and semantic correctness are not established.']}
    (OUT/'selection_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'selected_count':len(selected),'bytes':result.stat().st_size,'sha256':manifest['selected_sha256']}))


if __name__=='__main__':main()

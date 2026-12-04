#!/usr/bin/env python3
"""Draw a fresh stratified training-side audit sample after known holds.

Run with PYTHONPATH=.deps/pyarrow. The sampling frame is exactly the two named
candidate views after known flag/exclusion rules; unflagged is not approved.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import random
import secrets
import tempfile
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
GATE=ROOT/'outputs/data_audits/random_semantic_review_gate_20261121_v0_1'
EXCLUDE=ROOT/'outputs/data_audits/random_master_round2_exclusions_20261121_v0_1'
FIRST=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_1'
OUT=ROOT/'outputs/data_audits/random_master_quality_round2_20261121_v0_1'
QUOTA={'master_v0.9.1':{'produce':64,'judge':64,'choose':64,'change':64},
       'master_v0.10.1':{'judge':64,'choose':64,'change':64}}
COLS=['pool','source_path','source_sha256','source_line_one_based','sample_id',
      'operation_as_recorded_json','recorded_group_keys','known_hold_combined']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    gate=json.loads((GATE/'manifest.json').read_text(encoding='utf-8'))
    exm=json.loads((EXCLUDE/'manifest.json').read_text(encoding='utf-8'))
    first=json.loads((FIRST/'selection_manifest.json').read_text(encoding='utf-8'))
    excl=EXCLUDE/'exclusion_keys.jsonl'
    if sha(excl)!=exm['exclusion_keys_sha256']:raise ValueError('exclusion key hash mismatch')
    prev=[json.loads(x) for x in excl.read_text(encoding='utf-8').splitlines()]
    old_ids={x['sample_id'] for x in prev}
    old_groups={g for x in prev for g in (x['recorded_group_keys'] or [])}
    old_rows={(x['source_path'],x['source_sha256'],x['source_line'],x['sample_id']) for x in prev}
    seed=secrets.token_hex(32); rng=random.Random(int(seed,16))
    frame=Counter(); excluded=Counter(); reservoir={}
    for pool,ops in QUOTA.items():
        index=GATE/(pool+'.parquet')
        if sha(index)!=gate['outputs'][index.name]['sha256']:raise ValueError('gate index hash mismatch')
        for batch in pq.ParquetFile(index).iter_batches(batch_size=65536,columns=COLS):
            for row in batch.to_pylist():
                if row['pool']!=pool:raise ValueError('pool mismatch')
                op=json.loads(row['operation_as_recorded_json'])
                if op not in ops:raise ValueError('unexpected operation')
                key=(pool,op); groups=row['recorded_group_keys'] or []
                exact=(row['source_path'],row['source_sha256'],row['source_line_one_based'],row['sample_id'])
                if row['known_hold_combined'] is None:raise ValueError('unknown hold flag')
                if row['known_hold_combined']:
                    excluded[pool+'/known_hold']+=1; continue
                if exact in old_rows or row['sample_id'] in old_ids:
                    excluded[pool+'/previous_row_or_id']+=1; continue
                if not groups:
                    excluded[pool+'/missing_group_keys']+=1; continue
                if any(g in old_groups for g in groups):
                    excluded[pool+'/previous_known_group']+=1; continue
                frame[key]+=1; n=frame[key]; k=ops[op]
                box=reservoir.setdefault(key,[])
                if n<=k:box.append(row)
                else:
                    j=rng.randrange(n)
                    if j<k:box[j]=row
    for pool,ops in QUOTA.items():
        for op,k in ops.items():
            if len(reservoir.get((pool,op),[]))!=k:raise ValueError('insufficient sample frame')
    selected=[r for key in sorted(reservoir) for r in reservoir[key]]
    selected.sort(key=lambda r:(r['pool'],r['source_line_one_based']))
    by_path=defaultdict(dict)
    for r in selected:
        path=r['source_path']; line=r['source_line_one_based']
        if line in by_path[path]:raise ValueError('duplicate selected source position')
        by_path[path][line]=r
    for path,positions in by_path.items():
        expected={r['source_sha256'] for r in positions.values()}
        if len(expected)!=1 or next(iter(expected))!=first['source_file_sha256'][path] or sha(ROOT/path)!=next(iter(expected)):
            raise ValueError('candidate source hash mismatch: '+path)
        with (ROOT/path).open(encoding='utf-8') as f:
            for line,raw in enumerate(f,1):
                if line not in positions:continue
                row=positions[line]; record=json.loads(raw)
                if record.get('sample_id')!=row['sample_id'] or record.get('operation')!=json.loads(row['operation_as_recorded_json']):
                    raise ValueError('sample index mismatch')
                row['record']=record
        if any('record' not in r for r in positions.values()):raise ValueError('missing selected row')
    shared=defaultdict(list); ids=defaultdict(list)
    for i,row in enumerate(selected,1):
        row['review_item']=i
        ids[row['sample_id']].append(i)
        for group in row['recorded_group_keys'] or []:shared[group].append(i)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.round2_',dir=OUT.parent) as tmp:
        stage=Path(tmp); out=stage/'sampled_records.jsonl'
        out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf-8')
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'selection_only_not_reviewed_or_approved',
                  'seed_hex':seed,'algorithm':'Python random.Random and reservoir Algorithm R per (pool, operation)',
                  'frame_rows_by_stratum':{p+'/'+o:n for (p,o),n in sorted(frame.items())},
                  'excluded_rows_first_matching_rule':dict(sorted(excluded.items())),
                  'selected_by_stratum':{p+'/'+o:len(v) for (p,o),v in sorted(reservoir.items())},
                  'sample_count':len(selected),'sampled_sha256':sha(out),
                  'gate_manifest_sha256':sha(GATE/'manifest.json'),'exclusion_manifest_sha256':sha(EXCLUDE/'manifest.json'),
                  'first_selection_manifest_sha256':sha(FIRST/'selection_manifest.json'),'script_sha256':sha(Path(__file__)),
                  'shared_recorded_groups_within_new_sample':{k:v for k,v in shared.items() if len(v)>1},
                  'shared_sample_ids_within_new_sample':{k:v for k,v in ids.items() if len(v)>1},
                  'limits':['All sample rows still need semantic, rights, privacy and isolation review.',
                            'Excludes only known hold IDs, previous sample IDs, and recorded group overlaps; paraphrases or unrecorded groups may repeat.',
                            'Nonempty group keys are required, changing the sampling frame.',
                            'The sampling unit is a file row; records and groups may not be statistically independent.',
                            'Equal quotas across strata are disproportionate; do not combine as an unweighted population estimate.',
                            'Only candidate_train files are read; no protected test answers are accessed.']}
        (stage/'selection_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'count':len(selected),'selected_by_stratum':manifest['selected_by_stratum'],
                      'sha256':manifest['sampled_sha256'],'shared_groups':len(manifest['shared_recorded_groups_within_new_sample']),
                      'shared_ids':len(manifest['shared_sample_ids_within_new_sample'])},ensure_ascii=False))


if __name__=='__main__':main()

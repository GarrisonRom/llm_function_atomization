#!/usr/bin/env python3
"""Freeze a fresh stratified random sample from candidate training records only.

Run in the cloud with PYTHONPATH=.deps/pyarrow. Selection is not approval.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import random
import secrets
import tempfile
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / 'outputs/data_audits'
GATE = AUDITS / 'random_semantic_review_gate_20261122_v0_12'
GATE_FILE = GATE / 'master_v0.9.1.parquet'
SOURCE_REL = 'data/processed/functional_atoms/v0.9.1/master/candidate_train.jsonl'
SOURCE = ROOT / SOURCE_REL
OUT = AUDITS / 'real_training_ai_review_sample_20261122_v0_1'
PRIOR = [AUDITS/'random_master_quality_review_20261121_v0_1/sampled_records.jsonl',
         AUDITS/'random_master_quality_round2_20261121_v0_1/sampled_records.jsonl']
QUOTAS = {('judge','scifact'):6, ('judge','halueval_mirror'):6, ('judge','anli'):6,
          ('choose','ultrafeedback'):8, ('choose','oasst1'):6, ('choose','halueval_mirror'):4,
          ('change','coedit'):6, ('change','commitpackft_python'):5,
          ('produce','cnn_dailymail_1_0_subset_v0_7'):4}
COLS = ['pool','source_path','source_sha256','source_line_one_based','sample_id',
        'split_as_recorded','operation_as_recorded_json','source_dataset_as_recorded',
        'source_language_as_recorded','recorded_group_keys','known_hold_combined_v14']


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    gm=json.loads((GATE/'manifest.json').read_text(encoding='utf-8'))
    if digest(GATE_FILE)!=gm['outputs'][GATE_FILE.name]['sha256']:
        raise ValueError('gate file hash mismatch')
    prior_ids, prior_groups=set(),set()
    prior_hashes={}
    for p in PRIOR:
        prior_hashes[str(p.relative_to(ROOT))]=digest(p)
        with p.open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line)
                if row.get('sample_id'): prior_ids.add(row['sample_id'])
                prior_groups.update(row.get('recorded_group_keys') or [])
    # Review files may contain additional directly reviewed IDs, but do not
    # necessarily carry group keys. Only exact known IDs are excluded here.
    prior_review_files=0
    for p in sorted(AUDITS.rglob('reviews.jsonl')):
        prior_review_files += 1
        with p.open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line)
                if row.get('sample_id'): prior_ids.add(row['sample_id'])
    seed=secrets.token_hex(32)
    rng=random.Random(int(seed,16))
    counts,excluded,reservoir=Counter(),Counter(),{}
    for batch in pq.ParquetFile(GATE_FILE).iter_batches(batch_size=65536,columns=COLS):
        for row in batch.to_pylist():
            op=json.loads(row['operation_as_recorded_json'])
            key=(op,row['source_dataset_as_recorded'])
            if key not in QUOTAS: continue
            if row['pool']!='master_v0.9.1' or row['source_path']!=SOURCE_REL or row['split_as_recorded']!='candidate_train':
                raise ValueError('unexpected pool or split')
            if row['known_hold_combined_v14'] is None: raise ValueError('missing latest hold flag')
            if row['known_hold_combined_v14']:
                excluded['latest_known_hold']+=1;continue
            if row['sample_id'] in prior_ids:
                excluded['previous_sample_or_review_id']+=1;continue
            groups=row['recorded_group_keys'] or []
            if not groups:
                excluded['missing_group_keys']+=1;continue
            if any(g in prior_groups for g in groups):
                excluded['prior_sample_recorded_group']+=1;continue
            counts[key]+=1
            box=reservoir.setdefault(key,[])
            n,k=counts[key],QUOTAS[key]
            if n<=k: box.append(row)
            else:
                j=rng.randrange(n)
                if j<k: box[j]=row
    for key,k in QUOTAS.items():
        if len(reservoir.get(key,[]))!=k: raise ValueError('insufficient frame '+str(key))
    selected=[r for key in sorted(QUOTAS) for r in reservoir[key]]
    selected.sort(key=lambda r:(r['source_line_one_based'],r['sample_id']))
    hashes={r['source_sha256'] for r in selected}
    if len(hashes)!=1 or digest(SOURCE)!=next(iter(hashes)):raise ValueError('source hash mismatch')
    positions={r['source_line_one_based']:r for r in selected}
    if len(positions)!=len(selected):raise ValueError('duplicate source line')
    with SOURCE.open(encoding='utf-8') as f:
        for pos,line in enumerate(f,1):
            if pos not in positions: continue
            row=positions[pos];record=json.loads(line)
            if (record.get('sample_id')!=row['sample_id'] or
                record.get('operation')!=json.loads(row['operation_as_recorded_json']) or
                record['source']['dataset_id']!=row['source_dataset_as_recorded']):
                raise ValueError('index/record mismatch '+str(pos))
            row['record']=record
    if any('record' not in r for r in selected):raise ValueError('missing source row')
    if digest(SOURCE)!=next(iter(hashes)):raise ValueError('source changed during scan')
    shared=defaultdict(list)
    for i,row in enumerate(selected,1):
        row['review_item']=i
        for group in row['recorded_group_keys']:shared[group].append(i)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.real_review_sample_',dir=OUT.parent) as tmp:
        stage=Path(tmp);out=stage/'sampled_records.jsonl'
        out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'fixed_selection_not_reviewed_or_approved','seed_hex':seed,
          'sampling_algorithm':'Python Random Algorithm R reservoir per operation/source-dataset stratum',
          'pool':'master_v0.9.1 candidate_train only','gate_manifest_sha256':digest(GATE/'manifest.json'),
          'gate_file_sha256':digest(GATE_FILE),'source_sha256':next(iter(hashes)),
          'prior_sample_hashes':prior_hashes,'prior_review_files_scanned':prior_review_files,
          'prior_sample_or_review_ids_count':len(prior_ids),'prior_sample_groups_count':len(prior_groups),
          'frame_rows_by_stratum':{'/'.join(k):v for k,v in sorted(counts.items())},
          'excluded_rows_first_matching_rule':dict(excluded),
          'quotas':{'/'.join(k):v for k,v in sorted(QUOTAS.items())},
          'sample_count':len(selected),'sampled_sha256':digest(out),
          'shared_recorded_groups_within_sample':{k:v for k,v in shared.items() if len(v)>1},
          'script_sha256':digest(Path(__file__)),
          'limits':['Random within selected source/operation strata after exclusions; not representative of whole corpus.',
                    'Known reviewed IDs and the two previous samples groups excluded; paraphrases and unrecorded group links may repeat.',
                    'Quotas differ by stratum; selected records may share groups.',
                    'Only candidate training records read; no protected test answers read.',
                    'No rights, privacy, semantic accuracy or train/test separation approval is implied.']}
        (stage/'selection_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'sample_count':len(selected),'selected_by_stratum':manifest['quotas'],
                      'shared_group_count':len(manifest['shared_recorded_groups_within_sample']),
                      'sha256':manifest['sampled_sha256']},ensure_ascii=False))


if __name__=='__main__':main()

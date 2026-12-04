#!/usr/bin/env python3
"""Compare 51 training sample group keys with candidate train/validation indexes.

Metadata only: no protected final-test answers or source text are read.
"""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'outputs/data_audits/real_training_ai_review_sample_20261122_v0_1/sampled_records.jsonl'
GATE=ROOT/'outputs/data_audits/random_semantic_review_gate_20261122_v0_13'
OUT=ROOT/'outputs/data_audits/real_review_recorded_group_overlap_20261122_v0_1'
EXPECTED='1de878c7834db9e27697060bf5020a7c287b287144b024558255e0e34bd3bb5a'
NAMES=['master_v0.9.1.parquet','master_v0.9.1_candidate_validation.parquet',
       'master_v0.10.1.parquet','master_v0.10.1_candidate_validation.parquet']
COLS=['pool','source_path','source_sha256','source_line_one_based','sample_id','split_as_recorded',
      'source_dataset_as_recorded','recorded_group_keys','known_hold_combined_v15']


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if digest(SAMPLE)!=EXPECTED:raise ValueError('sample hash mismatch')
    gm=json.loads((GATE/'manifest.json').read_text(encoding='utf-8'))
    rows=[json.loads(x) for x in SAMPLE.read_text(encoding='utf-8').splitlines()]
    if len(rows)!=51:raise ValueError('sample size mismatch')
    by_group={};by_id={}
    for r in rows:
        by_id.setdefault(r['sample_id'],set()).add(r['review_item'])
        for group in r['recorded_group_keys'] or []:
            by_group.setdefault(group,set()).add(r['review_item'])
    counts=Counter();items_by_split={'candidate_train':set(),'candidate_validation':set()}
    matches=[]
    for name in NAMES:
        path=GATE/name
        if digest(path)!=gm['outputs'][name]['sha256']:raise ValueError('gate hash mismatch '+name)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=65536,columns=COLS):
            for r in batch.to_pylist():
                split=r['split_as_recorded']
                if split not in ('candidate_train','candidate_validation'):
                    raise ValueError('unexpected split '+str(split))
                counts['view_rows_scanned']+=1
                grouped={item for g in r['recorded_group_keys'] or [] for item in by_group.get(g,set())}
                exact=by_id.get(r['sample_id'],set())
                for item in sorted(grouped|exact):
                    current=rows[item-1]
                    if current['review_item']!=item:raise ValueError('item ordering mismatch')
                    self_row=(current['source_path']==r['source_path'] and current['source_sha256']==r['source_sha256']
                              and current['source_line_one_based']==r['source_line_one_based']
                              and current['sample_id']==r['sample_id'])
                    # Same original row may appear in several metadata views; don't report as another record.
                    if self_row:
                        counts['same_source_row_views_skipped']+=1;continue
                    common=sorted(set(current['recorded_group_keys'] or [])&set(r['recorded_group_keys'] or []))
                    if not common and item not in exact:raise ValueError('empty unexpected match')
                    items_by_split[split].add(item);counts['other_view_matches/'+split]+=1
                    matches.append({'review_item':item,'sample_id':current['sample_id'],
                      'matching_pool':r['pool'],'matching_split':split,'matching_source_path':r['source_path'],
                      'matching_source_sha256':r['source_sha256'],'matching_source_line_one_based':r['source_line_one_based'],
                      'matching_sample_id':r['sample_id'],'matching_source_dataset':r['source_dataset_as_recorded'],
                      'same_sample_id':item in exact,'shared_recorded_group_keys':common,
                      'matching_existing_hold':r['known_hold_combined_v15']})
        if digest(path)!=gm['outputs'][name]['sha256']:raise ValueError('gate changed during scan '+name)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sample_group_overlap_',dir=OUT.parent) as tmp:
        stage=Path(tmp);target=stage/'matches.jsonl'
        target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in matches),encoding='utf-8')
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'recorded_group_key_leads_only_not_proof_of_independence',
          'sample_sha256':EXPECTED,'gate_manifest_sha256':digest(GATE/'manifest.json'),
          'script_sha256':digest(Path(__file__)),'sample_records':len(rows),
          'sample_distinct_recorded_group_keys':len(by_group),'counts':dict(counts),
          'sample_items_with_other_match_by_split':{k:sorted(v) for k,v in items_by_split.items()},
          'matches_sha256':digest(target),
          'limits':['Only existing group keys and exact sample IDs in four candidate metadata views.',
                    'Matches are leads, not necessarily duplicated content; rows can be repeated views.',
                    'No match does not exclude paraphrases, translations, missing/incorrect groups or pretraining overlap.',
                    'No protected final-test records or answers were accessed; test separation is not verified.',
                    'Does not apply any quarantine or approve data.']}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(counts),'items_with_other_match_by_split':{k:sorted(v) for k,v in items_by_split.items()}},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Add known exact-ID quarantine flags to the existing candidate index.

This creates a compact metadata view, not a cleaned training set. It checks
the recorded hashes of all 13 index files and never opens protected answers.
Run on the cloud with PYTHONPATH=.deps/pyarrow.
"""
import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'outputs/data_audits/candidate_review_overlay_20261121_v0_2'
QUARANTINE = ROOT/'outputs/data_audits/known_prompt_overlap_quarantine_20261121_v0_1'
OUT = ROOT/'outputs/data_audits/combined_candidate_quarantine_index_20261121_v0_1'
EXPECTED_QUARANTINE = '485a61d89271124d286dea59036eafc9c7bb6eb81ad25ceb26d84e158ba13f0c'
COLUMNS = ['pool','source_path','source_sha256','source_line','sample_id','split_as_recorded',
           'existing_cross_split_quarantine']


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    q=QUARANTINE/'quarantine_keys.jsonl'
    if sha(q)!=EXPECTED_QUARANTINE:
        raise ValueError('quarantine key checksum mismatch')
    keys=[json.loads(x) for x in q.read_text(encoding='utf8').splitlines()]
    sample_ids={x['sample_id'] for x in keys if x['key_kind']=='sample_id'}
    histories={x['sample_id'] for x in keys if x['key_kind']=='sample_id' and x['partition_role']!='protected_candidate'}
    if len(sample_ids)!=13 or len(histories)!=4:
        raise ValueError('unexpected sample key count')
    prior_manifest=json.loads((OLD/'manifest.json').read_text(encoding='utf8'))
    if len(prior_manifest['outputs'])!=13:
        raise ValueError('unexpected number of input candidate index files')
    for name,meta in prior_manifest['outputs'].items():
        if sha(OLD/name)!=meta['sha256']:
            raise ValueError('prior index file checksum mismatch: '+name)
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    counts=collections.Counter()
    matched=collections.Counter()
    per_file={}
    schema=pa.schema([
        ('pool',pa.string()),('source_path',pa.string()),('source_sha256',pa.string()),
        ('source_line_one_based',pa.int64()),('sample_id',pa.string()),('split_as_recorded',pa.string()),
        ('prior_quarantine',pa.bool_()),('known_prompt_overlap',pa.bool_()),
        ('combined_quarantine',pa.bool_()),('approved_for_training_or_final_test',pa.bool_())])
    for name,meta in sorted(prior_manifest['outputs'].items()):
        inp=pq.ParquetFile(OLD/name)
        output=OUT/name
        subtotal=collections.Counter()
        with pq.ParquetWriter(output,schema,compression='zstd') as writer:
            for batch in inp.iter_batches(batch_size=65536,columns=COLUMNS):
                d=batch.to_pydict()
                ids=d['sample_id']; old=d['existing_cross_split_quarantine']
                if any(x is None for x in old):
                    raise ValueError('unknown prior quarantine flag: '+name)
                new=[isinstance(x,str) and x in sample_ids for x in ids]
                combined=[bool(a or b) for a,b in zip(old,new)]
                for sid,hit in zip(ids,new):
                    if hit:matched[sid]+=1
                t=pa.Table.from_pydict({'pool':d['pool'],'source_path':d['source_path'],
                    'source_sha256':d['source_sha256'],'source_line_one_based':d['source_line'],
                    'sample_id':ids,'split_as_recorded':d['split_as_recorded'],
                    'prior_quarantine':old,'known_prompt_overlap':new,'combined_quarantine':combined,
                    'approved_for_training_or_final_test':[False]*len(ids)},schema=schema)
                writer.write_table(t)
                subtotal.update({'rows':len(ids),'prior_quarantine':sum(old),
                                 'known_prompt_overlap':sum(new),'combined_quarantine':sum(combined),
                                 'missing_sample_id':sum(not isinstance(x,str) or not x for x in ids)})
        if subtotal['rows']!=meta['rows']:
            raise ValueError('row count mismatch: '+name)
        counts.update(subtotal)
        per_file[name]={'rows':subtotal['rows'],'prior_quarantine':subtotal['prior_quarantine'],
                        'known_prompt_overlap':subtotal['known_prompt_overlap'],
                        'combined_quarantine':subtotal['combined_quarantine'],
                        'sha256':sha(output),'bytes':output.stat().st_size}
    result={'created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'combined_flags_on_candidate_index_only_not_filtered_data',
        'input_overlay_manifest_sha256':sha(OLD/'manifest.json'),'quarantine_keys_sha256':EXPECTED_QUARANTINE,
        'script_sha256':sha(Path(__file__)),'counts':dict(counts),'matched_sample_ids':dict(matched),
        'unmatched_history_sample_ids':sorted(histories-set(matched)), 'outputs':per_file,
        'limitations':['This is an index of flags; original candidates and historical builders are unchanged.',
          'Matches are exact sample IDs only; protected IDs are not expected in the indexed training views.',
          'The five Aya raw-file-and-row keys are not applied to this candidate index; raw ingest must enforce them separately.',
          'Alternate IDs, same-document groups, paraphrases, translation and exposure are not covered.',
          'This combines only the old flag already in this index and these new ID keys; other quarantine lists remain required.',
          'False flags do not establish semantic quality, legal rights or split independence.',
          'No record here is approved for training or final testing.']}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'counts':result['counts'],'matched_sample_ids':result['matched_sample_ids'],
                      'unmatched_history_sample_ids':result['unmatched_history_sample_ids']},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Combine known candidate flags with exact-ID review holds, without approval.

Run in the cloud with PYTHONPATH=.deps/pyarrow. Inputs are metadata indexes and
training-side audit keys only; protected answers and original datasets are not
read. This is a flag view, not a cleaned dataset or a complete quarantine.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/data_audits/candidate_review_overlay_20261121_v0_2'
PROMPT = ROOT/'outputs/data_audits/known_prompt_overlap_quarantine_20261121_v0_1'
REVIEW = ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_2'
OUT = ROOT/'outputs/data_audits/random_semantic_review_gate_20261121_v0_1'
COLS = ['pool','source_path','source_sha256','source_line','sample_id','split_as_recorded',
        'operation_as_recorded_json','source_dataset_as_recorded','source_language_as_recorded',
        'recorded_group_keys','existing_cross_split_quarantine']


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    base_manifest = json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
    prompt_manifest = json.loads((PROMPT/'manifest.json').read_text(encoding='utf-8'))
    review_manifest = json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf-8'))
    prompt_file, hold_file = PROMPT/'quarantine_keys.jsonl', REVIEW/'semantic_hold_keys.jsonl'
    if sha(prompt_file) != prompt_manifest['quarantine_keys_sha256']:
        raise ValueError('prompt quarantine hash mismatch')
    if sha(hold_file) != review_manifest['outputs']['semantic_hold_keys.jsonl']:
        raise ValueError('semantic hold hash mismatch')
    prompt_ids = {x['sample_id'] for x in map(json.loads,prompt_file.read_text(encoding='utf-8').splitlines())
                  if x['key_kind'] == 'sample_id'}
    holds = [json.loads(x) for x in hold_file.read_text(encoding='utf-8').splitlines()]
    hold_ids = {x['sample_id'] for x in holds}
    exact = {(x['source_path'],x['source_sha256'],x['source_line_1based'],x['sample_id']) for x in holds}
    if len(holds) != len(exact) or len(holds) != review_manifest['hold_key_count']:
        raise ValueError('duplicate or unexpected semantic hold keys')
    for name, meta in base_manifest['outputs'].items():
        if sha(BASE/name) != meta['sha256']:
            raise ValueError('base index hash mismatch: '+name)
    schema = pa.schema([
        ('pool',pa.string()),('source_path',pa.string()),('source_sha256',pa.string()),
        ('source_line_one_based',pa.int64()),('sample_id',pa.string()),('split_as_recorded',pa.string()),
        ('operation_as_recorded_json',pa.string()),('source_dataset_as_recorded',pa.string()),
        ('source_language_as_recorded',pa.string()),('recorded_group_keys',pa.list_(pa.string())),
        ('prior_quarantine',pa.bool_()),('known_prompt_overlap',pa.bool_()),
        ('exact_semantic_hold_source_row',pa.bool_()),('semantic_hold_by_sample_id',pa.bool_()),
        ('known_hold_combined',pa.bool_()),('approved_for_training_or_test',pa.bool_())])
    OUT.parent.mkdir(parents=True,exist_ok=True)
    counts=Counter(); per_file={}; exact_matched=set()
    with tempfile.TemporaryDirectory(prefix='.review_gate_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        for name,meta in sorted(base_manifest['outputs'].items()):
            subtotal=Counter(); p=stage/name
            with pq.ParquetWriter(p,schema,compression='zstd') as writer:
                for batch in pq.ParquetFile(BASE/name).iter_batches(batch_size=65536,columns=COLS):
                    d=batch.to_pydict(); n=len(d['sample_id'])
                    if any(x is None for x in d['existing_cross_split_quarantine']):
                        raise ValueError('missing existing quarantine flag: '+name)
                    keys=list(zip(d['source_path'],d['source_sha256'],d['source_line'],d['sample_id']))
                    hit_exact=[k in exact for k in keys]
                    exact_matched.update(k for k,hit in zip(keys,hit_exact) if hit)
                    hit_id=[sid in hold_ids for sid in d['sample_id']]
                    hit_prompt=[sid in prompt_ids for sid in d['sample_id']]
                    prior=d['existing_cross_split_quarantine']
                    combined=[bool(a or b or c) for a,b,c in zip(prior,hit_prompt,hit_id)]
                    data={'pool':d['pool'],'source_path':d['source_path'],'source_sha256':d['source_sha256'],
                          'source_line_one_based':d['source_line'],'sample_id':d['sample_id'],
                          'split_as_recorded':d['split_as_recorded'],
                          'operation_as_recorded_json':d['operation_as_recorded_json'],
                          'source_dataset_as_recorded':d['source_dataset_as_recorded'],
                          'source_language_as_recorded':d['source_language_as_recorded'],
                          'recorded_group_keys':d['recorded_group_keys'],
                          'prior_quarantine':prior,'known_prompt_overlap':hit_prompt,
                          'exact_semantic_hold_source_row':hit_exact,'semantic_hold_by_sample_id':hit_id,
                          'known_hold_combined':combined,'approved_for_training_or_test':[False]*n}
                    writer.write_table(pa.Table.from_pydict(data,schema=schema))
                    subtotal.update({'rows':n,'prior_quarantine':sum(prior),'known_prompt_overlap':sum(hit_prompt),
                                     'exact_semantic_hold_source_row':sum(hit_exact),
                                     'semantic_hold_by_sample_id':sum(hit_id),'known_hold_combined':sum(combined)})
            if subtotal['rows'] != meta['rows']:
                raise ValueError('row count mismatch: '+name)
            counts.update(subtotal)
            per_file[name]={**dict(subtotal),'sha256':sha(p),'bytes':p.stat().st_size}
        if exact_matched != exact:
            raise ValueError(f'{len(exact-exact_matched)} exact semantic holds not found in candidate indexes')
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
                  'status':'metadata_gate_only_not_a_cleaned_or_approved_dataset',
                  'input_index_manifest_sha256':sha(BASE/'manifest.json'),
                  'input_prompt_manifest_sha256':sha(PROMPT/'manifest.json'),
                  'input_review_manifest_sha256':sha(REVIEW/'review_manifest.json'),
                  'semantic_hold_keys_sha256':sha(hold_file),'script_sha256':sha(Path(__file__)),
                  'input_semantic_hold_key_count':len(exact), 'distinct_semantic_hold_sample_ids':len(hold_ids),
                  'exact_semantic_hold_keys_matched':len(exact_matched),'counts':dict(counts),'outputs':per_file,
                  'limits':['A matching sample ID in another view is a conservative lead, not proven duplicate content.',
                            'Old raw-file/row quarantine keys and other quarantine lists are not fully applied here.',
                            'Unknown semantic quality, rights, privacy, and split isolation are not approvals.',
                            'Existing training scripts and original data remain unchanged.',
                            'A false known_hold_combined is not an assertion of safety or quality.']}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(counts),'exact_hold_keys_matched':len(exact_matched)},ensure_ascii=False))


if __name__=='__main__':
    main()

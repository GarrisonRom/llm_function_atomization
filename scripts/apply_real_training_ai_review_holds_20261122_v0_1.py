#!/usr/bin/env python3
"""Append latest direct-review hold flags to a separate cloud metadata index."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/data_audits/random_semantic_review_gate_20261122_v0_12'
REVIEW=ROOT/'outputs/data_audits/real_training_ai_semantic_review_20261122_v0_1'
OUT=ROOT/'outputs/data_audits/random_semantic_review_gate_20261122_v0_13'
EXPECTED_BASE='aec9764cf8d5b1bdfd545b6585c71809d60f31370f461c1ae41bfdf61d73faca'
EXPECTED_HOLDS='4c73af9a8d3718b8ad0bf2cfed253ba619b061a37e1617480209a6a92a107a91'


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    basepath=OLD/'manifest.json';reviewpath=REVIEW/'review_manifest.json';holdpath=REVIEW/'semantic_hold_keys.jsonl'
    if digest(basepath)!=EXPECTED_BASE:raise ValueError('prior gate manifest mismatch')
    review=json.loads(reviewpath.read_text(encoding='utf-8'))
    if digest(holdpath)!=EXPECTED_HOLDS or review['outputs']['semantic_hold_keys.jsonl']!=EXPECTED_HOLDS:
        raise ValueError('hold digest mismatch')
    base=json.loads(basepath.read_text(encoding='utf-8'))
    holds=[json.loads(line) for line in holdpath.read_text(encoding='utf-8').splitlines()]
    keys={(r['source_path'],r['source_sha256'],r['source_line_1based'],r['sample_id']) for r in holds}
    ids={r['sample_id'] for r in holds}
    if len(keys)!=len(holds) or len(holds)!=review['hold_count']:raise ValueError('hold count/identity mismatch')
    for name,meta in base['outputs'].items():
        if digest(OLD/name)!=meta['sha256']:raise ValueError('prior gate file mismatch '+name)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    totals,seen,outputs=Counter(),set(),{}
    with tempfile.TemporaryDirectory(prefix='.real_ai_gate_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        for name,meta in sorted(base['outputs'].items()):
            source=pq.ParquetFile(OLD/name);schema=source.schema_arrow
            columns=('real_ai_review_exact_hold','real_ai_review_hold_by_sample_id','known_hold_combined_v15')
            for col in columns:
                if col in schema.names:raise ValueError('column already exists '+col)
                schema=schema.append(pa.field(col,pa.bool_()))
            counts=Counter();target=stage/name
            with pq.ParquetWriter(target,schema,compression='zstd') as writer:
                for batch in source.iter_batches(batch_size=65536):
                    data=batch.to_pydict();previous=data['known_hold_combined_v14']
                    if any(x is None for x in previous):raise ValueError('missing old flag')
                    rowkeys=list(zip(data['source_path'],data['source_sha256'],data['source_line_one_based'],data['sample_id']))
                    exact=[k in keys for k in rowkeys];seen.update(k for k,hit in zip(rowkeys,exact) if hit)
                    by_id=[sid in ids for sid in data['sample_id']]
                    combined=[bool(a or b or c) for a,b,c in zip(previous,exact,by_id)]
                    table=pa.Table.from_batches([batch])
                    for col,vals in zip(columns,(exact,by_id,combined)):
                        table=table.append_column(col,pa.array(vals,type=pa.bool_()))
                    writer.write_table(table)
                    counts.update({'rows':len(previous),'previous_combined':sum(previous),'new_exact':sum(exact),
                                   'new_by_id':sum(by_id),'newly_flagged':sum(not a and b for a,b in zip(previous,combined)),
                                   'combined_v15':sum(combined)})
            if counts['rows']!=meta['rows']:raise ValueError('row count changed '+name)
            totals.update(counts);outputs[name]={**dict(counts),'sha256':digest(target),'bytes':target.stat().st_size}
        if seen!=keys:raise ValueError('missing exact keys '+str(len(keys-seen)))
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'metadata_flags_only_no_automatic_training_approval',
          'previous_gate_manifest_sha256':digest(basepath),'review_manifest_sha256':digest(reviewpath),
          'semantic_hold_keys_sha256':digest(holdpath),'script_sha256':digest(Path(__file__)),
          'review_hold_keys':len(keys),'exact_keys_matched':len(seen),'counts':dict(totals),'outputs':outputs,
          'limits':['Same sample ID across views is a conservative lead, not proof of identity.',
                    'Other quarantine rules, rights, privacy and split isolation remain unresolved.',
                    'Existing training scripts do not automatically consume this index.',
                    'Unflagged samples are not approved for training or final test.']}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(totals),'exact_keys_matched':len(seen)},ensure_ascii=False))


if __name__=='__main__':main()

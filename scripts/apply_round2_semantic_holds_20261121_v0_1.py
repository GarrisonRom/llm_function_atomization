#!/usr/bin/env python3
"""Add round-two review holds to the existing metadata gate, not data files."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/data_audits/random_semantic_review_gate_20261121_v0_1'
REVIEW=ROOT/'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1'
OUT=ROOT/'outputs/data_audits/random_semantic_review_gate_20261121_v0_2'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    base=json.loads((OLD/'manifest.json').read_text(encoding='utf-8'))
    review=json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf-8'))
    holdfile=REVIEW/'semantic_hold_keys.jsonl'
    if sha(holdfile)!=review['outputs']['semantic_hold_keys.jsonl']:raise ValueError('hold hash mismatch')
    holds=[json.loads(x) for x in holdfile.read_text(encoding='utf-8').splitlines()]
    ids={x['sample_id'] for x in holds}
    exact={(x['source_path'],x['source_sha256'],x['source_line_1based'],x['sample_id']) for x in holds}
    if len(holds)!=len(exact) or len(holds)!=review['hold_count']:raise ValueError('duplicate hold keys')
    for name,meta in base['outputs'].items():
        if sha(OLD/name)!=meta['sha256']:raise ValueError('old gate hash mismatch: '+name)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    totals=Counter(); seen=set(); outputs={}
    with tempfile.TemporaryDirectory(prefix='.round2_gate_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        for name,meta in sorted(base['outputs'].items()):
            inp=pq.ParquetFile(OLD/name); old_schema=inp.schema_arrow
            schema=old_schema.append(pa.field('round2_exact_semantic_hold_source_row',pa.bool_()))
            schema=schema.append(pa.field('round2_semantic_hold_by_sample_id',pa.bool_()))
            schema=schema.append(pa.field('known_hold_combined_v2',pa.bool_()))
            counts=Counter(); out=stage/name
            with pq.ParquetWriter(out,schema,compression='zstd') as writer:
                for batch in inp.iter_batches(batch_size=65536):
                    d=batch.to_pydict(); n=len(d['sample_id'])
                    if any(v is None for v in d['known_hold_combined']):raise ValueError('missing existing flag')
                    keys=list(zip(d['source_path'],d['source_sha256'],d['source_line_one_based'],d['sample_id']))
                    exact_hit=[x in exact for x in keys]; seen.update(x for x,h in zip(keys,exact_hit) if h)
                    id_hit=[x in ids for x in d['sample_id']]
                    combined=[bool(a or b) for a,b in zip(d['known_hold_combined'],id_hit)]
                    table=pa.Table.from_batches([batch])
                    table=table.append_column('round2_exact_semantic_hold_source_row',pa.array(exact_hit,type=pa.bool_()))
                    table=table.append_column('round2_semantic_hold_by_sample_id',pa.array(id_hit,type=pa.bool_()))
                    table=table.append_column('known_hold_combined_v2',pa.array(combined,type=pa.bool_()))
                    writer.write_table(table)
                    counts.update({'rows':n,'previous_combined':sum(d['known_hold_combined']),
                                   'round2_exact':sum(exact_hit),'round2_by_id':sum(id_hit),'combined_v2':sum(combined)})
            if counts['rows']!=meta['rows']:raise ValueError('row count mismatch: '+name)
            totals.update(counts); outputs[name]={**dict(counts),'sha256':sha(out),'bytes':out.stat().st_size}
        if seen!=exact:raise ValueError(f'{len(exact-seen)} reviewed source rows not found')
        m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'metadata_flags_only_no_automatic_training_approval',
           'previous_gate_manifest_sha256':sha(OLD/'manifest.json'),'round2_review_manifest_sha256':sha(REVIEW/'review_manifest.json'),
           'round2_hold_keys_sha256':sha(holdfile),'script_sha256':sha(Path(__file__)),
           'round2_hold_keys':len(exact),'round2_exact_keys_matched':len(seen),'counts':dict(totals),'outputs':outputs,
           'limits':['Sample ID matches across views are conservative leads, not proven duplicate content.',
                     'Other quarantine rules, rights, privacy and split independence remain unresolved.',
                     'Existing training scripts do not automatically consume this index.',
                     'All records remain unapproved for training or final test.']}
        (stage/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(totals),'round2_exact_keys_matched':len(seen)}))


if __name__=='__main__':main()

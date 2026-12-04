#!/usr/bin/env python3
"""Merge multilingual and choice review holds into the existing metadata gate."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/data_audits/random_semantic_review_gate_20261122_v0_6'
REVIEW = ROOT / 'outputs/data_audits/ai_semantic_review_multilingual_choice_20261122_v0_1'
OUT = ROOT / 'outputs/data_audits/random_semantic_review_gate_20261122_v0_7'
EXPECTED_BASE = '4b30b60d53f348ed6e1c2b44115d3a010cc83927e308bf9a61a237b35984b5a0'
EXPECTED_REVIEW = '1c9aa43c98c5c963e9c3c39458deba95ba95bde47eaccbe7492bba715d671010'


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    base_path = OLD / 'manifest.json'
    review_path = REVIEW / 'review_manifest.json'
    hold_path = REVIEW / 'semantic_hold_keys.jsonl'
    if digest(base_path) != EXPECTED_BASE or digest(review_path) != EXPECTED_REVIEW:
        raise ValueError('Baseline or review manifest digest differs')
    base = json.loads(base_path.read_text(encoding='utf-8'))
    review = json.loads(review_path.read_text(encoding='utf-8'))
    if digest(hold_path) != review['outputs']['semantic_hold_keys.jsonl']:
        raise ValueError('Hold file digest does not match direct-review manifest')
    holds = [json.loads(line) for line in hold_path.read_text(encoding='utf-8').splitlines()]
    keys = {(x['source_path'], x['source_sha256'], x['source_line_1based'], x['sample_id']) for x in holds}
    ids = {x['sample_id'] for x in holds}
    if len(keys) != len(holds) or len(holds) != review['hold_count']:
        raise ValueError('Duplicate or mismatched hold keys')
    for name, meta in base['outputs'].items():
        if digest(OLD / name) != meta['sha256']:
            raise ValueError('Prior gate digest mismatch: ' + name)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    totals, seen, outputs = Counter(), set(), {}
    with tempfile.TemporaryDirectory(prefix='.ai_gate_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        for name, meta in sorted(base['outputs'].items()):
            source = pq.ParquetFile(OLD / name)
            schema = source.schema_arrow
            for column in ('multilingual_choice_ai_review_exact_hold', 'multilingual_choice_ai_review_hold_by_sample_id', 'known_hold_combined_v9'):
                if column in schema.names:
                    raise ValueError('Column already exists: ' + column)
                schema = schema.append(pa.field(column, pa.bool_()))
            counts, target = Counter(), stage / name
            with pq.ParquetWriter(target, schema, compression='zstd') as writer:
                for batch in source.iter_batches(batch_size=65536):
                    data = batch.to_pydict()
                    previous = data['known_hold_combined_v8']
                    if any(x is None for x in previous):
                        raise ValueError('Missing prior hold flag')
                    rowkeys = list(zip(data['source_path'], data['source_sha256'],
                                       data['source_line_one_based'], data['sample_id']))
                    exact = [key in keys for key in rowkeys]
                    seen.update(key for key, hit in zip(rowkeys, exact) if hit)
                    id_hit = [sid in ids for sid in data['sample_id']]
                    combined = [bool(a or b or c) for a, b, c in zip(previous, exact, id_hit)]
                    new = [not a and b for a, b in zip(previous, combined)]
                    table = pa.Table.from_batches([batch])
                    for column, values in zip(('multilingual_choice_ai_review_exact_hold','multilingual_choice_ai_review_hold_by_sample_id','known_hold_combined_v9'),
                                              (exact, id_hit, combined)):
                        table = table.append_column(column, pa.array(values, type=pa.bool_()))
                    writer.write_table(table)
                    counts.update({'rows': len(previous), 'previous_combined': sum(previous),
                                   'new_exact': sum(exact), 'new_by_id': sum(id_hit),
                                   'newly_flagged': sum(new), 'combined_v9': sum(combined)})
            if counts['rows'] != meta['rows']:
                raise ValueError('Row count changed: ' + name)
            totals.update(counts)
            outputs[name] = {**dict(counts), 'sha256': digest(target), 'bytes': target.stat().st_size}
        if seen != keys:
            raise ValueError(f'{len(keys-seen)} source keys not found in baseline')
        manifest = {
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'status': 'metadata_flags_only_no_automatic_training_approval',
            'previous_gate_manifest_sha256': digest(base_path),
            'review_manifest_sha256': digest(review_path),
            'semantic_hold_keys_sha256': digest(hold_path),
            'script_sha256': digest(Path(__file__)),
            'review_hold_keys': len(keys), 'exact_keys_matched': len(seen),
            'counts': dict(totals), 'outputs': outputs,
            'limits': ['A matching sample ID across views is a conservative lead, not proof of identical content.',
                       'Other quarantine rules, rights, privacy, and split isolation remain unresolved.',
                       'Existing training scripts do not automatically consume this index.',
                       'No candidate is approved for training or final test by this flag view.'],
        }
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts': dict(totals), 'exact_keys_matched': len(seen)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

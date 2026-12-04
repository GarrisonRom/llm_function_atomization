from pathlib import Path
import collections
import hashlib
import json
import sys

root = Path(__file__).resolve().parents[1]
if (root / '.deps/pyarrow').exists():
    sys.path.insert(0, str(root / '.deps/pyarrow'))
import pyarrow.parquet as pq

dataset = root / 'data/processed/function_gradient_matched/v1.1'
final = root / 'data/processed/functional_atoms/v0.10.2/final_test/references.jsonl'
output = root / 'outputs/data_audits/function_gradient_matched_v1_1/final_group_metadata_audit.json'
if output.exists():
    raise FileExistsError(output)

groups, parent_ids = {}, {}
for split, bit in (('candidate_train', 1), ('candidate_validation', 2)):
    parquet = pq.ParquetFile(dataset / split / 'produce.parquet')
    for batch in parquet.iter_batches(batch_size=4096, columns=['group_keys', 'parent_sample_id']):
        for row in batch.to_pylist():
            parent_ids[row['parent_sample_id']] = parent_ids.get(row['parent_sample_id'], 0) | bit
            for group in row['group_keys']:
                groups[group] = groups.get(group, 0) | bit

digest = hashlib.sha256()
counts = collections.Counter()
overlap_groups = set()
with final.open('rb') as stream:
    for line in stream:
        digest.update(line)
        record = json.loads(line)
        counts['final_records'] += 1
        keys = record.get('group_keys')
        if not isinstance(keys, list) or not keys or not all(isinstance(g, str) and g for g in keys):
            counts['missing_or_invalid_group_keys'] += 1
            keys = []
        mask = 0
        for group in keys:
            mask |= groups.get(group, 0)
            if groups.get(group, 0):
                overlap_groups.add(group)
        counts['final_records_with_train_group'] += bool(mask & 1)
        counts['final_records_with_validation_group'] += bool(mask & 2)
        sample_mask = parent_ids.get(record.get('sample_id'), 0)
        counts['final_sample_id_equals_train_parent_id'] += bool(sample_mask & 1)
        counts['final_sample_id_equals_validation_parent_id'] += bool(sample_mask & 2)
        # Answer fields are never extracted, printed, stored, or used for construction.

report = {
    'status': 'complete' if not counts['missing_or_invalid_group_keys'] else 'incomplete_missing_group_metadata',
    'final_reference_file_sha256': digest.hexdigest(),
    **dict(counts),
    'distinct_overlapping_group_keys': len(overlap_groups),
    'scope': 'exact supplied group keys and parent sample IDs only; no semantic duplicate or pretraining check',
    'handling': 'reference file was parsed in memory; only group_keys and sample_id were extracted for counts; answers were not printed, stored, or used to build data',
}
with output.open('x', encoding='utf8') as out:
    json.dump(report, out, ensure_ascii=False, indent=2)
    out.write('\n')
print('FINAL_GROUP_AUDIT', json.dumps(report, ensure_ascii=True), flush=True)


from pathlib import Path
import collections
import json
import sys

root = Path(__file__).resolve().parents[1]
if (root / '.deps/pyarrow').exists():
    sys.path.insert(0, str(root / '.deps/pyarrow'))
import pyarrow.parquet as pq

dataset = root / 'data/processed/function_gradient_matched/v1.1'
summary = {}
for split in ('candidate_train', 'candidate_validation'):
    records = collections.Counter()
    unique = collections.defaultdict(collections.Counter)
    parquet = pq.ParquetFile(dataset / split / 'produce.parquet')
    for batch in parquet.iter_batches(batch_size=4096, columns=['task_family', 'material_sha256']):
        for row in batch.to_pylist():
            family = row['task_family']
            records[family] += 1
            unique[family][row['material_sha256']] += 1
    summary[split] = {
        family: {'source_record_groups': records[family], 'distinct_builder_material_hashes': len(items),
                 'max_records_sharing_material': max(items.values())}
        for family, items in sorted(unique.items())
    }
path = root / 'outputs/data_audits/function_gradient_matched_v1_1/material_cardinality.json'
with path.open('x', encoding='utf8') as out:
    json.dump(summary, out, ensure_ascii=False, indent=2)
    out.write('\n')
print('MATERIAL_CARDINALITY', json.dumps(summary, ensure_ascii=True), flush=True)


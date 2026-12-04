#!/usr/bin/env python3
"""Stream a matched Parquet partition as SFT or answer-free request JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / '.deps/pyarrow').exists():
    sys.path.insert(0, str(ROOT / '.deps/pyarrow'))
import pyarrow.parquet as pq

OPS = ('produce', 'judge', 'choose', 'change')
DEFAULT = ROOT / 'data/processed/function_gradient_matched/v1.1'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT)
    parser.add_argument('--split', choices=('candidate_train', 'candidate_validation', 'final_test'), required=True)
    parser.add_argument('--operation', choices=OPS + ('all',), required=True)
    parser.add_argument('--view', choices=('sft', 'request'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    manifest = json.loads((dataset / 'manifest.json').read_text(encoding='utf8'))
    final = args.split == 'final_test'
    expected_status = ('built_held_out_candidate_not_independently_human_reviewed' if final else
                       'built_rule_checked_candidate_not_human_reviewed')
    if manifest['status'] != expected_status:
        raise ValueError('unexpected dataset status')
    if final and args.view != 'request':
        raise ValueError('held-out data may only be exported as answer-free requests')
    operations = OPS if args.operation == 'all' else (args.operation,)
    sources = []
    for operation in operations:
        relative = f'{"requests" if final else args.split}/{operation}.parquet'
        source = dataset / relative
        metadata = manifest['files'].get(relative)
        if not metadata or sha(source) != metadata['sha256']:
            raise ValueError('missing or mismatched source ' + relative)
        sources.append((source, metadata['rows']))
    output = args.output.resolve()
    temporary = output.with_name(output.name + '.partial')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or temporary.exists():
        raise FileExistsError(output)
    columns = ['sample_id', 'pair_id', 'operation', 'task_family', 'language', 'instruction_language',
               'source_dataset', 'source_license', 'group_keys', 'prompt', 'input_spans']
    if args.view == 'sft':
        columns += ['target', 'output_spans']
    count = 0
    with temporary.open('x', encoding='utf8', newline='\n') as out:
        for source, expected_count in sources:
            actual = 0
            parquet = pq.ParquetFile(source)
            for batch in parquet.iter_batches(batch_size=1024, columns=columns):
                for row in batch.to_pylist():
                    actual += 1
                    messages = [{'role': 'user', 'content': row.pop('prompt')}]
                    if args.view == 'sft':
                        messages.append({'role': 'assistant', 'content': row.pop('target')})
                    row['messages'] = messages
                    row['review_status'] = 'unreviewed'
                    out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
            if actual != expected_count:
                raise ValueError('row count mismatch ' + str(source))
            count += actual
    os.replace(temporary, output)
    print(json.dumps({'status': 'exported', 'view': args.view, 'split': args.split,
                      'operation': args.operation, 'rows': count, 'file_sha256': sha(output),
                      'note': 'SFT source references and span labels remain unreviewed; records are ordered by source partition.'},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()


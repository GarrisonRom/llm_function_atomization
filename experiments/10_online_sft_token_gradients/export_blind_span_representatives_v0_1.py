#!/usr/bin/env python3
"""Decode frozen anonymous-cluster representatives for human inspection.

Text and answer-level labels are attached only after label-free clustering is
finished. The response label does not certify the function of a local span.
"""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1'
MIL = BASE / 'unlabeled_span_mil_v0_1'
STRUCTURE = MIL / 'unlabeled_structure_refined'
INDEX = BASE / 'overlapping_span_analysis_scaled_v0_2/span_index.jsonl.gz'
CAPTURE = BASE / 'overlapping_span_sft_scaled_v0_2/sequences'
MODEL = ROOT / 'models/base/qwen3_1_7b'
DEST = STRUCTURE / 'decoded_representatives_v0_1.jsonl'
SUMMARY = STRUCTURE / 'decoded_representatives_v0_1_summary.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    if DEST.exists() or SUMMARY.exists():
        raise FileExistsError('refusing to overwrite decoded representatives')
    structure = json.loads((STRUCTURE / 'summary.json').read_text(encoding='utf8'))
    provenance = json.loads((MIL / 'blind_index_provenance.json').read_text(encoding='utf8'))
    if structure['status'] != 'complete' or not structure['label_free'] or provenance['index_sha256'] != sha(INDEX):
        raise ValueError('frozen label-free cluster or index provenance mismatch')
    representatives = json.loads((STRUCTURE / 'anonymous_representatives.json').read_text(encoding='utf8'))['representatives']
    wanted = {row['span_index']: row for row in representatives}
    if len(wanted) != len(representatives):
        raise ValueError('duplicate representative index')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    found = {}
    with gzip.open(INDEX, 'rt', encoding='utf8') as stream:
        for line in stream:
            index = json.loads(line)
            if index['index'] not in wanted:
                continue
            rep = wanted[index['index']]
            if (index['start'], index['end']) != (rep['start'], rep['end']):
                raise ValueError('representative and original index differ')
            meta_path = (ROOT / index['metadata_file']).resolve()
            if not meta_path.is_relative_to(CAPTURE.resolve()):
                raise ValueError('metadata outside capture directory')
            meta = json.loads(meta_path.read_text(encoding='utf8'))
            if meta['sample_id'] != index['sample_id'] or meta['operation'] != index['operation']:
                raise ValueError('source metadata mismatch')
            ids = meta['target_token_ids']
            start, end = index['start'], index['end']
            if ids[-1] != tokenizer.eos_token_id or not (0 <= start < end <= len(ids) - 1 and 5 <= end - start <= 15):
                raise ValueError('window or target EOS invalid')
            found[index['index']] = {**rep, 'sample_id': index['sample_id'], 'step': index['step'],
                'answer_function_weak_label_posthoc': index['operation'], 'source_dataset': meta['source_dataset'],
                'task_family': index['task_family'], 'span_text': tokenizer.decode(ids[start:end], skip_special_tokens=True),
                'complete_reference_answer': tokenizer.decode(ids[:-1], skip_special_tokens=True),
                'span_token_ids': ids[start:end], 'metadata_sha256': sha(meta_path)}
    if set(found) != set(wanted):
        raise ValueError('representative source rows missing')
    rows = sorted(found.values(), key=lambda r: (r['anonymous_cluster'], -r['core_cosine_in_sketch']))
    with DEST.open('x', encoding='utf8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    result = {'status': 'complete', 'representatives': len(rows),
              'representatives_by_cluster': dict(Counter(str(r['anonymous_cluster']) for r in rows)),
              'frozen_structure_sha256': sha(STRUCTURE / 'summary.json'), 'index_sha256': sha(INDEX),
              'representative_index_sha256': sha(STRUCTURE / 'anonymous_representatives.json'),
              'output_sha256': sha(DEST), 'script_sha256': sha(Path(__file__)),
              'interpretation': 'Labels belong to the whole answer and were attached after blind cluster discovery.',
              'limitations': ['The selected span may not have the whole answer\'s function.',
                 'Tokens at a window boundary may not form a whole word or sentence.',
                 'The core similarity is approximate in a 512-dimensional sketch.']}
    with SUMMARY.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('DECODED_REPRESENTATIVES_COMPLETE', json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

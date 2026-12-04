#!/usr/bin/env python3
"""Find full target-token sequences inside actual prompt-token prefixes."""
from __future__ import annotations
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/paper_pipeline_exploratory_20261123_v0_1'
SOURCES = [BASE / 'gradient_capture/plan/private_selection.jsonl', BASE / 'data_manifest/expert_train.jsonl']
OUT = ROOT / 'outputs/data_audits/tokenized_prompt_echo_20261124_v1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def occurrences(text, pattern):
    if not pattern:
        return []
    # KMP prefix lengths for a token-id pattern; all indices are zero-based.
    prefix = [0] * len(pattern)
    for j in range(1, len(pattern)):
        q = prefix[j - 1]
        while q and pattern[q] != pattern[j]:
            q = prefix[q - 1]
        if pattern[q] == pattern[j]:
            q += 1
        prefix[j] = q
    q, found = 0, []
    for t, token in enumerate(text):
        while q and pattern[q] != token:
            q = prefix[q - 1]
        if pattern[q] == token:
            q += 1
        if q == len(pattern):
            found.append(t - len(pattern) + 1)
            q = prefix[q - 1]
    return found


def main():
    before = {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in SOURCES}
    if shutil.disk_usage(ROOT).free < 35 * 1024**3:
        raise RuntimeError('disk reserve below 35 GiB')
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / 'flagged.jsonl'
    counts, ids, groups = Counter(), defaultdict(set), defaultdict(set)
    with path.open('x', encoding='utf-8', newline='\n') as output:
        for source in SOURCES:
            source_name = str(source.relative_to(ROOT)).replace('\\', '/')
            with source.open(encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    row = json.loads(line)
                    op = row.get('operation') or 'missing_operation'
                    part = row.get('partition') or 'missing_partition'
                    key = source_name + '|' + part + '|' + op
                    counts[key + '|rows'] += 1
                    enc = row.get('tokenized', {})
                    x = enc.get('input_ids')
                    p, n = enc.get('prompt_length'), enc.get('answer_length')
                    if (not isinstance(x, list) or not isinstance(p, int) or not isinstance(n, int)
                            or p < 0 or n < 0 or p + n > len(x) or not all(isinstance(t, int) for t in x)):
                        counts[key + '|invalid_token_metadata'] += 1
                        continue
                    if n == 0:
                        counts[key + '|empty_target'] += 1
                        continue
                    # answer_length refers to body tokens; EOS is excluded from it.
                    if enc.get('eos_in_span') is not False or not isinstance(enc.get('eos_in_training'), bool):
                        counts[key + '|unexpected_eos_metadata'] += 1
                        continue
                    expected = p + n + int(enc['eos_in_training'])
                    if expected != len(x):
                        counts[key + '|unexpected_token_length'] += 1
                        continue
                    matches = occurrences(x[:p], x[p:p + n])
                    counts[key + '|valid_compared'] += 1
                    if matches:
                        counts[key + '|full_target_in_prompt'] += 1
                        ids[source_name].add(row.get('sample_id'))
                        groups[source_name].add(row.get('material_group_id'))
                        result = {'manifest': source_name, 'line_1based': line_no,
                            'sample_id': row.get('sample_id'), 'operation': op, 'partition': part,
                            'material_group_id': row.get('material_group_id'), 'source_dataset': row.get('source_dataset'),
                            'prompt_length_tokens': p, 'answer_length_tokens_excluding_eos': n,
                            'matching_prompt_start_token_offsets': matches,
                            'status': 'needs_context_review_reference_may_be_copied', 'training_approval': False}
                        output.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
    after = {str(p.relative_to(ROOT)).replace('\\', '/'): digest(p) for p in SOURCES}
    if before != after:
        raise RuntimeError('source files changed during scan; results invalid')
    report = {'status': 'complete_flags_only_no_data_deleted', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'counts_by_manifest_partition_operation': dict(counts),
        'unique_flagged_ids_by_manifest': {k: len(v) for k, v in ids.items()},
        'unique_flagged_material_groups_by_manifest': {k: len(v) for k, v in groups.items()},
        'inputs_sha256': before, 'flagged_sha256': digest(path), 'script_sha256': digest(Path(__file__)),
        'limits': ['full exact target-token subsequence only; partial copies and paraphrases are missed',
            'tokenization at a different boundary can prevent an otherwise textual match',
            'EOS is excluded; genuine conversation may contain a previous assistant answer',
            'counts are separate per manifest and can overlap; no examples were removed',
            'no conclusion about unscanned sources or final test isolation']}
    (OUT / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

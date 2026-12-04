#!/usr/bin/env python3
"""Audit character-role to token coverage in the prepared candidate set."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/training/matched_gradient_observation_v1_1.json'
SPLITS = ('candidate_train', 'candidate_validation')
OPS = ('produce', 'judge', 'choose', 'change')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def count_roles(text, spans, offsets):
    """Return strict and overlapping-token counts by role plus token roles."""
    if not text or not spans:
        raise ValueError('empty target or output spans')
    starts, ends = [], []
    character_counts = Counter()
    next_start = 0
    for span in spans:
        start, end, role = span['start'], span['end'], span['role']
        if (not isinstance(start, int) or not isinstance(end, int)
                or not isinstance(role, str) or not role or start != next_start
                or end <= start or end > len(text)):
            raise ValueError('output spans must continuously cover target')
        if span.get('field') != 'target':
            raise ValueError('unexpected output-span field')
        starts.append(start)
        ends.append(end)
        character_counts[role] += end - start
        next_start = end
    if next_start != len(text):
        raise ValueError('output spans do not cover target')

    strict, overlapping = Counter(), Counter()
    token_roles = []
    for start, end in offsets:
        if start == end:
            token_roles.append('unknown')
            continue
        if start < 0 or start > end or end > len(text):
            raise ValueError('invalid tokenizer offset')
        index = bisect_right(starts, start) - 1
        if index < 0:
            role = 'unknown'
        elif end <= ends[index]:
            role = spans[index]['role']
            strict[role] += 1
        else:
            role = 'boundary'
        token_roles.append(role)

        index = bisect_right(ends, start)
        touched = set()
        while index < len(spans) and starts[index] < end:
            touched.add(spans[index]['role'])
            index += 1
        for name in touched:
            overlapping[name] += 1

    return character_counts, strict, overlapping, token_roles


def main():
    started = time.monotonic()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['output_directory']
    data = base / 'data'
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if (manifest['status'] != 'complete_candidate_labels_unreviewed'
            or manifest['config_sha256'] != sha256(CONFIG)):
        raise ValueError('candidate data/config mismatch')
    destination = base / 'token_role_coverage_v1_1'
    partial = destination.with_name(destination.name + '.partial')
    if destination.exists() or partial.exists():
        raise FileExistsError(destination)
    model = ROOT / cfg['model']
    for name, expected in manifest['tokenizer_file_sha256'].items():
        if sha256(model / name) != expected:
            raise ValueError('tokenizer hash mismatch: ' + name)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError('fast tokenizer with EOS required')

    totals = Counter()
    samples = Counter()
    roles = defaultdict(Counter)
    all_ids = set()
    for split in SPLITS:
        info = manifest['files'][split]
        source = data / info['path']
        if sha256(source) != info['sha256']:
            raise ValueError('prepared partition hash mismatch: ' + split)
        with gzip.open(source, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                sample_id = row['sample_id']
                if sample_id in all_ids or row['split'] != split or row['operation'] not in OPS:
                    raise ValueError('duplicate or invalid sample: ' + sample_id)
                all_ids.add(sample_id)
                text = row['target']
                encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                cached = row['tokenized']
                target_ids = cached['input_ids'][cached['prompt_length']:]
                if target_ids != encoded['input_ids'] + [tokenizer.eos_token_id]:
                    raise ValueError('token IDs do not match prepared data: ' + sample_id)
                char_counts, strict, overlap, strict_roles = count_roles(
                    text, row['output_spans'], encoded['offset_mapping'])
                if cached['target_roles'] != strict_roles + ['eos']:
                    raise ValueError('token roles do not match prepared data: ' + sample_id)
                family, op = row['task_family'], row['operation']
                source_name, language = row['source_dataset'], row['language']
                if not all(isinstance(value, str) and value for value in (family, source_name, language)):
                    raise ValueError('missing grouping metadata: ' + sample_id)
                groups = [
                    ('family', split, family, op),
                    ('family_language', split, family, op, language),
                    ('family_source_language', split, family, op, source_name, language),
                ]
                for group in groups:
                    totals[group] += 1
                    for name, char_n in char_counts.items():
                        stats = roles[(*group, name)]
                        strict_n, overlap_n = strict[name], overlap[name]
                        if strict_n > overlap_n:
                            raise ValueError('strict token missing from overlap set')
                        stats['rows_with_character_role'] += 1
                        stats['rows_with_strict_token'] += int(strict_n > 0)
                        stats['rows_with_overlap_token'] += int(overlap_n > 0)
                        stats['rows_only_boundary_overlap'] += int(strict_n == 0 and overlap_n > 0)
                        stats['rows_without_any_overlap'] += int(overlap_n == 0)
                        stats['characters'] += char_n
                        stats['strict_tokens'] += strict_n
                        stats['overlapping_tokens'] += overlap_n
                    samples[(*group, 'all_tokens')] += len(strict_roles)
                    samples[(*group, 'boundary_tokens')] += strict_roles.count('boundary')
                    samples[(*group, 'unknown_tokens')] += strict_roles.count('unknown')
        print('ROLE_COVERAGE_READ', split, len(all_ids), flush=True)

    if len(all_ids) != manifest['rows']:
        raise ValueError('prepared row count mismatch')
    result_rows = []
    for key, stats in sorted(roles.items()):
        group, name = key[:-1], key[-1]
        row_total = totals[group]
        result_rows.append({'keys': list(key), 'rows_total': row_total,
                            'rows_without_character_role': row_total - stats['rows_with_character_role'],
                            **{name: int(stats[name]) for name in (
                                'rows_with_character_role', 'rows_with_strict_token',
                                'rows_with_overlap_token', 'rows_only_boundary_overlap',
                                'rows_without_any_overlap', 'characters', 'strict_tokens',
                                'overlapping_tokens')}})
    sample_rows = [{'keys': list(group), 'rows': count,
                    'target_tokens_excluding_eos': samples[(*group, 'all_tokens')],
                    'boundary_tokens': samples[(*group, 'boundary_tokens')],
                    'unknown_tokens': samples[(*group, 'unknown_tokens')]}
                   for group, count in sorted(totals.items())]
    report = {
        'status': 'complete_automatic_roles_unreviewed',
        'prepared_manifest_sha256': sha256(manifest_path),
        'config_sha256': sha256(CONFIG),
        'audit_script_sha256': sha256(Path(__file__)),
        'tokenizer_file_sha256': manifest['tokenizer_file_sha256'],
        'samples': len(all_ids), 'role_coverage': result_rows,
        'token_boundary_coverage': sample_rows,
        'elapsed_seconds': round(time.monotonic() - started, 2),
        'limitations': [
            'Character roles are automatically produced and are not human reviewed.',
            'Overlapping tokens may belong to multiple roles; their gradients cannot be divided by character.',
            'Candidate sampling is balanced and does not estimate source-population prevalence.',
            'Coverage does not evaluate the correctness of a role or the usefulness of its gradient.',
            'Exact tokenizer agreement was checked; held-out test answers were not read.',
        ],
    }
    partial.mkdir(parents=True)
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    if destination.exists():
        raise FileExistsError(destination)
    os.replace(partial, destination)
    print('ROLE_COVERAGE_COMPLETE', len(all_ids), str(destination / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()

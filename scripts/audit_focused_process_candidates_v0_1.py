#!/usr/bin/env python3
"""Flag possible sensitive content and describe writing systems, without exporting text.

This is a conservative review aid, not a complete privacy or language detector.
It reads only the focused unreviewed pool and the 16-row capture pilot.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOCUSED = ROOT / 'data/processed/gradient_process_candidates/v0.10_focused_process_review'
PILOT = ROOT / 'data/processed/gradient_process_candidates/v0.8_manual_screened_pilot'
DEST = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/focused_process_safety_script_audit_v0_1'

PATTERNS = {
    'email_like': re.compile(r'(?i)\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b'),
    'credential_uri_like': re.compile(r'(?i)\b[a-z][a-z0-9+.-]{1,24}://[^\s/@:]{1,100}:[^\s/@]{1,100}@'),
    'private_key_header': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    'known_token_shape': re.compile(r'\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b'),
    'credential_assignment_like': re.compile(r'(?i)\b(?:api[_-]?key|access[_-]?token|client[_-]?secret|password|passwd)\b\s*[:=]\s*[\"\']?[^\s\"\'<>]{6,}'),
    'telephone_like': re.compile(r'(?<![\w\d])(?:\+?\d[\d ()\-.]{5,}\d)(?![\w\d])'),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def marks(values):
    found = set()
    for value in values:
        for name, pattern in PATTERNS.items():
            if pattern.search(value):
                found.add(name)
    return sorted(found)


def scripts(text):
    # Script is descriptive; a writing system does not uniquely determine a language.
    out = set()
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, '')
        for tag, prefixes in (
            ('latin', ('LATIN ',)), ('han', ('CJK UNIFIED IDEOGRAPH-', 'CJK COMPATIBILITY IDEOGRAPH-')),
            ('cyrillic', ('CYRILLIC ',)), ('arabic', ('ARABIC ',)),
            ('japanese_kana', ('HIRAGANA ', 'KATAKANA ')), ('hangul', ('HANGUL ',)),
            ('devanagari', ('DEVANAGARI ',)),
        ):
            if name.startswith(prefixes):
                out.add(tag)
                break
        else:
            out.add('other_letter')
    return sorted(out)


def main():
    if DEST.exists():
        raise FileExistsError(f'output exists: {DEST}')
    manifest_path = FOCUSED / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    focused_file = FOCUSED / 'focused_review.jsonl.gz'
    if sha(focused_file) != manifest['files'][focused_file.name]['sha256']:
        raise ValueError('focused file hash mismatch')
    pilot_manifest = json.loads((PILOT / 'manifest.json').read_text(encoding='utf8'))
    pilot_file = PILOT / 'candidate_train.jsonl.gz'
    if sha(pilot_file) != pilot_manifest['selection']['candidate_train']['sha256']:
        raise ValueError('pilot file hash mismatch')
    counts = Counter()
    routes = Counter()
    writing = Counter()
    index = []
    with gzip.open(focused_file, 'rt', encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            text_parts = list(strings(row['input'])) + list(strings(row['original_completions_and_annotations']))
            flags = marks(text_parts)
            counts['focused_rows'] += 1
            if flags:
                counts['focused_with_any_flag'] += 1
                for flag in flags:
                    counts['focused/' + flag] += 1
                index.append({'pool': 'focused_review', 'sample_id': row['sample_id'], 'flags': flags})
            for route in row['focused_route_cues']:
                routes[route] += 1
                if flags:
                    routes[route + '/any_flag'] += 1
            tags = scripts(row['input']['original_instruction'])
            for tag in tags:
                writing['focused_prompt/' + tag] += 1
            if tags == ['latin']:
                writing['focused_prompt/latin_only'] += 1
    with gzip.open(pilot_file, 'rt', encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            counts['pilot_rows'] += 1
            flags = marks([row['prompt'], row['target']])
            if flags:
                counts['pilot_with_any_flag'] += 1
                for flag in flags:
                    counts['pilot/' + flag] += 1
                index.append({'pool': 'capture_pilot', 'sample_id': row['sample_id'], 'flags': flags})
            for tag in scripts(row['prompt'] + '\n' + row['target']):
                writing['pilot_prompt_or_target/' + tag] += 1
    if counts['focused_rows'] != manifest['files'][focused_file.name]['records']:
        raise ValueError('focused record count mismatch')
    if counts['pilot_rows'] != pilot_manifest['selection']['candidate_train']['rows']:
        raise ValueError('pilot record count mismatch')
    DEST.mkdir(parents=True)
    with (DEST / 'flagged_sample_ids.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for row in index:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    result = {
        'status': 'complete_heuristic_audit_not_privacy_clearance',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha(Path(__file__)),
        'focused_input_sha256': sha(focused_file),
        'pilot_input_sha256': sha(pilot_file),
        'counts': dict(sorted(counts.items())),
        'route_counts': dict(sorted(routes.items())),
        'prompt_writing_system_counts_overlapping': dict(sorted(writing.items())),
        'flagged_index_sha256': sha(DEST / 'flagged_sample_ids.jsonl'),
        'limitations': [
            'Patterns miss names, addresses, nonstandard secrets and many other sensitive contents; absence of a flag is not clearance.',
            'Phone, credential and email patterns produce false positives, including examples and public contact details.',
            'Prompt and all provided model answers or annotations are checked individually; no flagged string is stored.',
            'Writing-system counts are overlapping and do not prove English or another language.',
            'Rows are retained in their existing pool; flagged IDs indicate isolation for manual review rather than automatic deletion.',
        ],
    }
    (DEST / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('FOCUSED_AUDIT_COMPLETE', json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

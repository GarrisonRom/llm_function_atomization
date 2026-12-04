#!/usr/bin/env python3
"""Flag exact protected-input overlaps and sensitive patterns for Aya review leads.

This is an index audit, not a train split, semantic review or privacy clearance.
Only project input fields are read from protected data, never reference answers.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_focused_process_candidates_v0_1 import marks
from build_function_process_candidates_v0_2 import project_strings

INDEX = ROOT / 'data/processed/gradient_process_candidates/v0.11_aya_multilingual_review_index'
SOURCE = ROOT / 'data/processed/functional_atoms_scale/v0.6/auxiliary/aya_multilingual_unclassified.jsonl'
DEST = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/aya_process_review_index_audit_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')
PROTECTED = (
    'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl',
    'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl',
    'data/processed/gradient_process_candidates/v0.2_human_feedback_review/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.3_dialogue_judgment_review/candidate_validation.jsonl.gz',
    'data/processed/gradient_process_candidates/v0.7_natural_decision_review/candidate_validation.jsonl.gz',
)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def hashed(text):
    return hashlib.sha256(normalize(text).encode('utf8')).hexdigest()


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('audit destination or staging already exists')
    manifest = json.loads((INDEX / 'manifest.json').read_text(encoding='utf8'))
    index_path = INDEX / manifest['index']['file']
    if sha(index_path) != manifest['index']['sha256'] or sha(SOURCE) != manifest['source_file_sha256']:
        raise ValueError('source/index hash mismatch')
    ids = {r['sample_id']: r for r in read(index_path)}
    if len(ids) != manifest['index']['rows']:
        raise ValueError('duplicate or missing lead ids')
    by_hash = defaultdict(set)
    flags_by_id = {}
    matched = set()
    for row in read(SOURCE):
        sample_id = row['sample_id']
        if sample_id not in ids:
            continue
        if sample_id in matched:
            raise ValueError('duplicate matched source id')
        matched.add(sample_id)
        prompt = row['input']
        if len(normalize(prompt)) >= 40:
            by_hash[hashed(prompt)].add(ids[sample_id]['source_group'])
        flags_by_id[sample_id] = marks([prompt, row['source_reference']])
    if matched != set(ids):
        raise ValueError('lead id missing from source')
    protected_groups = set()
    hashes = {}
    for name in PROTECTED:
        path = ROOT / name
        hashes[name] = sha(path)
        for row in read(path):
            for value in project_strings(row.get('input', {})):
                if len(normalize(value)) >= 40:
                    protected_groups.update(by_hash.get(hashed(value), ()))
        print('SCANNED_PROTECTED', name, 'matched_groups', len(protected_groups), flush=True)
    help_dir = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
    help_manifest = json.loads((help_dir / 'manifest.json').read_text(encoding='utf8'))
    help_val = help_dir / help_manifest['selection']['candidate_validation']['file']
    if sha(help_val) != help_manifest['selection']['candidate_validation']['sha256']:
        raise ValueError('natural validation hash mismatch')
    hashes[str(help_val.relative_to(ROOT))] = sha(help_val)
    for row in read(help_val):
        value = row['prompt']
        if len(normalize(value)) >= 40:
            protected_groups.update(by_hash.get(hashed(value), ()))
    result_rows, counts, language_counts = [], Counter(), Counter()
    for sample_id, info in ids.items():
        flags = flags_by_id[sample_id]
        exact = info['source_group'] in protected_groups
        if exact:
            disposition = 'protected_exact_group_quarantine'
        elif flags:
            disposition = 'sensitive_pattern_review'
        else:
            disposition = 'unflagged_still_unreviewed_and_overlap_unresolved'
        counts['total'] += 1
        counts[disposition] += 1
        if flags:
            counts['with_any_sensitive_pattern'] += 1
        for flag in flags:
            counts['pattern/' + flag] += 1
        language_counts[info['declared_language_code'] + '/' + disposition] += 1
        result_rows.append({'sample_id': sample_id, 'source_group': info['source_group'],
                            'declared_language_code': info['declared_language_code'],
                            'route_cues_not_labels': info['route_cues_not_labels'],
                            'sensitive_pattern_names': flags, 'disposition': disposition})
    STAGE.mkdir(parents=True)
    output = STAGE / 'audited_review_lead_ids.jsonl.gz'
    with output.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding='utf8', newline='\n') as f:
                for item in result_rows:
                    f.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
    summary = {
        'status': 'heuristic_review_index_audit_not_a_training_or_privacy_approval',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha(Path(__file__)),
        'source_index_sha256': sha(index_path),
        'protected_input_sha256': hashes,
        'counts': dict(sorted(counts.items())),
        'disposition_by_declared_language': dict(sorted(language_counts.items())),
        'audited_index_sha256': sha(output),
        'limitations': [
            'Only normalized exact project-input matches of 40 or more characters are checked; short, translated, paraphrased and wrapped content can remain.',
            'Only the explicitly listed protected files were checked; source official test had been excluded by the parent source pool on exact input.',
            'Detection flags patterns, not validated real identities or credentials; absence of a flag is not privacy clearance.',
            'Exact group matches and sensitive matches overlap; disposition assigns protected first.',
            'All leads remain semantically unreviewed and unsuitable for training.',
            'No matched sensitive strings, prompts, answers or project reference answers are emitted.',
        ],
    }
    (STAGE / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    STAGE.rename(DEST)
    print('AYA_REVIEW_AUDIT_COMPLETE', json.dumps({'counts': summary['counts'], 'language': summary['disposition_by_declared_language']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

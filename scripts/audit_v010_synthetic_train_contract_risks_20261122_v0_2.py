#!/usr/bin/env python3
"""Scan synthetic candidate_train rows for defined mechanical quality risks.

This script never executes source code, changes source files, or reads protected
test data. A missing flag is not a semantic, rights, or training approval.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REL = 'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl'
SOURCE = ROOT / SOURCE_REL
EXPECTED_SOURCE = 'e899e00857468195266046d6bcc433fdd16a1630bf04743b313070b07d4b19e6'
OUT = ROOT / 'outputs/data_audits/v010_synthetic_train_contract_risks_20261122_v0_2'
CLAIM = re.compile(r'Candidate ([A-Za-z0-9]+) has ([A-Za-z0-9_]+) equal to (-?\d+)\.')
MIN_SPEC = re.compile(r'Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.')


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if digest(SOURCE) != EXPECTED_SOURCE:
        raise ValueError('candidate train source hash differs')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    counts, sequences, exceptions = Counter(), Counter(), Counter()
    with tempfile.TemporaryDirectory(prefix='.v010_contract_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        with (stage / 'risk_index.jsonl').open('w', encoding='utf-8', newline='\n') as index:
            with SOURCE.open('r', encoding='utf-8') as src:
                for line_number, line in enumerate(src, 1):
                    z = json.loads(line)
                    fn = z['function_id']
                    flags = []
                    if fn == 'itemized_response_check_synthetic':
                        counts['judge_rows'] += 1
                        ref = z['reference']['items']
                        labels = tuple(x['label'] for x in ref)
                        text_counts = Counter(c['text'] for c in z['input']['candidate_response'])
                        repeated = sum(n - 1 for n in text_counts.values() if n > 1)
                        if repeated:
                            counts['judge_rows_with_duplicate_claims'] += 1
                            counts['judge_duplicate_claim_occurrences'] += repeated
                            flags.append('judge_repeated_identical_claim')
                        sequences[labels] += 1
                        if len(labels) == 4 and set(labels) <= {'supported', 'contradicted'}:
                            other = 'contradicted' if labels[0] == 'supported' else 'supported'
                            if labels == (labels[0], other, labels[0], other):
                                flags.append('judge_strict_binary_alternating_labels')
                                counts['judge_strict_binary_alternating_rows'] += 1
                        candidates = {x['id']: x for x in z['input']['case']['candidates']}
                        claims = {x['item_id']: x['text'] for x in z['input']['candidate_response']}
                        for answer in ref:
                            counts['judge_claims'] += 1
                            m = CLAIM.fullmatch(claims.get(answer['item_id'], ''))
                            if not m:
                                exceptions['unparsed_claims'] += 1
                                flags.append('judge_claim_unparsed')
                                continue
                            cid, field, raw_value = m.groups()
                            if cid not in candidates or field not in candidates[cid]:
                                exceptions['missing_candidate_or_field'] += 1
                                flags.append('judge_candidate_or_field_missing')
                                continue
                            actual, stated = candidates[cid][field], int(raw_value)
                            expected = 'insufficient_information' if actual is None else ('supported' if actual == stated else 'contradicted')
                            evidence = {'candidate_id': cid, 'field': field, 'observed': actual}
                            if answer['label'] != expected or answer['evidence'] != evidence:
                                exceptions['label_or_evidence_mismatches'] += 1
                                flags.append('judge_label_or_evidence_mismatch')
                    elif fn == 'executable_python_repair_synthetic':
                        counts['synthetic_code_rows'] += 1
                        match = MIN_SPEC.fullmatch(z['input']['specification'])
                        if match:
                            counts['minimum_spec_rows'] += 1
                            a, b = map(int, match.groups())
                            cases = z['input']['public_tests'] + z['reference']['hidden_tests']
                            branches = set()
                            for case in cases:
                                x, y = case['args']
                                left, right = x + a, y + b
                                branches.add('x' if left < right else ('y' if left > right else 'tie'))
                            if {'x','y'} <= branches:
                                counts['minimum_rows_cover_both_strict_branches'] += 1
                            else:
                                counts['minimum_rows_missing_a_strict_branch'] += 1
                                flags.append('minimum_test_cases_missing_a_strict_branch')
                    if flags:
                        index.write(json.dumps({'source_path': SOURCE_REL, 'source_sha256': EXPECTED_SOURCE,
                                                'source_line_one_based': line_number, 'sample_id': z['sample_id'],
                                                'function_id': fn, 'risk_flags': sorted(set(flags)),
                                                'status': 'mechanical_quality_risk_not_semantic_verdict'},
                                               ensure_ascii=False) + '\n')
                        counts['risk_index_rows'] += 1
        if digest(SOURCE) != EXPECTED_SOURCE:
            raise ValueError('candidate train source changed during scan')
        findings = {'source_path': SOURCE_REL, 'source_sha256': EXPECTED_SOURCE,
                    'row_counts': dict(counts), 'exception_counts': dict(exceptions),
                    'judge_label_sequences': [{'labels': list(k), 'count': v} for k, v in sequences.most_common()],
                    'limits': ['Counts refer to rows in one candidate_train file, not independent original materials.',
                               'Mechanical label checks do not establish real-world semantic quality or remove source bias.',
                               'No source code is executed; branch coverage only describes supplied cases.',
                               'Risk flags do not amend, quarantine, or approve a record; training scripts do not automatically consume this index.',
                               'Rights, privacy, near-duplicates, and train/test isolation remain separate.']}
        (stage / 'findings.json').write_text(json.dumps(findings, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': digest(Path(__file__)),
                    'source_sha256': EXPECTED_SOURCE, 'status': 'mechanical_risk_screen_no_training_approval',
                    'outputs': {name: {'sha256': digest(stage / name), 'bytes': (stage / name).stat().st_size}
                                for name in ('findings.json', 'risk_index.jsonl')}}
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'row_counts': dict(counts), 'exception_counts': dict(exceptions)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

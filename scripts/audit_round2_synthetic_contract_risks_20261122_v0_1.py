#!/usr/bin/env python3
"""Measure narrow, mechanically checkable risks in the frozen training sample."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT = ROOT / 'outputs/data_audits/round2_synthetic_contract_risks_20261122_v0_1'


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if BASE['digest'](BASE['SAMPLE']) != BASE['SAMPLE_SHA']:
        raise ValueError('frozen sample hash mismatch')
    rows = [json.loads(line) for line in BASE['SAMPLE'].read_text(encoding='utf-8').splitlines()]
    judge = [r for r in rows if r['record']['function_id'] == 'itemized_response_check_synthetic']
    choose = [r for r in rows if r['record']['function_id'] == 'multi_constraint_choice_or_abstain']
    code = [r for r in rows if r['record']['function_id'] == 'executable_python_repair_synthetic']
    redact = [r for r in rows if r['record']['function_id'] == 'multilingual_exact_span_redaction']

    sequences = Counter(tuple(x['label'] for x in r['record']['reference']['items']) for r in judge)
    alternating = []
    for r in judge:
        labels = [x['label'] for x in r['record']['reference']['items']]
        if len(labels) == 4 and set(labels) <= {'supported', 'contradicted'}:
            other = 'contradicted' if labels[0] == 'supported' else 'supported'
            if labels == [labels[0], other, labels[0], other]:
                alternating.append(r['review_item'])

    branch_rows = []
    for r in code:
        z = r['record']
        match = re.fullmatch(r'Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.', z['input']['specification'])
        if not match:
            continue
        a, b = map(int, match.groups())
        tests = [('public', t) for t in z['input']['public_tests']] + [('source_hidden', t) for t in z['reference']['hidden_tests']]
        covered = Counter()
        for group, case in tests:
            x, y = case['args']
            left, right = x + a, y + b
            branch = 'x' if left < right else ('y' if left > right else 'tie')
            covered[branch] += 1
        branch_rows.append({'round2_review_item': r['review_item'], 'sample_id': r['sample_id'],
                            'offset_x': a, 'offset_y': b, 'io_cases': len(tests),
                            'strict_branch_counts': dict(covered),
                            'strict_both_branches_covered': bool(covered['x'] and covered['y']),
                            'interpretation': 'coverage of supplied input/output cases only; not correctness or semantic approval'})

    redaction_rows = []
    for r in redact:
        x, ref = r['record']['input'], r['record']['reference']
        original, old = x['original_text'], x['old_text']
        span = ref['original_span']
        redaction_rows.append({'round2_review_item': r['review_item'], 'sample_id': r['sample_id'],
                               'source_occurrences': original.count(old),
                               'exact_output_matches_first_replacement': ref['output_text'] == original.replace(old, x['replacement'], 1),
                               'span_matches': original[span['start_char']:span['end_char']] == old})

    result = {'sample_sha256': BASE['digest'](BASE['SAMPLE']),
              'sample_scope': 'frozen candidate_train sample only; row-level strata are disproportionate',
              'judge': {'rows': len(judge), 'label_sequences': [{'labels': list(k), 'count': v} for k, v in sequences.most_common()],
                        'strict_two_class_alternating_rows': len(alternating), 'item_ids': alternating},
              'choose': {'rows': len(choose), 'reference_reasons': dict(Counter(r['record']['reference']['reason'] for r in choose))},
              'code_minimum': {'all_synthetic_code_rows': len(code), 'matched_minimum_rows': len(branch_rows),
                               'rows_with_both_strict_branches': sum(x['strict_both_branches_covered'] for x in branch_rows)},
              'exact_redaction': {'rows': len(redaction_rows),
                                  'first_replacement_matches': sum(x['exact_output_matches_first_replacement'] for x in redaction_rows),
                                  'source_span_matches': sum(x['span_matches'] for x in redaction_rows),
                                  'one_occurrence': sum(x['source_occurrences'] == 1 for x in redaction_rows)},
              'limits': ['Descriptive checks, not semantic reviews or approvals.',
                         'Pattern counts do not estimate the full corpus.',
                         'A one-branch case set cannot disprove or prove implementation correctness.',
                         'Exact-string replacement does not demonstrate privacy de-identification.',
                         'No source implementation was executed and no protected final test was accessed.']}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.contract_audit_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        (stage / 'findings.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        BASE['write_jsonl'](stage / 'minimum_branch_evidence.jsonl', branch_rows)
        BASE['write_jsonl'](stage / 'exact_redaction_evidence.jsonl', redaction_rows)
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': BASE['digest'](Path(__file__)),
                    'outputs': {name: BASE['digest'](stage / name) for name in ('findings.json', 'minimum_branch_evidence.jsonl', 'exact_redaction_evidence.jsonl')},
                    'status': 'mechanical_audit_not_semantic_approval'}
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'judge_rows': len(judge), 'alternating': len(alternating), 'min_rows': len(branch_rows),
                      'min_both_branches': sum(x['strict_both_branches_covered'] for x in branch_rows),
                      'redaction_rows': len(redaction_rows)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

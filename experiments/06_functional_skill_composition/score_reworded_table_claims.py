#!/usr/bin/env python3
"""Post-hoc item-level diagnostic for syntactically recognizable table claims.

This deliberately leaves ambiguous, duplicate, and free-form claims unscored.
It supplements rather than changes the original strict output-contract metric.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'
ID = re.compile(r'^s\d+$', re.I)
EVIDENCE = re.compile(r'^([A-Za-z])\s*(?:\.|:)\s*([A-Za-z_]+)\s*=\s*(null|[+-]?\d+)$', re.I)
LABELS = {'supported': 'supported', 'true': 'supported', 'yes': 'supported', 'correct': 'supported',
          'contradicted': 'contradicted', 'false': 'contradicted', 'no': 'contradicted',
          'incorrect': 'contradicted', 'insufficient_information': 'insufficient_information',
          'unknown': 'insufficient_information'}
LEADING = re.compile(r'^(yes|no|correct|incorrect|true|false|unknown)\s*[,.:;!]', re.I)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def trim_label(cell, prefix):
    return re.sub('^' + prefix + r'\s*:\s*', '', cell.strip(), flags=re.I).strip()


def parse_rows(text):
    found = defaultdict(list)
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('|') and line.endswith('|'):
            line = line[1:-1].strip()
        pieces = [part.strip() for part in line.split('|')]
        if pieces and ID.fullmatch(pieces[0]):
            found[pieces[0].lower()].append(pieces)
    return found


def parse_item(found, claim):
    matches = found.get(claim['id'].lower(), [])
    result = {'occurrences': len(matches), 'parsed_conclusion': None, 'parsed_evidence': None,
              'conclusion_reference_match': None, 'evidence_reference_match': None,
              'reason_nonempty': None, 'parse_issue': None}
    if len(matches) != 1:
        result['parse_issue'] = 'missing' if not matches else 'duplicate'
        return result
    pieces = matches[0]
    if len(pieces) < 4:
        result['parse_issue'] = 'fewer_than_four_fields'
        return result
    label_cell = trim_label(pieces[1], '(?:conclusion|verdict)').lower()
    label = LABELS.get(label_cell)
    reason = trim_label('|'.join(pieces[3:]), 'reason')
    # Optional check-mark or cross is a second explicit signal; disagreement is unknown.
    symbols = {'✅': 'supported', '❌': 'contradicted'}
    symbol = symbols.get(reason[:1])
    if symbol:
        reason = reason[1:].strip()
    leading = LEADING.match(reason)
    leading_label = LABELS[leading.group(1).lower()] if leading else None
    candidates = {value for value in (label, leading_label, symbol) if value is not None}
    if len(candidates) == 1:
        result['parsed_conclusion'] = next(iter(candidates))
        result['conclusion_reference_match'] = result['parsed_conclusion'] == claim['conclusion']
    elif len(candidates) > 1:
        result['parse_issue'] = 'conflicting_conclusion_signals'
    evidence = trim_label(pieces[2], 'evidence')
    match = EVIDENCE.fullmatch(evidence)
    if match:
        candidate, field, value = match.groups()
        normalized = {'candidate': candidate.upper(), 'field': field.lower(),
                      'observed': None if value.lower() == 'null' else int(value)}
        result['parsed_evidence'] = normalized
        result['evidence_reference_match'] = normalized == {
            'candidate': claim['candidate'].upper(), 'field': claim['field'].lower(), 'observed': claim['observed']}
    result['reason_nonempty'] = bool(reason.strip())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--view', choices=('original', 'reworded'), required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    if args.mode not in cfg['conditions']:
        raise ValueError('unknown mode')
    run = ROOT / cfg['run_directory']
    source = ROOT / cfg['data_directory'] / 'development_both_views.jsonl.gz'
    manifest = json.loads((source.parent / 'manifest.json').read_text(encoding='utf8'))
    if sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('source data changed')
    gen = run / ('generation' if args.view == 'original' else 'generation_reworded_v0_1') / args.mode
    path = gen / 'predictions.jsonl'
    generation = json.loads((gen / 'result.json').read_text(encoding='utf8'))
    if (generation.get('status') != 'complete' or generation.get('mode') != args.mode
            or generation.get('data_sha256') != sha(source) or generation.get('config_sha256') != sha(CONFIG)
            or generation.get('prediction_sha256') != sha(path)):
        raise ValueError('prediction provenance mismatch')
    if args.view == 'reworded' and (generation.get('view') != 'reworded_v0_1' or generation.get('rewording_sha256') != sha(ROOT / 'configs/data/functional_skill_rewording_v0_1.json')):
        raise ValueError('reworded generation provenance mismatch')
    predictions = {}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            item = json.loads(line)
            if item['sample_id'] in predictions:
                raise ValueError('duplicate prediction')
            predictions[item['sample_id']] = item['response']
    if len(predictions) != 2600:
        raise ValueError('unexpected prediction count')
    selected = []
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['operation'] == 'judge' and row['task_family'] == 'synthetic_constraint_table':
                selected.append(row)
    if len(selected) != 100:
        raise ValueError('unexpected table Judge subset')
    dest = run / 'supplemental_reworded_v0_1' / args.view / 'table_claim_relaxed' / args.mode
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    buckets = defaultdict(Counter)
    count = 0
    with (partial / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
        for row in selected:
            found = parse_rows(predictions[row['sample_id']])
            claims = json.loads(row['verifier_json'])['claims']
            if len(claims) != 4 or len({claim['id'].lower() for claim in claims}) != 4:
                raise ValueError('unexpected claim reference')
            for claim in claims:
                parsed = parse_item(found, claim)
                metrics = {key: parsed[key] for key in ('conclusion_reference_match',
                            'evidence_reference_match', 'reason_nonempty')}
                detail = {key: row[key] for key in ('pair_id', 'split', 'task_family', 'operation',
                          'source_dataset', 'language', 'group_keys', 'material_sha256')}
                detail.update({'sample_id': row['sample_id'] + '#' + claim['id'], 'metrics': metrics,
                               'details': {'parse': parsed, 'source_sample_id': row['sample_id'],
                                           'reference_claim': claim, 'reason_semantics': 'not_evaluated'}})
                out.write(json.dumps(detail, ensure_ascii=False, separators=(',', ':')) + '\n')
                count += 1
                for keys in ((row['split'], row['task_family'], row['operation']),
                             (row['split'], row['task_family'], row['operation'], row['source_dataset'], row['language'])):
                    for name, value in metrics.items():
                        bucket = buckets[(*keys, name)]
                        bucket['applicable'] += 1
                        if value is None:
                            bucket['unavailable'] += 1
                        else:
                            bucket['measured'] += 1
                            bucket['matched' if value else 'not_matched'] += 1
    if count != 400:
        raise ValueError('unexpected item count')
    report = {'status': 'candidate_contract_evaluation_not_human_reviewed', 'samples': count,
              'source_questions': len(selected), 'references_sha256': sha(source),
              'predictions_sha256': sha(path), 'evaluator_sha256': sha(Path(__file__)),
              'per_sample_sha256': sha(partial / 'per_sample.jsonl'),
              'summary': [{'keys': list(k), **dict(v)} for k, v in sorted(buckets.items())],
              'limitations': ['Post-hoc rules created after inspecting several Base outputs; all conditions use the same frozen rules.',
                  'Only rows beginning with a unique s-number and at least four pipe-separated fields are recognized.',
                  'An explicit verdict or a leading unambiguous yes/no/true/false reason is required; conflicts remain unavailable.',
                  'Conclusion and evidence agreement are candidate-reference proxies, not independent semantic correctness.',
                  'Reason presence does not evaluate its validity; strict format is scored separately by the original evaluator.',
                  'Claims from a question are correlated and must be clustered with their source material.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('RELAXED_TABLE_CLAIMS_EVALUATED', args.mode, len(selected), count, flush=True)


if __name__ == '__main__':
    main()

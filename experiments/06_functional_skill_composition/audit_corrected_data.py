#!/usr/bin/env python3
"""Audit candidate reference contracts and known source-group separation."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/functional_skill_composition_v0_1.json'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    base = ROOT / cfg['data_directory']
    manifest_path = base / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['status'] != 'complete_candidate_labels_unreviewed':
        raise ValueError('unexpected data status')
    evaluator = load('matched_candidate_evaluator', 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py')
    prep = load('corrected_data_preparation', 'experiments/06_functional_skill_composition/prepare_corrected_data.py')
    dest = ROOT / cfg['run_directory'] / 'data_audit'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    counts = Counter()
    results = defaultdict(Counter)
    examples = defaultdict(list)
    source_keys = {'candidate_train': set(), 'candidate_validation': set()}
    materials = {'candidate_train': set(), 'candidate_validation': set()}
    negative_checked = False
    all_ids = set()
    for name, meta in manifest['files'].items():
        path = base / name
        if sha(path) != meta['sha256']:
            raise ValueError('data digest mismatch: ' + name)
        count = 0
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                count += 1
                sample = row['sample_id']
                if sample in all_ids:
                    raise ValueError('duplicate sample ID: ' + sample)
                all_ids.add(sample)
                split, family, operation = row['split'], row['task_family'], row['operation']
                if split not in source_keys:
                    raise ValueError('unsupported split')
                groups = row['group_keys']
                if not isinstance(groups, list) or not all(isinstance(x, str) and x for x in groups):
                    raise ValueError('invalid source groups')
                source_keys[split].update(groups)
                materials[split].add(row['material_sha256'])
                counts[(split, operation, family)] += 1
                if operation == 'judge' and family == 'chinese_counterfactual_edit':
                    verifier = json.loads(row['verifier_json'])
                    target = json.loads(row['target'])
                    expected = 'match' if verifier['proposed'] == verifier['replacement'] else 'mismatch'
                    if (prep.OLD in row['prompt'] or verifier['expected_verdict'] != expected
                            or target['verdict'] != expected or target['reference'] != verifier['replacement']):
                        raise ValueError('Chinese Judge revision fails comparison: ' + sample)
                    if not negative_checked:
                        invalid = dict(row)
                        altered = dict(verifier)
                        altered['expected_verdict'] = 'mismatch' if expected == 'match' else 'match'
                        invalid['verifier_json'] = json.dumps(altered, ensure_ascii=False)
                        try:
                            prep.correct(invalid, None, None, None)
                        except ValueError:
                            negative_checked = True
                        else:
                            raise ValueError('invalid Chinese Judge label was silently accepted')
                result = evaluator.evaluate(row, row['target'])
                for metric, value in result['metrics'].items():
                    key = (split, operation, family, metric)
                    state = 'unavailable' if value is None else 'true' if value is True else 'false' if value is False else None
                    if state is None:
                        raise ValueError('unexpected metric type')
                    results[key][state] += 1
                    if state == 'false' and len(examples[key]) < 4:
                        examples[key].append(sample)
        if count != meta['rows']:
            raise ValueError('row count mismatch: ' + name)
        print('AUDITED', name, count, flush=True)
    if len(all_ids) != 12600 or not negative_checked:
        raise ValueError('unexpected sample count or missing invalid-label acceptance case')
    overlap_groups = source_keys['candidate_train'] & source_keys['candidate_validation']
    overlap_materials = materials['candidate_train'] & materials['candidate_validation']
    if overlap_groups or overlap_materials:
        raise ValueError('known source group or material overlaps across splits')
    false_total = sum(value['false'] for value in results.values())
    report = {'status': 'candidate_reference_contract_audit_passed' if false_total == 0 else 'candidate_reference_contract_audit_failed',
              'samples': len(all_ids), 'false_metric_occurrences': false_total,
              'known_source_group_overlap': len(overlap_groups), 'known_exact_material_overlap': len(overlap_materials),
              'invalid_label_rejected': negative_checked,
              'data_manifest_sha256': sha(manifest_path), 'evaluator_sha256': sha(Path(evaluator.__file__)),
              'audit_script_sha256': sha(Path(__file__)),
              'counts': [{'keys': list(k), 'n': v} for k, v in sorted(counts.items())],
              'reference_contracts': [{'keys': list(k), **dict(v), 'false_examples': examples[k]}
                                      for k, v in sorted(results.items())],
              'limitations': ['Comparing references to themselves checks parsing, not general factual validity.',
                  'Only supported code tests and explicitly encoded table claims can be checked against their verifiers.',
                  'Unavailable metrics remain unverified, and finite tests do not establish program correctness.',
                  'Known group and exact material separation cannot rule out near duplicates or pretraining exposure.',
                  'Natural-language reasoning and independent human label review remain outstanding.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('DATA_AUDIT', report['status'], 'false_metrics', false_total, flush=True)
    if false_total:
        raise SystemExit(2)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Read-only summary of complete and in-progress SCM factorial conditions.

Run from the server project or pass --root. No result files are written.
Training seeds, evaluation items, and scorer validity have different uncertainty.
"""

import argparse
import collections
import json
import math
import statistics
from pathlib import Path


OPS = ('produce', 'judge', 'choose', 'change')
CONDITIONS = ('token_clip', 'sample_clip', 'token_no_clip', 'sample_no_clip')


def load_json(path):
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else None


def read_live_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding='utf8') as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                # Only an incomplete last line may be skipped while a writer is active.
                if line.endswith('\n'):
                    raise ValueError(f'invalid complete telemetry line in {path}') from exc
                break
    return rows


def training_snapshot(path):
    rows = read_live_jsonl(path)
    if not rows:
        return None
    values = [r['preclip_grad_norm'] for r in rows]
    if not all(math.isfinite(x) for x in values):
        raise ValueError('non-finite recorded gradient norm')
    weights = collections.Counter()
    for row in rows:
        weights.update(row.get('nominal_weights_by_operation', {}))
    return {'steps_recorded': len(rows), 'last_step': rows[-1]['step'],
            'preclip_grad_norm_median': statistics.median(values),
            'preclip_grad_norm_max': max(values),
            'clipped_steps': sum(r['clip_scale'] < 1.0 for r in rows),
            'nominal_loss_weights': dict(sorted(weights.items())),
            'qv_sampled_steps': sum('groups' in r for r in rows)}


def evaluation_snapshot(data):
    if not data or data.get('status') != 'complete':
        return None
    result = {}
    for op in OPS:
        overall = data['groups'][op]['overall']
        result[op] = {key: overall.get(key) for key in (
            'responses', 'old_proxy_success', 'format/valid', 'format/invalid', 'format/unassessed',
            'conclusion/match_reference', 'conclusion/match_recorded_tests', 'items',
            'item_conclusion/match_reference', 'item_evidence/match_reference',
            'item_reason_text/provided_unreviewed')}
    return result


def ppl_snapshot(data):
    if not data or data.get('status') != 'complete':
        return None
    return {row['group_value']: {'corpus_ppl': row['corpus_ppl'],
                                 'scored': row['scored'], 'missing': row['missing']}
            for row in data['groups'] if row['group_type'] == 'operation'}


def factorial(seed, runs):
    if not all((runs.get(c, {}).get('train_result') or {}).get('status') == 'complete'
               and runs[c].get('evaluation') for c in CONDITIONS):
        return {'seed': seed, 'status': 'awaiting_all_four_evaluations'}
    checks = {}
    for key in ('data_sha256', 'training_order_sha256', 'intervention_config_sha256',
                'training_script_sha256', 'optimizer_steps'):
        values = [runs[c]['train_result'].get(key) for c in CONDITIONS]
        checks[key] = all(v is not None for v in values) and len(set(values)) == 1
    scorers = [runs[c]['evaluation_raw'].get('reassessment_scorer_sha256') for c in CONDITIONS]
    checks['evaluation_scorer_sha256'] = all(v is not None for v in scorers) and len(set(scorers)) == 1
    checks['seed_and_condition'] = all(runs[c]['train_result'].get('seed') == seed
                                       and runs[c]['train_result'].get('intervention') == c
                                       for c in CONDITIONS)
    if not all(checks.values()):
        return {'seed': seed, 'status': 'incompatible_provenance', 'checks': checks}
    effects = {}
    for op in OPS:
        groups = {c: runs[c]['evaluation'][op] for c in CONDITIONS}
        n = {groups[c]['responses'] for c in CONDITIONS}
        if len(n) != 1 or next(iter(n)) == 0:
            return {'seed': seed, 'status': 'incompatible_evaluation_denominator', 'operation': op}
        total = next(iter(n))
        rate = {c: 100.0 * groups[c]['old_proxy_success'] / total for c in CONDITIONS}
        reduction_clip = rate['sample_clip'] - rate['token_clip']
        reduction_no_clip = rate['sample_no_clip'] - rate['token_no_clip']
        clip_token = rate['token_clip'] - rate['token_no_clip']
        clip_sample = rate['sample_clip'] - rate['sample_no_clip']
        effects[op] = {'responses': total, 'strict_proxy_rate_percent_by_condition': rate,
                       'sample_minus_token_with_clip_pp': reduction_clip,
                       'sample_minus_token_without_clip_pp': reduction_no_clip,
                       'average_sample_minus_token_pp': (reduction_clip + reduction_no_clip) / 2,
                       'average_clip_minus_no_clip_pp': (clip_token + clip_sample) / 2,
                       'interaction_difference_in_differences_pp': reduction_clip - reduction_no_clip}
    return {'seed': seed, 'status': 'paired_exploratory', 'checks': checks, 'effects': effects}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root
    cfg = load_json(root / 'configs/training/scm_method_factorial_v0_1.json')
    if not cfg:
        raise FileNotFoundError('SCM experiment config missing')
    base = root / 'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'
    state = load_json(base / 'run_control/state.json')
    report = {'queue_status': state['status'] if state else 'not_available',
              'current': state.get('current') if state else None,
              'conditions': [], 'factorial_by_seed': [],
              'limitations': [
                  'Strict proxy success has different task-specific criteria and is not a human quality score.',
                  'Natural-language reason correctness and source references are not fully independently reviewed.',
                  'Each training seed is a unit of replication; evaluation questions are not independent training runs.',
                  'These are total configuration effects, not identified gradient-mediated effects.',
                  'Q/V detailed telemetry every 32 steps systematically samples a window-end batch.',
                  'PPL describes predictability of the fixed reference, not correctness or human likeness.'
              ]}
    for seed in cfg['seeds']:
        runs = {}
        for condition in CONDITIONS:
            name = f'{condition}_seed{seed}'
            folder = base / 'adapters' / name
            train = load_json(folder / 'result.json')
            evaluation_raw = load_json(base / 'summaries' / f'{name}.json')
            evaluation = evaluation_snapshot(evaluation_raw)
            ppl = ppl_snapshot(load_json(base / 'ppl' / name / 'summary.json'))
            snapshot = training_snapshot(folder / 'train_log.jsonl')
            runs[condition] = {'train_result': train, 'evaluation_raw': evaluation_raw,
                               'evaluation': evaluation, 'ppl': ppl}
            if snapshot or train or evaluation or ppl:
                report['conditions'].append({'name': name, 'training_complete': bool(train and train.get('status') == 'complete'),
                                             'training_snapshot': snapshot,
                                             'evaluation': evaluation, 'reference_ppl': ppl})
        report['factorial_by_seed'].append(factorial(seed, runs))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

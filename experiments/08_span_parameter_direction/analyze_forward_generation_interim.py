#!/usr/bin/env python3
"""Pair the first 125 self-tuned pure-forward answers with cached base answers."""
from collections import Counter, defaultdict
from pathlib import Path
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


discover = module('span_forward_discover_analysis', Path(__file__).with_name('discover.py'))
evaluator = module('span_forward_score_analysis', ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py')


def primary_metric(op, family):
    if op == 'judge':
        return 'all_conclusions_reference_match' if family == 'synthetic_constraint_table' else 'conclusion_reference_match'
    if op == 'choose':
        return 'decision_reference_match'
    if family == 'synthetic_python_repair':
        return 'heldout_test_all_passed'
    if op == 'change' and family == 'source_multiple_choice':
        return 'decision_reference_match'
    return 'exact_candidate_target_match'


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan.json').read_text(encoding='utf8'))
    old = ROOT / 'outputs/experiments/research_reset_v0_1/functional_skill_composition_v0_1/generation/base'
    old_summary = json.loads((old / 'result.json').read_text(encoding='utf8'))
    if (old_summary.get('status') != 'complete' or old_summary['data_sha256'] != plan['source_sha256']['development_both_views.jsonl.gz']
            or old_summary['prediction_sha256'] != discover.sha(old / 'predictions.jsonl')
            or old_summary['generation_max_new_tokens'] != cfg['generation_max_new_tokens']
            or old_summary['batch_size'] != cfg['generation_batch_size'] or old_summary['decoding'] != 'greedy'):
        raise ValueError('cached baseline provenance mismatch')
    base = {}
    with (old / 'predictions.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            pred = json.loads(line)
            if pred['sample_id'] in base:
                raise ValueError('duplicate base sample')
            base[pred['sample_id']] = pred['response']
    dest = run / 'forward_generation_interim_125_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    all_results = {}
    with (dest / 'paired_scores.jsonl').open('x', encoding='utf8', newline='\n') as output:
        for op in cfg['operations']:
            rows = discover.load_rows(cfg, plan, op, 'evaluation')
            allowed = {p for family in cfg['families'] for p in plan['pairs']['evaluation'][family][:25]}
            reference = {row['sample_id']:row for row in rows if row['pair_id'] in allowed}
            predicted = {}
            for phase in ('offset_000_count_005', 'offset_005_count_020'):
                folder = run / 'forward_only_self_tuned' / op / 'generation' / phase
                meta = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
                if (meta.get('status') != 'complete_exploratory_slice' or meta['plan_sha256'] != discover.sha(run/'plan.json')
                        or meta['predictions_sha256'] != discover.sha(folder/'predictions.jsonl')
                        or meta['scores_sha256'] != discover.sha(folder/'scores.jsonl')):
                    raise ValueError('forward generation provenance mismatch')
                with (folder/'predictions.jsonl').open(encoding='utf8') as stream:
                    for line in stream:
                        pred = json.loads(line)
                        if pred['sample_id'] in predicted:
                            raise ValueError('duplicate self-forward sample')
                        predicted[pred['sample_id']] = pred['response']
            if len(reference) != 125 or set(predicted) != set(reference) or not set(reference) <= set(base):
                raise ValueError('unmatched 125 evaluation rows')
            buckets = defaultdict(lambda: {'base':Counter(), 'forward':Counter(), 'paired':Counter()})
            for ident, row in reference.items():
                results = {condition:evaluator.evaluate(row, response) for condition,response in
                           (('base',base[ident]), ('forward',predicted[ident]))}
                metric = primary_metric(op, row['task_family'])
                a, b = results['base']['metrics'][metric], results['forward']['metrics'][metric]
                bucket = buckets[row['task_family']]
                for condition, value in (('base',a),('forward',b)):
                    bucket[condition]['match' if value is True else 'not_match' if value is False else 'unavailable'] += 1
                if a is None or b is None:
                    bucket['paired']['unavailable_in_at_least_one'] += 1
                elif a and b:
                    bucket['paired']['both_match'] += 1
                elif a:
                    bucket['paired']['only_base_matches'] += 1
                elif b:
                    bucket['paired']['only_forward_matches'] += 1
                else:
                    bucket['paired']['both_not_match'] += 1
                output.write(json.dumps({'sample_id':ident,'operation':op,'family':row['task_family'],'metric':metric,
                                         'base_metrics':results['base']['metrics'],'forward_metrics':results['forward']['metrics']},
                                        ensure_ascii=False,separators=(',',':'))+'\n')
            all_results[op] = {family:{'metric':primary_metric(op,family),
                                         **{key:dict(val) for key,val in values.items()}}
                               for family,values in buckets.items()}
    summary = {'status':'complete_exploratory_snapshot', 'samples_per_operation':125, 'samples_per_family':25,
               'baseline':'historical base on same tasks', 'condition':'self-tuned pure-forward direction',
               'results':all_results, 'paired_scores_sha256':discover.sha(dest/'paired_scores.jsonl'),
               'plan_sha256':discover.sha(run/'plan.json'),
               'limitations':['This is the first 125/450 development samples per operation; the remaining samples continue running.',
                              'Metrics are family-specific exact reference or restricted-test proxies and should not be averaged across families.',
                              'References and explanations have not all been independently reviewed.',
                              'Unavailable is reported separately from false.']}
    discover.write_json(dest/'summary.json',summary)
    print('FORWARD_GENERATION_INTERIM_COMPLETE',json.dumps(all_results,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()

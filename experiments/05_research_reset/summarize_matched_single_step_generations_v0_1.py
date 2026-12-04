#!/usr/bin/env python3
"""Summarize paired proxy results from exploratory one-step generations."""
from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'outputs/experiments/research_reset_v0_1/gradient_matched_generation_v0_1'
SOURCE, DEST = BASE/'summary.json', BASE/'paired_summary_v0_1.json'
OPS = ('produce','judge','choose','change')
CONTROLS = ('ordinary_sft','wrong_reference','random_tensorwise')


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    source = json.loads(SOURCE.read_text(encoding='utf8'))
    if source['status'] != 'complete' or len(source['probes']) != 64:
        raise ValueError('invalid source')
    comparisons = {name: {op: collections.Counter() for op in OPS} for name in CONTROLS}
    by_batch, examples = [], []
    matching = collections.Counter()
    for state_name, state in source['states'].items():
        for batch_name, batch in state['batches'].items():
            match_pred = {r['sample_id']: r for r in batch['matched_projection']['predictions']}
            if len(match_pred) != 64:
                raise ValueError('duplicate projection sample id')
            summary = {'checkpoint': state_name, 'batch': batch_name, 'operations': {}}
            for ctrl in CONTROLS:
                if ctrl != 'ordinary_sft':
                    matching[ctrl+'/pass'] += int(batch[ctrl]['match_pass'])
                    matching[ctrl+'/total'] += 1
                comp = {r['sample_id']: r for r in batch[ctrl]['predictions']}
                if set(comp) != set(match_pred):
                    raise ValueError('unmatched sample ids')
                for op in OPS:
                    c = collections.Counter()
                    for sample_id, result in match_pred.items():
                        if result['operation'] != op:
                            continue
                        other = comp[sample_id]
                        a, b = result['score']['proxy_success'], other['score']['proxy_success']
                        if not isinstance(a,bool) or not isinstance(b,bool):
                            raise ValueError('proxy_success must be boolean')
                        c['both_pass' if a and b else 'projection_only' if a else 'control_only' if b else 'both_fail'] += 1
                        c['identical_output'] += int(result['output'] == other['output'])
                        c['projection_format_valid'] += int(bool(result['score']['format_valid']))
                        c['control_format_valid'] += int(bool(other['score']['format_valid']))
                        c['projection_generation_limit'] += int(result['hit_generation_limit'])
                        c['control_generation_limit'] += int(other['hit_generation_limit'])
                        if ctrl == 'ordinary_sft' and a != b and len(examples) < 24:
                            examples.append({'checkpoint': state_name, 'batch': batch_name, 'sample_id': sample_id,
                                'operation': op, 'task_kind': result['task_kind'], 'projection_output': result['output'],
                                'ordinary_output': other['output'], 'projection_score': result['score'],
                                'ordinary_score': other['score'], 'note': 'post-hoc example, automated proxy only'})
                    if sum(c[k] for k in ('both_pass','projection_only','control_only','both_fail')) != 16:
                        raise ValueError('unexpected operation count')
                    c['cases'] = 16
                    c['projection_pass'] = c['both_pass'] + c['projection_only']
                    c['control_pass'] = c['both_pass'] + c['control_only']
                    c['net_projection_minus_control'] = c['projection_only'] - c['control_only']
                    comparisons[ctrl][op].update(c)
                    summary['operations'][ctrl+'/'+op] = dict(c)
            by_batch.append(summary)
    if len(by_batch) != 8:
        raise ValueError('unexpected number of local batches')
    totals = {name: {op: dict(values) for op, values in ops.items()} for name, ops in comparisons.items()}
    report = {'status':'complete','batch_count':len(by_batch),'probe_count':len(source['probes']),
        'matching':dict(matching),'paired_repeated_observations':totals,'batch_matrix':by_batch,'examples':examples,
        'limitations':['Each operation has 16 unique probes reused across 8 local batches; 128 observations are dependent.',
            'Automated proxy pass is narrower than answer quality and natural language rationale is not semantically reviewed.',
            'One seed, two checkpoints and local updates do not estimate completed-training effects.',
            'These generation checks are post hoc after earlier local development NLL results.',
            'Examples are selected after seeing results and not representative.']}
    with DEST.open('x',encoding='utf8',newline='\n') as h:
        json.dump(report,h,ensure_ascii=False,indent=2)
        h.write('\n')
    print('MATCHED_GENERATION_SUMMARY_COMPLETE',DEST,flush=True)
    print(json.dumps({'matching':dict(matching),'paired_repeated_observations':totals},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()

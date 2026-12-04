#!/usr/bin/env python3
"""Pair completed generation slices with the same original-model dev outputs."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import importlib.util
import json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/span_parameter_direction_v0_1.json'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


discover=module('span_pair_discover',Path(__file__).with_name('discover.py'))
evaluator=module('span_pair_evaluator',ROOT/'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--operation',required=True)
    parser.add_argument('--phases',required=True,help='comma separated phases such as 000:005,005:020,025:065')
    parser.add_argument('--conditions',required=True,help='comma separated completed condition names')
    parser.add_argument('--tag',required=True)
    args=parser.parse_args()
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    op=args.operation
    if op not in cfg['operations'] or not args.tag.replace('_','').isalnum():
        raise ValueError('invalid operation or tag')
    phases=[]
    for item in args.phases.split(','):
        off,n=map(int,item.split(':'))
        if off<0 or n<1 or off+n>cfg['evaluation_pairs_per_family']:
            raise ValueError('invalid phase')
        phases.append((off,n))
    indices=[index for off,n in phases for index in range(off,off+n)]
    if len(indices)!=len(set(indices)):
        raise ValueError('overlapping phases')
    conditions=list(dict.fromkeys(args.conditions.split(',')))
    if not conditions or 'base' in conditions:
        raise ValueError('include only non-base conditions')
    run=ROOT/cfg['run_directory']
    plan=json.loads((run/'plan.json').read_text(encoding='utf8'))
    if plan['config_sha256']!=discover.sha(CONFIG):
        raise ValueError('plan config mismatch')
    rows=discover.load_rows(cfg,plan,op,'evaluation')
    allowed={plan['pairs']['evaluation'][family][i] for family in cfg['families'] for i in indices}
    refs={row['sample_id']:row for row in rows if row['pair_id'] in allowed}
    if len(refs)!=5*len(indices):
        raise ValueError('reference selection mismatch')
    baseline_dir=ROOT/'outputs/experiments/research_reset_v0_1/functional_skill_composition_v0_1/generation/base'
    meta=json.loads((baseline_dir/'result.json').read_text(encoding='utf8'))
    if (meta.get('status')!='complete' or meta['data_sha256']!=plan['source_sha256']['development_both_views.jsonl.gz']
            or meta['prediction_sha256']!=discover.sha(baseline_dir/'predictions.jsonl')
            or meta['generation_max_new_tokens']!=cfg['generation_max_new_tokens']
            or meta['batch_size']!=cfg['generation_batch_size'] or meta['decoding']!='greedy'):
        raise ValueError('historical base provenance mismatch')
    baseline={}
    with (baseline_dir/'predictions.jsonl').open(encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['sample_id'] in refs:
                if row['sample_id'] in baseline:
                    raise ValueError('duplicate base sample')
                baseline[row['sample_id']]=evaluator.evaluate(refs[row['sample_id']],row['response'])
    if set(baseline)!=set(refs):
        raise ValueError('baseline sample mismatch')
    dest=run/'paired_generation_analysis_v0_1'/op/args.tag
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    results={}
    with (dest/'paired_scores.jsonl').open('x',encoding='utf8',newline='\n') as output:
        for condition in conditions:
            scores={}
            for offset,count in phases:
                phase=f'offset_{offset:03d}_count_{count:03d}'
                folder=(run/'forward_only_self_tuned'/op/'generation'/phase if condition=='forward_self_tuned'
                        else run/'evaluation'/op/phase/condition)
                summary=json.loads((folder/'summary.json').read_text(encoding='utf8'))
                if (summary.get('status')!='complete_exploratory_slice' or summary['plan_sha256']!=discover.sha(run/'plan.json')
                        or summary['scores_sha256']!=discover.sha(folder/'scores.jsonl')
                        or summary['predictions_sha256']!=discover.sha(folder/'predictions.jsonl')):
                    raise ValueError('generation slice provenance mismatch: '+str(folder))
                with (folder/'scores.jsonl').open(encoding='utf8') as stream:
                    for line in stream:
                        score=json.loads(line)
                        if score['sample_id'] in scores:
                            raise ValueError('duplicate condition sample')
                        scores[score['sample_id']]=score
            if set(scores)!=set(refs):
                raise ValueError('paired score samples differ')
            buckets=defaultdict(lambda:{'base':Counter(),'condition':Counter(),'paired':Counter()})
            for ident,score in scores.items():
                family=refs[ident]['task_family']
                base=baseline[ident]
                if score['task_family']!=family or score['operation']!=op:
                    raise ValueError('score metadata mismatch')
                keys=set(base['metrics'])|set(score['metrics'])
                for metric in keys:
                    a,b=base['metrics'].get(metric),score['metrics'].get(metric)
                    bucket=buckets[(family,metric)]
                    for key,value in (('base',a),('condition',b)):
                        bucket[key]['match' if value is True else 'not_match' if value is False else 'unavailable']+=1
                    label=('unavailable_in_at_least_one' if a is None or b is None else
                           'both_match' if a and b else 'only_base_matches' if a else
                           'only_condition_matches' if b else 'both_not_match')
                    bucket['paired'][label]+=1
                output.write(json.dumps({'sample_id':ident,'operation':op,'condition':condition,'family':family,
                                         'base_metrics':base['metrics'],'condition_metrics':score['metrics']},
                                        ensure_ascii=False,separators=(',',':'))+'\n')
            results[condition]={family:{metric:{key:dict(value) for key,value in data.items()}
                                         for (fam,metric),data in buckets.items() if fam==family}
                                for family in cfg['families']}
    summary={'status':'complete_exploratory_snapshot','operation':op,'sample_count':len(refs),
             'samples_per_family':len(indices),'phases':phases,'conditions':conditions,'results':results,
             'paired_scores_sha256':discover.sha(dest/'paired_scores.jsonl'),'plan_sha256':discover.sha(run/'plan.json'),
             'limitations':['Strict contract metrics and restricted code tests are proxies, not broad task correctness.',
                            'Candidate references and natural-language reasons are not all independently reviewed.',
                            'Evaluation uses familiar families and templates, not the final independent test.',
                            'Unavailable is distinct from not matching.']}
    discover.write_json(dest/'summary.json',summary)
    print('PAIRED_GENERATION_COMPLETE',op,args.tag,len(refs),','.join(conditions),flush=True)


if __name__=='__main__':
    main()

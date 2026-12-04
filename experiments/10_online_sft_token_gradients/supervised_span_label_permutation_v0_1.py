#!/usr/bin/env python3
"""Answer-level label permutation on fixed held-out classifier predictions."""
from datetime import datetime,timezone
import json,os
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/experiments/research_reset_v0_1/supervised_span_gradient_classifier_v0_1'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/supervised_span_holdout_permutation_v0_1'


def write(path,obj):
    tmp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    with tmp.open('x',encoding='utf8') as out:
        json.dump(obj,out,ensure_ascii=False,indent=2,allow_nan=False); out.write('\n')
    os.replace(tmp,path)


def main():
    if DEST.exists(): raise FileExistsError('refusing to overwrite')
    summary=json.loads((BASE/'summary.json').read_text(encoding='utf8'))
    if summary['status']!='complete': raise ValueError('classifier incomplete')
    by_step=[]; seen=set()
    for step in range(1,9):
        path=BASE/f'step_{step:04d}'/'predictions.jsonl'
        rows=[json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
        rows=[r for r in rows if r['partition']=='holdout']
        if len(rows)!=8: raise ValueError('unexpected holdout size')
        if any(r['sample_id'] in seen for r in rows): raise ValueError('duplicate sample')
        seen.update(r['sample_id'] for r in rows)
        truth=np.array([r['truth'] for r in rows],dtype=np.int8)
        predicted=np.array([r['predicted'] for r in rows],dtype=np.int8)
        if sorted(truth.tolist())!=[0,0,1,1,2,2,3,3]: raise ValueError('unexpected label counts')
        by_step.append((truth,predicted))
    observed=sum(int(np.sum(t==p)) for t,p in by_step)
    total=len(seen)
    if observed!=summary['all_spans_holdout']['correct'] or total!=summary['all_spans_holdout']['answers']:
        raise ValueError('classifier summary and predictions disagree')
    rng=np.random.default_rng(20261120)
    draws=np.zeros(20000,dtype=np.int16)
    for truth,predicted in by_step:
        for i in range(len(draws)):
            draws[i]+=int(np.sum(rng.permutation(truth)==predicted))
    report={'status':'complete','observed_correct':observed,'answers':total,'observed_accuracy':observed/total,
            'permutations':len(draws),'random_seed':20261120,
            'permuted_correct_mean':float(np.mean(draws)),
            'permuted_correct_2_5_percentile':float(np.percentile(draws,2.5)),
            'permuted_correct_97_5_percentile':float(np.percentile(draws,97.5)),
            'monte_carlo_one_sided_p':float((np.sum(draws>=observed)+1)/(len(draws)+1)),
            'definition':'hold fixed each trained model and each held-out answer prediction; permute whole-answer labels within each step, preserving per-step class counts',
            'limitations':['This evaluates association with labels in the existing development holdout, which has been examined in previous exploratory work.',
                'Functions are confounded with task, source, content, and format; label association is not proof of a functional mechanism.',
                'Steps follow one SFT trajectory and share experimental conditions; this is not an independent final benchmark.',
                'This test permutes held-out labels and does not retrain models on randomly shuffled training labels.'],
            'finished_utc':datetime.now(timezone.utc).isoformat()}
    DEST.mkdir(parents=True)
    write(DEST/'summary.json',report)
    print('HOLDOUT_LABEL_PERMUTATION_COMPLETE',json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__': main()

#!/usr/bin/env python3
"""Run SFT for independently selected MIL, unsupervised and random spans."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/experiments/research_reset_v0_1/unlabeled_span_mil_v0_1'
CONTROL=BASE.parent/'unlabeled_span_mil_v0_1_direction_control'
OPS=('produce','judge','choose','change')
METHODS=('supervised','unsupervised','random')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic(p,obj):
    tmp=p.with_name(p.name+'.partial.'+str(os.getpid()))
    with tmp.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')
    os.replace(tmp,p)


def main():
    if CONTROL.exists(): raise FileExistsError('direction control exists')
    selection=json.loads((BASE/'span_selection_v0_1/summary.json').read_text(encoding='utf8'))
    if selection['status']!='complete' or selection['fit_partition']!='discovery_only':
        raise ValueError('span selection not complete')
    core=ROOT/'experiments/10_online_sft_token_gradients/supervised_guided_sft_v0_1.py'
    selector=ROOT/'experiments/10_online_sft_token_gradients/select_blind_mil_directions_v0_1.py'
    for method in METHODS:
        dest=BASE/'direction_sft'/(method+'_selected')
        plan=json.loads((dest/'plan.json').read_text(encoding='utf8'))
        cfg=ROOT/f'configs/training/unlabeled_mil_sft_{method}_v0_1.json'
        if (plan['config_sha256']!=sha(cfg) or plan['script_sha256']!=sha(core) or
            plan['selection_script_sha256']!=sha(selector) or
            plan['selection_sha256']!=sha(BASE/'span_selection_v0_1/selected_windows.jsonl') or
            plan['directions_sha256']!=sha(dest/'directions.npz')):
            raise ValueError('direction training provenance mismatch: '+method)
    CONTROL.mkdir(); status=CONTROL/'queue_status.json'; done=[]; start=time.monotonic()
    environment={**os.environ,'PYTHONUNBUFFERED':'1','OPENBLAS_NUM_THREADS':'2',
                 'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false'}
    boot="""import importlib.util,sys\nfrom pathlib import Path\nroot=Path(sys.argv[1]); cfg=Path(sys.argv[2]); op=sys.argv[3]\nspec=importlib.util.spec_from_file_location('guided_core',root/'experiments/10_online_sft_token_gradients/supervised_guided_sft_v0_1.py')\ncore=importlib.util.module_from_spec(spec); spec.loader.exec_module(core)\ncore.CONFIG=cfg\ncore.run_arm(core.load_cfg(),op,'selected_direction')\n"""
    try:
        for op in OPS:
            for method in METHODS:
                name=op+'__'+method
                config=ROOT/f'configs/training/unlabeled_mil_sft_{method}_v0_1.json'
                with (CONTROL/(name+'.log')).open('xb',buffering=0) as f:
                    child=subprocess.Popen([sys.executable,'-u','-c',boot,str(ROOT),str(config),op],cwd=ROOT,env=environment,
                                           stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                    atomic(status,{'status':'running','current':name,'child_pid':child.pid,'completed':done,
                                   'total_jobs':len(OPS)*len(METHODS),'elapsed_seconds':round(time.monotonic()-start,1),
                                   'updated_utc':datetime.now(timezone.utc).isoformat()})
                    print('MIL_SFT_START',name,child.pid,flush=True)
                    code=child.wait()
                if code: raise RuntimeError('failed job '+name+' exit='+str(code))
                done.append(name); print('MIL_SFT_DONE',name,flush=True)
        comparison={}
        original=ROOT/'outputs/experiments/research_reset_v0_1/supervised_guided_sft_v0_1'
        for op in OPS:
            baseline=json.loads((original/'arms'/op/'ordinary_sft/result.json').read_text(encoding='utf8'))
            base_rows={r['sample_id']:r['nll'] for r in baseline['evaluation'][op]['per_answer']}
            comparison[op]={'ordinary_sft':{'n':len(base_rows),'mean_reference_nll':sum(base_rows.values())/len(base_rows)}}
            for method in METHODS:
                p=BASE/'direction_sft'/(method+'_selected')/'arms'/op/'selected_direction/result.json'
                result=json.loads(p.read_text(encoding='utf8'))
                current={r['sample_id']:r['nll'] for r in result['evaluation'][op]['per_answer']}
                if result['status']!='complete' or set(current)!=set(base_rows): raise ValueError('unpaired/incomplete SFT evaluation')
                differences=[current[i]-base_rows[i] for i in base_rows]
                comparison[op][method]={'n':len(current),'mean_reference_nll':sum(current.values())/len(current),
                    'difference_from_ordinary':sum(differences)/len(differences),
                    'lower_nll_count':sum(x< -1e-8 for x in differences),'higher_nll_count':sum(x>1e-8 for x in differences)}
        atomic(BASE/'direction_sft/comparison_summary.json',{'status':'complete_exploratory','results':comparison,
          'interpretation':'lower reference NLL is not verified task correctness',
          'limitations':['single selected span budget, rotation angle, training seed and random control',
                         'same-source development references are not independently verified',
                         'cross-source generation evaluation is separate',
                         'existing SFT capture confounds functionality with task'],
          'completed_utc':datetime.now(timezone.utc).isoformat()})
        atomic(status,{'status':'complete','completed':done,'total_jobs':len(OPS)*len(METHODS),
                       'elapsed_seconds':round(time.monotonic()-start,1)})
        print('MIL_SFT_COMPLETE',flush=True)
    except BaseException as exc:
        atomic(status,{'status':'failed_or_interrupted','completed':done,'error':str(exc),
                       'traceback':traceback.format_exc(),'elapsed_seconds':round(time.monotonic()-start,1)})
        raise


if __name__=='__main__': main()

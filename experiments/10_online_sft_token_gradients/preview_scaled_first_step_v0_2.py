#!/usr/bin/env python3
"""Inspect actual step-1 data with one exploratory exact-space core per function."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
CAPTURE=ROOT/'outputs/experiments/research_reset_v0_1/overlapping_span_sft_scaled_v0_2'
DEST=ROOT/'outputs/experiments/research_reset_v0_1/overlapping_span_scaled_v0_2_control/step1_preview_precision_v0_2'
MODULE=ROOT/'experiments/10_online_sft_token_gradients/analyze_scaled_exact_by_step_v0_2.py'
OPS=['produce','judge','choose','change']


def write(path,value):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(tmp,path)


def main():
    if DEST.exists(): raise FileExistsError('refusing to overwrite preview')
    state=json.loads((CAPTURE/'status.json').read_text(encoding='utf8'))
    if state['completed_steps']<1: raise RuntimeError('first training step has not completed')
    coords=json.loads((CAPTURE/'parameter_coordinates.json').read_text(encoding='utf8'))
    size=coords['selected_count']
    spec=importlib.util.spec_from_file_location('step_analysis',MODULE)
    core=importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    torch.cuda.set_per_process_memory_fraction(0.18)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(2)
    DEST.mkdir(parents=True)
    status=DEST/'status.json'
    write(status,{'status':'running'})
    try:
        entries=[]
        for path in sorted((CAPTURE/'sequences').glob('step_0001_seq_*/metadata.json')):
            meta=json.loads(path.read_text(encoding='utf8'))
            if meta.get('status')!='complete_sequence': raise ValueError('incomplete step-1 sample')
            n=meta['target_tokens']-1
            starts=[]; ends=[]
            for width in range(5,16):
                for start in range(max(0,n-width+1)):
                    starts.append(start); ends.append(start+width)
            if len(starts)!=sum(max(0,n-width+1) for width in range(5,16)):
                raise ValueError('window enumeration mismatch')
            entries.append({'sample_id':meta['sample_id'],'meta':meta,
                'gradient_file':str((path.parent/'token_gradients.npy').relative_to(ROOT)),
                'starts':np.array(starts,dtype=np.int32),'ends':np.array(ends,dtype=np.int32)})
        counts=Counter((e['meta']['operation'],e['meta']['analysis_partition']) for e in entries)
        if len(entries)!=32 or any(counts[(op,part)]!=v for op in OPS for part,v in [('discovery',6),('holdout',2)]):
            raise ValueError('incorrect first-step sample balance')
        sums={op:torch.zeros(size,dtype=torch.float32,device='cuda') for op in OPS}
        errors=[]
        for i,e in enumerate(entries):
            g=core.load_gradient(e,size)
            e['norms'],err=core.window_norms(g,e['starts'],e['ends'],1e-20)
            errors.extend(err); e['valid']=e['norms']>1e-20
            if e['meta']['analysis_partition']=='discovery':
                sums[e['meta']['operation']].add_(core.contribution(g,e['starts'],e['ends'],e['norms'],e['valid']))
            del g
            print('PREVIEW_NORMS',i+1,'/',len(entries),flush=True)
        centers=torch.stack([core.normalized(sums[op],1e-20) for op in OPS])
        means=[]
        for i,e in enumerate(entries):
            g=core.load_gradient(e,size)
            scores=core.score(g,e['starts'],e['ends'],e['norms'],e['valid'],centers)
            valid=e['valid']; op=e['meta']['operation']; prediction=np.argmax(scores,axis=1)
            means.append({'sample_id':e['sample_id'],'operation':op,'partition':e['meta']['analysis_partition'],
                          'windows':int(valid.sum()),'nearest_function_fraction':float(np.mean(prediction[valid]==OPS.index(op)))})
            del g
            print('PREVIEW_SCORES',i+1,'/',len(entries),flush=True)
        group={}
        for partition in ('discovery','holdout'):
            group[partition]={}
            for op in OPS:
                rows=[r for r in means if r['operation']==op and r['partition']==partition]
                group[partition][op]={'samples':len(rows),'mean_per_sample_nearest_fraction':float(np.mean([r['nearest_function_fraction'] for r in rows]))}
        report={'status':'complete','step':1,'samples':len(entries),'candidate_windows':sum(len(e['starts']) for e in entries),
                'method':'one label-guided original-space mean core per function; exploratory step-1 preview',
                'core_cosines':(centers@centers.T).cpu().numpy().tolist(),'sample_summary':group,
                'max_gram_vs_direct_relative_error':max(errors) if errors else None,
                'limits':['Held-out core samples still participate in SFT.','Only two holdout samples per function.',
                          'Function labels, task family and format are confounded.','Step 1 has initial LoRA parameters.',
                          'This preview uses one core per function; full queued analysis starts with two and may differ.'],
                'finished_utc':datetime.now(timezone.utc).isoformat()}
        write(DEST/'summary.json',report); write(DEST/'status.json',{'status':'complete'})
        print('PREVIEW_COMPLETE',json.dumps(report,ensure_ascii=False),flush=True)
    except BaseException as exc:
        write(status,{'status':'failed','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()

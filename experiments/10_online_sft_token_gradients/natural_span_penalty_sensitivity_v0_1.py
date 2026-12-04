#!/usr/bin/env python3
"""Examine segmentation regularization on saved SFT gradient matrices only."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/natural_span_penalty_sensitivity_v0_1.json'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def summarize(rows):
    lengths=[v for x in rows for v in x['span_lengths']]
    gains=[x['length_matched_gain'] for x in rows if x['length_matched_gain'] is not None]
    return {'sequences':len(rows), 'mean_spans_per_sequence':float(np.mean([x['segments'] for x in rows])) if rows else None,
            'median_span_tokens':float(np.median(lengths)) if lengths else None,
            'span_count':len(lengths), 'fraction_spans_at_most_four_tokens':sum(v<=4 for v in lengths)/len(lengths) if lengths else None,
            'informative_random_controls':len(gains), 'mean_length_matched_gain':float(np.mean(gains)) if gains else None}


def main():
    cfg=json.loads(CONFIG.read_text(encoding='utf8'))
    feature_config=ROOT/cfg['feature_config']
    opts=json.loads(feature_config.read_text(encoding='utf8'))
    src=ROOT/opts['output_directory'];dest=ROOT/cfg['output_directory']
    if dest.exists():raise FileExistsError('refusing to overwrite '+str(dest))
    if json.loads((src/'feature_status.json').read_text(encoding='utf8'))['status']!='complete':raise ValueError('features incomplete')
    infos=[json.loads(x) for x in (src/'features.jsonl').read_text(encoding='utf8').splitlines() if x]
    if len(infos)!=16 or set(str(x['step']) for x in infos)!=set(cfg['step_roles']):raise ValueError('unexpected sample inventory')
    legacy=load_module('legacy_span',ROOT/'experiments/10_online_sft_token_gradients/discover_gradient_spans.py')
    pilot=load_module('natural_span',ROOT/'experiments/10_online_sft_token_gradients/discover_natural_span_pilot_v0_1.py')
    start=time.monotonic();rows=[]
    for info in infos:
        with np.load(src/'features'/info['feature_file']) as archive:
            data={k:archive[k] for k in archive.files}
        prep=legacy.prepare(info,data,opts['relative_norm_floor'],opts['absolute_norm_floor'])
        n=len(prep['positions'])
        if n<2*opts['minimum_reliable_tokens_per_segment']:continue
        for penalty in cfg['penalties']:
            cuts=legacy.partition(prep['train'],penalty,opts['minimum_reliable_tokens_per_segment'])
            score,pairs=legacy.score(prep['validation'],prep['validation_available'],cuts)
            controls,distinct=pilot.random_length_control(legacy,info,prep,cuts,opts)
            ids=[0]
            for cut in cuts[1:-1]:
                ids.append((int(prep['positions'][cut-1])+1+int(prep['positions'][cut]))//2)
            ids.append(prep['total_tokens'])
            lengths=np.diff(ids).astype(int).tolist()
            rows.append({'sample_id':info['sample_id'],'operation':info['operation'],'step':info['step'],
                         'step_role':cfg['step_roles'][str(info['step'])],'penalty':penalty,'segments':len(lengths),
                         'span_lengths':lengths,'heldout_layer_cohesion':score,'heldout_token_pairs':pairs,
                         'length_matched_random_distinct_partitions':distinct,
                         'length_matched_gain':float(score-np.mean(controls)) if score is not None and controls and distinct>1 else None})
    dest.mkdir(parents=True)
    with (dest/'samples.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    summaries={str(p):{role:summarize([r for r in rows if r['penalty']==p and r['step_role']==role])
                       for role in cfg['step_roles'].values()} for p in cfg['penalties']}
    report={'status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),
            'config_sha256':sha(CONFIG),'script_sha256':sha(Path(__file__)),
            'feature_config_sha256':sha(feature_config),'features_sha256':sha(src/'features.jsonl'),
            'summaries':summaries,'notes':cfg['notes'],'elapsed_seconds':round(time.monotonic()-start,2)}
    legacy.write_json(dest/'summary.json',report)
    print('PENALTY_SENSITIVITY_COMPLETE',json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':main()

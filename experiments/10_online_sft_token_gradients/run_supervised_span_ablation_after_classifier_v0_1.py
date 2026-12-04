#!/usr/bin/env python3
from datetime import datetime,timezone
import json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[2]
base=root/'outputs/experiments/research_reset_v0_1'
control=base/'supervised_span_gradient_classifier_v0_1_control'
status=control/'ablation_queue_status.json'
upstream=base/'supervised_span_gradient_classifier_v0_1/status.json'
script=root/'experiments/10_online_sft_token_gradients/supervised_span_classifier_ablation_v0_1.py'
if status.exists(): raise FileExistsError('refusing to overwrite queue status')
def report(obj):
    obj['updated_utc']=datetime.now(timezone.utc).isoformat()
    tmp=status.with_name(status.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8'); os.replace(tmp,status)
while True:
    state=json.loads(upstream.read_text(encoding='utf8')) if upstream.exists() else {'status':'not_started'}
    if state.get('status')=='complete': break
    if state.get('status') in ('failed_or_interrupted','failed'):
        report({'status':'blocked','upstream':state}); raise SystemExit(1)
    report({'status':'waiting','upstream_status':state.get('status'),'completed_steps':state.get('completed_steps',0)})
    time.sleep(15)
report({'status':'running','phase':'feature_ablation'})
result=subprocess.run([sys.executable,'-u',str(script)],cwd=root)
report({'status':'complete' if result.returncode==0 else 'failed','phase':'feature_ablation','exit_code':result.returncode})
raise SystemExit(result.returncode)

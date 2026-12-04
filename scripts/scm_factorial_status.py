#!/usr/bin/env python3
"""Report the SCM method-factorial queue and its recent training records."""
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/experiments/research_reset_v0_1/scm_method_factorial_v0_1'


def process(pid):
 if sys.platform!='linux' or not isinstance(pid,int):return 'not_verified_on_this_host'
 p=Path('/proc')/str(pid)/'stat'
 if not p.exists():return 'not_present'
 try:
  raw=p.read_text(encoding='ascii');state=raw[raw.rfind(')')+2:].split()[0]
  return {'T':'suspended','t':'suspended','Z':'zombie'}.get(state,'present_'+state)
 except (OSError,IndexError):return 'unreadable'


def main():
 path=BASE/'run_control/state.json'
 if not path.exists():
  print(json.dumps({'status':'not_available_in_this_workspace','note':'The complete runs and logs reside on the remote server.'},ensure_ascii=False,indent=2));return
 data=json.loads(path.read_text(encoding='utf8'));current=data.get('current');last=None
 if current and current['action']=='train':
  label=f"{current['condition']}_seed{current['seed']}"
  log=BASE/'adapters'/label/'train_log.jsonl'
  if log.exists():
   with log.open(encoding='utf8') as f:
    for line in f:
     if line.strip():last=json.loads(line)
 result={'status':data['status'],'supervisor_process_state':process(data.get('supervisor_pid')),
         'current':current,'current_process_state':process(current.get('pid')) if current else None,
         'latest_train_step':{k:last.get(k) for k in ('step','examples_seen','selected_loss','preclip_grad_norm','clip_scale','elapsed_seconds')} if last else None,
         'completed_stages':len(data.get('completed',[])),'planned_stages':data['planned_stages'],
         'completed_training_runs':sum(x['action']=='train' for x in data.get('completed',[])),
         'completed_evaluations':sum(x['action']=='evaluate' for x in data.get('completed',[])),
         'completed_ppl':sum(x['action']=='ppl' for x in data.get('completed',[])),
         'planned_training_runs':data['planned_conditions'],'failed':data.get('failed'),'updated_utc':data.get('updated_utc'),
         'note':'Observed PID state is host-local. Training and all automated scores are exploratory; rationale correctness is not verified.'}
 print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Read the four-step research reset status without changing any experiment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/experiments/research_reset_v0_1'


def load(path):
    if not path.is_file(): return None
    try: return json.loads(path.read_text(encoding='utf8'))
    except (OSError,ValueError): return None


def process(pid):
    if sys.platform!='linux' or not isinstance(pid,int): return 'not_verified_on_this_host'
    p=Path('/proc')/str(pid)/'stat'
    if not p.exists(): return 'not_present'
    try:
        raw=p.read_text(encoding='ascii'); state=raw[raw.rfind(')')+2:].split()[0]
        return {'T':'suspended','t':'suspended','Z':'zombie'}.get(state,'present_'+state)
    except (OSError,IndexError): return 'unreadable'


def main():
    assessment=load(BASE/'development_reassessment/summary.json')
    review=load(BASE/'blind_review/manifest.json')
    natural=load(BASE/'naturalness_review_v0_1/manifest.json')
    old=BASE/'lora_location_pilot/run_control'
    corrected=BASE/'lora_location_corrected_v0_2/run_control'
    state=load(corrected/'state.json')
    current=state.get('current') if state else None
    a1=load(ROOT/'outputs/experiments/a1_scm_expansion_v0_1/run_control/manual_pause_2026-11-17.json')
    result={
      'development_reassessment':None if assessment is None else {k:assessment.get(k) for k in ('status','split','response_count','judge_item_count')},
      'blind_review':None if review is None else {k:review.get(k) for k in ('case_count','answer_count','human_reviewed')},
      'naturalness_review':None if natural is None else {k:natural.get(k) for k in ('status','cases','answers','human_reviewed')},
      'flawed_location_pilot_retired':(old/'retired_anli_reason_20261117.json').exists(),
      'corrected_location':None if state is None else {'recorded_status':state.get('status'),
         'supervisor_process_state':process(state.get('supervisor_pid')),'current':current,
         'current_process_state':process(current.get('pid')) if current else None,
         'completed':state.get('completed',[]),'failed':state.get('failed'),'updated_utc':state.get('updated_utc')},
      'old_a1_scm':None if a1 is None else {'pause_recorded':a1.get('status'),
          'supervisor_process_state':process(a1.get('supervisor_pid')),
          'additional_records_at_pause':a1.get('additional_records')},
      'notes':['A process status refers only to this host and PID existence is not a full identity verification.',
               'Historical A1 state.json may say running after SIGSTOP; inspect actual process status.',
               'SCM design and B remain research plans until supporting interventions are complete.']}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': main()

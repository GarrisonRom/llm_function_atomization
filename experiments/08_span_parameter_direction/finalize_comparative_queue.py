#!/usr/bin/env python3
"""Pair the full generation comparisons after their source queue completes."""
from pathlib import Path
import json
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/span_parameter_direction_v0_1.json'


def save(path, state):
    temporary = path.with_name(path.name+'.partial')
    with temporary.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(state, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temporary,path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT/cfg['run_directory']
    source_status = run/'evaluation_queue_status.json'
    status_path = run/'comparative_analysis_queue_status.json'
    if status_path.exists():
        raise FileExistsError(status_path)
    state = {'status':'waiting_for_evaluation', 'completed_operations':[], 'current':None}
    save(status_path,state)
    while True:
        try:
            source=json.loads(source_status.read_text(encoding='utf8'))
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(5)
            continue
        if source.get('status') == 'complete':
            break
        if source.get('status') != 'running':
            state['status']='blocked_by_evaluation'
            state['evaluation_status']=source.get('status')
            save(status_path,state)
            raise SystemExit('source evaluation queue is not running or complete')
        pid=int((run/'evaluation_queue.pid').read_text().strip())
        process=Path('/proc')/str(pid)
        try:
            stat=(process/'stat').read_text()
            command=(process/'cmdline').read_bytes()
        except FileNotFoundError:
            stat=''
            command=b''
        if (not stat or stat.split(') ',1)[1].split()[0]=='Z'
                or b'run_evaluation_queue.py' not in command):
            state['status']='blocked_by_missing_evaluation_process'
            save(status_path,state)
            raise SystemExit('source evaluation process is absent')
        time.sleep(15)
    common=('skill','full_sft','fewshot_sft','whole','primary','random','forward_only','other_function','primary_skill')
    state['status']='running'
    save(status_path,state)
    for op in cfg['operations']:
        state['current']=op
        save(status_path,state)
        conditions=common+tuple(cfg['extra_roles'][op])
        dest=run/'paired_generation_analysis_v0_1'/op/'comparative_450'
        if dest.exists():
            raise FileExistsError(dest)
        cmd=['/root/miniconda3/bin/python','-u','experiments/08_span_parameter_direction/analyze_paired_generation.py',
             '--operation',op,'--phases','000:005,005:020,025:065','--conditions',','.join(conditions),
             '--tag','comparative_450']
        print('COMPARATIVE_FINALIZE_START',op,flush=True)
        result=subprocess.run(cmd,cwd=ROOT).returncode
        if result:
            state['status']='failed'
            state['returncode']=result
            save(status_path,state)
            raise SystemExit(result)
        state['completed_operations'].append(op)
        save(status_path,state)
    state['status'],state['current']='complete',None
    save(status_path,state)
    print('COMPARATIVE_FINALIZE_COMPLETE',flush=True)


if __name__ == '__main__':
    main()

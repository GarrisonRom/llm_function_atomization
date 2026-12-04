#!/usr/bin/env python3
"""Queue independent span-radius evaluation behind the existing forward queue."""
from pathlib import Path
import json
import os
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/training/span_parameter_direction_v0_1.json'


def write_status(path, payload):
    partial = path.with_name(path.name+'.partial')
    with partial.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(partial, path)


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT/cfg['run_directory']
    source_status = run/'pure_forward_queue_status.json'
    state_path = run/'independent_span_queue_status.json'
    if state_path.exists():
        raise FileExistsError(state_path)
    jobs = [{'stage':'tune', 'operation':op} for op in cfg['operations']]
    for offset, count in ((0,5),(5,20),(25,65)):
        for op in cfg['operations']:
            for condition in ('primary_self_full','primary_self_span'):
                jobs.append({'stage':'generate', 'operation':op, 'condition':condition, 'offset':offset, 'count':count})
            total = 5*(offset+count)
            phase_names = {0:'000:005', 5:'000:005,005:020', 25:'000:005,005:020,025:065'}
            jobs.append({'stage':'analysis', 'operation':op, 'phases':phase_names[offset],
                         'tag':f'independent_span_{total}'})
    state = {'status':'waiting_for_forward_queue', 'total_jobs':len(jobs), 'completed_jobs':0, 'current':None, 'history':[]}
    write_status(state_path,state)
    while True:
        try:
            source = json.loads(source_status.read_text(encoding='utf8'))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(2)
            continue
        if source.get('status') == 'complete':
            break
        if source.get('status') != 'running':
            state['status'] = 'blocked_by_forward_queue'
            state['forward_queue_status'] = source.get('status')
            write_status(state_path,state)
            raise SystemExit('forward queue did not complete normally')
        pid = int((run/'pure_forward_queue.pid').read_text().strip())
        stat = Path('/proc')/str(pid)/'stat'
        if not stat.exists() or stat.read_text().split(') ',1)[1].split()[0] == 'Z':
            state['status'] = 'blocked_by_missing_forward_process'
            write_status(state_path,state)
            raise SystemExit('forward queue process disappeared')
        time.sleep(15)
    state['status'] = 'running'
    write_status(state_path,state)
    for number, job in enumerate(jobs,1):
        state['current'] = job | {'number':number}
        write_status(state_path,state)
        op, stage = job['operation'], job['stage']
        if stage == 'analysis':
            cmd = ['/root/miniconda3/bin/python','-u','experiments/08_span_parameter_direction/analyze_paired_generation.py',
                   '--operation',op,'--phases',job['phases'],'--conditions','primary_self_full,primary_self_span',
                   '--tag',job['tag']]
        else:
            cmd = ['/root/miniconda3/bin/python','-u','experiments/08_span_parameter_direction/independent_span_radius.py',
                   '--operation',op,'--stage',stage]
        if stage == 'generate':
            cmd += ['--condition',job['condition'],'--offset-per-family',str(job['offset']),
                    '--count-per-family',str(job['count'])]
        start = time.monotonic()
        print('INDEPENDENT_SPAN_QUEUE_START',number,'/',len(jobs),job,flush=True)
        result = subprocess.run(cmd,cwd=ROOT).returncode
        elapsed = round(time.monotonic()-start,2)
        state['history'].append(job | {'returncode':result,'elapsed_seconds':elapsed})
        state['completed_jobs'] = len(state['history'])
        if result:
            state['status'] = 'failed'
            write_status(state_path,state)
            raise SystemExit(result)
        write_status(state_path,state)
        print('INDEPENDENT_SPAN_QUEUE_DONE',number,'/',len(jobs),job,elapsed,flush=True)
    state['status'], state['current'] = 'complete',None
    write_status(state_path,state)
    print('INDEPENDENT_SPAN_QUEUE_COMPLETE',len(jobs),flush=True)


if __name__ == '__main__':
    main()

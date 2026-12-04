#!/usr/bin/env python3
"""Stop the two user-designated paused SCM processes and preserve results."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,signal,sys,time

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SUPERVISOR=468037
WORKER=468850
RUN=ROOT/'outputs/experiments/a1_scm_expansion_v0_1'
AUDIT=RUN/'run_control/stopped_by_user_20261122.json'
STATE=RUN/'run_control/state.json'
RESULTS=RUN/'additional/interventions.jsonl'
EXPECTED={SUPERVISOR:'supervise_scm_expansion_v0_1.py',WORKER:'run_scm_expansion_v0_1.py'}


def snapshot(pid):
    p=Path('/proc')/str(pid)
    command=[x.decode('utf-8','replace') for x in (p/'cmdline').read_bytes().split(b'\0') if x]
    fields=(p/'stat').read_text(encoding='ascii').rsplit(')',1)[1].split()
    return {'pid':pid,'state':fields[0],'ppid':int(fields[1]),'start_time_ticks':int(fields[19]),'command':command}


def main():
    if Path.cwd().resolve()!=ROOT or AUDIT.exists():raise RuntimeError('unexpected directory or existing audit')
    procs={p:snapshot(p) for p in EXPECTED}
    for pid,info in procs.items():
        if info['state'] not in ('T','t') or not any(Path(x).name==EXPECTED[pid] for x in info['command']):
            raise RuntimeError('process is not the expected paused job: '+str(pid))
    if procs[WORKER]['ppid']!=SUPERVISOR:raise RuntimeError('unexpected process relationship')
    previous=json.loads(STATE.read_text(encoding='utf8'))
    if previous.get('pid')!=SUPERVISOR:raise RuntimeError('state file points at another supervisor')
    raw=RESULTS.read_bytes()
    if raw and not raw.endswith(b'\n'):raise RuntimeError('incomplete last result row')
    rows=[json.loads(line) for line in raw.splitlines()]
    if any(row.get('index')!=i for i,row in enumerate(rows)):raise RuntimeError('result prefix mismatch')
    digest=sha256(raw).hexdigest()
    audit={'status':'stopping','requested':'user asked to remove the old paused SCM processes',
      'started_utc':datetime.now(timezone.utc).isoformat(),'processes':list(procs.values()),
      'previous_state':previous,'retained_result_path':str(RESULTS.relative_to(ROOT)),
      'retained_result_bytes':len(raw),'retained_result_sha256':digest,'recorded_pairs':len(rows),
      'scope':'stop process only; existing experiment results and model files remain',
      'resume_note':'Runner supports --resume after checking frozen dependencies, data and checkpoint; resume not attempted.'}
    with AUDIT.open('x',encoding='utf8') as f:json.dump(audit,f,ensure_ascii=False,indent=2);f.write('\n')
    for pid in (WORKER,SUPERVISOR):
        now=snapshot(pid)
        if (now['start_time_ticks'],now['state'],now['command'])!=(procs[pid]['start_time_ticks'],procs[pid]['state'],procs[pid]['command']):
            raise RuntimeError('process changed during stop: '+str(pid))
        os.kill(pid,signal.SIGKILL)
    terminal={}
    for _ in range(100):
        terminal={}
        for pid in (WORKER,SUPERVISOR):
            try:terminal[pid]=snapshot(pid)['state']
            except FileNotFoundError:terminal[pid]='not_present'
        if all(x in ('Z','not_present') for x in terminal.values()):break
        time.sleep(0.1)
    if any(x not in ('Z','not_present') for x in terminal.values()):raise RuntimeError('processes did not exit: '+repr(terminal))
    if sha256(RESULTS.read_bytes()).hexdigest()!=digest:raise RuntimeError('result changed while stopping')
    stopped={'status':'stopped','stage':'additional','detail':'Stopped at user request; completed results retained.',
             'pid':SUPERVISOR,'timestamp_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
    pending=STATE.with_suffix('.pending');pending.write_text(json.dumps(stopped,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(pending,STATE)
    audit.update(status='complete',terminal_states=terminal,finished_utc=datetime.now(timezone.utc).isoformat(),new_state=stopped)
    pending=AUDIT.with_suffix('.pending');pending.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(pending,AUDIT)
    print(json.dumps({'status':'complete','recorded_pairs':len(rows),'terminal_states':terminal,
                      'retained_result_sha256':digest},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

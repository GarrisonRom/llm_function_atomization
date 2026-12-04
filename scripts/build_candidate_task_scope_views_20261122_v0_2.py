#!/usr/bin/env python3
"""Partition cleaned candidate data into transparent task-scope views.

These are routing labels, not semantic-quality, rights, or training approvals.
All input records appear in exactly one view of the same candidate split.
"""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,shutil,sqlite3,time,traceback

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_4'
OUT=ROOT/'data/processed/functional_atoms/candidate_task_scope_views_20261122_v0_2'
RULE_TASKS={'exact_quote_in_passage','choose_exact_quote_in_passage','multilingual_exact_span_redaction'}
SYNTHETIC_TASKS={'itemized_response_check_synthetic','multi_constraint_choice_or_abstain',
                 'executable_python_repair_synthetic','counterfactual_exact_year_edit'}
EXAM_TASKS={'multiple_choice','math_word_problem'}
SCOPES=('literal_rule_controls','synthetic_controls','exam_math_controls','remaining_candidates')


def category(fn):
    if fn in RULE_TASKS:return 'literal_rule_controls'
    if fn in SYNTHETIC_TASKS:return 'synthetic_controls'
    if fn in EXAM_TASKS:return 'exam_math_controls'
    return 'remaining_candidates'


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def status(obj):
    p=OUT/'status.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free<38*1024**3:raise RuntimeError('insufficient disk reserve')
    manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='working_candidate_not_training_approval':raise ValueError('source incomplete')
    OUT.mkdir(parents=True);started=time.monotonic();counts=Counter();detail=Counter()
    try:
        db=sqlite3.connect(OUT/'scope_lineage.sqlite')
        db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL; PRAGMA cache_size=-131072;
          CREATE TABLE scope_lineage(split TEXT NOT NULL, source_line INTEGER NOT NULL, sample_id TEXT NOT NULL,
            function_id TEXT NOT NULL, scope TEXT NOT NULL, scope_line INTEGER NOT NULL,
            PRIMARY KEY(split,source_line), UNIQUE(split,scope,scope_line));''')
        outputs={};batch=[]
        for split in ('train','validation'):
            source=SOURCE/('candidate_'+split+'.jsonl');expected=manifest['outputs'][source.name]
            outs={s:(OUT/(split+'_'+s+'.jsonl')).open('wb') for s in SCOPES}
            hashes={s:sha256() for s in SCOPES};local=Counter();h=sha256()
            status({'status':'routing','split':split})
            with source.open('rb') as f:
                for n,raw in enumerate(f,1):
                    h.update(raw);z=json.loads(raw);scope=category(z['function_id'])
                    outs[scope].write(raw);hashes[scope].update(raw);local[scope]+=1
                    detail[(split,scope,z['operation'],z['function_id'],z['source'].get('dataset_id'))]+=1
                    batch.append((split,n,z['sample_id'],z['function_id'],scope,local[scope]))
                    if len(batch)>=5000:
                        db.executemany('INSERT INTO scope_lineage VALUES(?,?,?,?,?,?)',batch);batch.clear()
                    if n%100000==0:
                        db.commit();status({'status':'routing','split':split,'rows':n,'counts':dict(counts)})
                        print('routed',split,n,flush=True)
            if batch:db.executemany('INSERT INTO scope_lineage VALUES(?,?,?,?,?,?)',batch);batch.clear()
            db.commit()
            if h.hexdigest()!=expected['sha256'] or sum(local.values())!=expected['rows']:
                raise ValueError('input count or hash mismatch')
            for scope,f in outs.items():
                f.close();path=OUT/(split+'_'+scope+'.jsonl')
                if digest(path)!=hashes[scope].hexdigest():raise ValueError('output digest mismatch')
                outputs[path.name]={'rows':local[scope],'sha256':hashes[scope].hexdigest(),'bytes':path.stat().st_size}
                counts[split+'/'+scope]=local[scope]
        total=sum(v for k,v in counts.items())
        if db.execute('SELECT count(*) FROM scope_lineage').fetchone()[0]!=total:raise ValueError('lineage mismatch')
        db.close()
        detail_path=OUT/'scope_counts.jsonl'
        with detail_path.open('w',encoding='utf-8',newline='\n') as f:
            for k,v in sorted(detail.items(),key=lambda x:tuple(str(y) for y in x[0])):
                f.write(json.dumps({'split':k[0],'scope':k[1],'operation':k[2],'function_id':k[3],
                                    'dataset':k[4],'rows':v},ensure_ascii=False)+'\n')
        outputs['scope_counts.jsonl']={'sha256':digest(detail_path),'bytes':detail_path.stat().st_size}
        outputs['scope_lineage.sqlite']={'sha256':digest(OUT/'scope_lineage.sqlite'),'bytes':(OUT/'scope_lineage.sqlite').stat().st_size}
        result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'task_scope_views_not_quality_approval',
          'source_manifest_sha256':digest(SOURCE/'manifest.json'),'script_sha256':digest(Path(__file__)),
          'elapsed_seconds':round(time.monotonic()-started,1),'counts':dict(counts),'outputs':outputs,
          'rules':{'literal_rule_controls':sorted(RULE_TASKS),'synthetic_controls':sorted(SYNTHETIC_TASKS),
                   'exam_math_controls':sorted(EXAM_TASKS),'remaining_candidates':'all other function_id values'},
          'limits':['Routing is based only on existing function_id, not semantic review.',
                    'The remaining set can still contain trivial, incorrect, conflicting, unlicensed or otherwise unsuitable records.',
                    'Controls are kept as controls; the label does not assert they are wrong.',
                    'Every candidate appears in exactly one scope per split; source-line mapping is in scope_lineage.sqlite.',
                    'No protected final-test answers were accessed.']}
        (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        status({'status':'complete','counts':dict(counts)})
        print(json.dumps({'counts':dict(counts)},ensure_ascii=False),flush=True)
    except BaseException:
        status({'status':'failed','traceback':traceback.format_exc()});raise


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Deduplicate code tasks whose only input difference is VCS footer metadata.

Full non-footer input and full reference/evaluation contracts must match.
Original candidate and all source-to-representative decisions are retained.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,re,shutil,sqlite3,time,traceback

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_4'
OUT=ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_5'
FOOTER=re.compile(r'^(git-svn-id:|--HG--|extra\s*:\s*convert_revision\s*:|Review URL:)',re.I)


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def code_signature(z):
    if z.get('function_id')!='code_edit_from_commit_description' or z.get('source',{}).get('dataset_id')!='commitpackft_python':return None
    inp=z.get('input');desc=inp.get('commit_description') if isinstance(inp,dict) else None
    if not isinstance(desc,str):return None
    lines=desc.splitlines();removed=[line for line in lines if FOOTER.match(line.strip())]
    clean='\n'.join(line for line in lines if not FOOTER.match(line.strip())).strip()
    if not clean:return None
    edited={**inp,'commit_description':clean}
    contract={'reference':z.get('reference'),'has_evaluation':'evaluation' in z,'evaluation':z.get('evaluation')}
    value=[z.get('operation'),z.get('function_id'),z.get('language'),edited,contract]
    return sha256(canonical(value)).digest(),bool(removed),desc


def status(obj):
    p=OUT/'status.json';t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(t,p)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free<38*1024**3:raise RuntimeError('insufficient disk reserve')
    mp=SOURCE/'manifest.json';m=json.loads(mp.read_text(encoding='utf-8'))
    if m['status']!='working_candidate_not_training_approval' or digest(SOURCE/'decisions.sqlite')!=m['outputs']['decisions.sqlite']['sha256']:
        raise ValueError('candidate or source decisions mismatch')
    OUT.mkdir(parents=True);started=time.monotonic();groups=defaultdict(list);counts=Counter()
    try:
        for split in ('train','validation'):
            path=SOURCE/('candidate_'+split+'.jsonl');h=sha256();n=0
            status({'status':'finding_code_metadata_duplicates','split':split})
            with path.open('rb') as f:
                for n,raw in enumerate(f,1):
                    h.update(raw)
                    if b'code_edit_from_commit_description' not in raw:continue
                    z=json.loads(raw);sig=code_signature(z)
                    if sig is not None:groups[(split,sig[0])].append((n,z['sample_id'],sig[1],sig[2]))
            if n!=m['outputs'][path.name]['rows'] or h.hexdigest()!=m['outputs'][path.name]['sha256']:
                raise ValueError('source hash/count changed')
        removal={};group_rows=[]
        for (split,h),items in sorted(groups.items(),key=lambda p:(p[0][0],p[0][1])):
            if len(items)<2 or not any(x[2] for x in items) or len({x[3] for x in items})<2:continue
            items.sort(key=lambda x:x[0]);rep=items[0]
            group_rows.append({'split':split,'normalized_task_contract_sha256':h.hex(),
                 'representative_source_line':rep[0],'representative_sample_id':rep[1],
                 'members':[{'source_line':i,'sample_id':sid,'contains_footer':present} for i,sid,present,_ in items]})
            counts['groups/'+split]+=1
            for line,sid,_,_ in items[1:]:
                removal[(split,line)]=(rep[0],sid,rep[1],h)
                counts['removed/'+split]+=1
        target=OUT/'code_metadata_duplicate_groups.jsonl'
        with target.open('w',encoding='utf-8',newline='\n') as f:
            for row in group_rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
        shutil.copyfile(SOURCE/'decisions.sqlite',OUT/'decisions.sqlite')
        db=sqlite3.connect(OUT/'decisions.sqlite')
        db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL;
          PRAGMA temp_store=FILE; PRAGMA cache_size=-131072;
          CREATE TEMP TABLE removals(split TEXT,old_line INTEGER,rid INTEGER PRIMARY KEY,
                                      representative_rid INTEGER,signature BLOB);''')
        needed={(s,line) for s,line in removal}
        needed.update((s,v[0]) for (s,_),v in removal.items())
        mapping={}
        for rid,split,line in db.execute("SELECT rid,output_split,output_line FROM decisions WHERE decision='keep'"):
            if (split,line) in needed:mapping[(split,line)]=rid
        if set(mapping)!=needed:raise ValueError('cannot trace all duplicate candidate lines')
        removals=[(s,line,mapping[(s,line)],mapping[(s,v[0])],v[3]) for (s,line),v in removal.items()]
        db.executemany('INSERT INTO removals VALUES(?,?,?,?,?)',removals)
        aliases=db.execute('''SELECT COUNT(*) FROM decisions d JOIN removals r ON d.representative_rid=r.rid
                               WHERE d.decision='duplicate_exact_task_contract' ''').fetchone()[0]
        if aliases:raise ValueError('exact duplicate aliases point at a record to be removed')
        db.execute('''UPDATE decisions SET decision='duplicate_code_commit_metadata',
          representative_rid=(SELECT representative_rid FROM removals WHERE removals.rid=decisions.rid),
          output_split=NULL,output_line=NULL,post_input_hash=NULL,post_contract_hash=NULL
          WHERE rid IN (SELECT rid FROM removals)''')
        db.execute('''UPDATE decisions SET output_line=output_line-(SELECT COUNT(*) FROM removals r
          WHERE r.split=decisions.output_split AND r.old_line<decisions.output_line)
          WHERE decision='keep' AND output_split IN ('train','validation')''')
        db.commit();db.close()
        outputs={}
        for split in ('train','validation'):
            inp=SOURCE/('candidate_'+split+'.jsonl');dest=OUT/inp.name
            inhash=sha256();outhash=sha256();rows=0;seen=set()
            status({'status':'exporting_deduplicated_candidate','split':split,'counts':dict(counts)})
            with inp.open('rb') as source,dest.open('wb') as out:
                for line,raw in enumerate(source,1):
                    inhash.update(raw)
                    if (split,line) in removal:
                        z=json.loads(raw);sig=code_signature(z)
                        if z['sample_id']!=removal[(split,line)][1] or sig is None or sig[0]!=removal[(split,line)][3]:
                            raise ValueError('removed code record no longer matches the group')
                        seen.add((split,line));continue
                    out.write(raw);outhash.update(raw);rows+=1
                    if line%100000==0:
                        status({'status':'exporting_deduplicated_candidate','split':split,'rows_read':line})
            if inhash.hexdigest()!=m['outputs'][inp.name]['sha256'] or seen!={k for k in removal if k[0]==split}:
                raise ValueError('source changed or duplicate rows missing')
            if digest(dest)!=outhash.hexdigest():raise ValueError('output hash mismatch')
            outputs[dest.name]={'rows':rows,'sha256':outhash.hexdigest(),'bytes':dest.stat().st_size}
        outputs['decisions.sqlite']={'sha256':digest(OUT/'decisions.sqlite'),'bytes':(OUT/'decisions.sqlite').stat().st_size}
        outputs[target.name]={'sha256':digest(target),'bytes':target.stat().st_size}
        new_counts=dict(m['counts']);removed=sum(1 for _ in removal)
        new_counts['keep']-=removed;new_counts['duplicate_code_commit_metadata']=removed
        if new_counts['keep']!=sum(x['rows'] for k,x in outputs.items() if k.startswith('candidate_')):
            raise ValueError('candidate counts do not balance')
        result=dict(m)
        result.update(created_utc=datetime.now(timezone.utc).isoformat(),
          elapsed_seconds=round(time.monotonic()-started,1),counts=new_counts,outputs=outputs,
          previous_candidate_manifest_sha256=digest(mp),script_sha256=digest(Path(__file__)),
          code_metadata_dedup_counts=dict(counts),
          code_metadata_rule='Only specified VCS footer lines are removed from description; every other input field and full reference/evaluation must match.')
        result['limits']=list(m['limits'])+['Commit metadata normalization is restricted to the listed footer patterns and exact remaining task/contract equality; other near duplicates may remain.']
        (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        status({'status':'complete','counts':new_counts,'code_metadata_dedup_counts':dict(counts)})
        print(json.dumps({'counts':new_counts,'code_metadata_dedup':dict(counts)},ensure_ascii=False),flush=True)
    except BaseException:
        status({'status':'failed','traceback':traceback.format_exc()});raise


if __name__=='__main__':main()

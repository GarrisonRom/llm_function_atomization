#!/usr/bin/env python3
"""Rescan actual exported data and its source/duplicate mapping."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,shutil,sqlite3,time,traceback,unicodedata
import dedup_commit_metadata_candidate_20261122_v0_1 as code_dedup

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_5'
INDEX=ROOT/'outputs/data_audits/candidate_batch_repair_20261122_v0_1'
OUT=ROOT/'outputs/data_audits/candidate_repair_verification_20261122_v0_5'


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def canonical(v):
    return json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')


def norm(v):
    if isinstance(v,str):return ' '.join(unicodedata.normalize('NFKC',v).casefold().split())
    if isinstance(v,list):return [norm(x) for x in v]
    if isinstance(v,dict):return {k:norm(x) for k,x in v.items()}
    return v


def atomic(obj):
    p=OUT/'status.json';t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(t,p)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free<30*1024**3:raise RuntimeError('disk reserve reached')
    m=json.loads((DATA/'manifest.json').read_text(encoding='utf-8'))
    im=json.loads((INDEX/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='working_candidate_not_training_approval':raise ValueError('candidate not complete')
    if digest(DATA/'decisions.sqlite')!=m['outputs']['decisions.sqlite']['sha256'] or digest(INDEX/'index.sqlite')!=im['index_sha256']:
        raise ValueError('source mapping hash mismatch')
    OUT.mkdir(parents=True);started=time.monotonic();counts=Counter();by_function=Counter()
    try:
        mapping=sqlite3.connect('file:'+str(DATA/'decisions.sqlite')+'?mode=ro',uri=True)
        mapping.execute('ATTACH DATABASE ? AS src',('file:'+str(INDEX/'index.sqlite')+'?mode=ro',))
        scratch=sqlite3.connect(OUT/'verification.sqlite')
        scratch.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL;
            PRAGMA temp_store=FILE; PRAGMA cache_size=-131072;
            CREATE TABLE fingerprints(input_hash BLOB NOT NULL,normalized_hash BLOB NOT NULL,split TEXT NOT NULL);''')
        bad_map=mapping.execute('''SELECT count(*) FROM decisions d
          JOIN src.records r ON r.rid=d.rid
          LEFT JOIN decisions k ON k.rid=d.representative_rid
          LEFT JOIN src.records kr ON kr.rid=k.rid
          WHERE d.decision='duplicate_exact_task_contract' AND
            (k.decision IS NULL OR k.decision!='keep' OR r.input_hash!=kr.input_hash OR r.contract_hash!=kr.contract_hash)''').fetchone()[0]
        counts['bad_duplicate_representative_mappings']=bad_map
        if bad_map:raise ValueError('invalid duplicate mapping')
        bad_code_map=mapping.execute('''SELECT count(*) FROM decisions d
          LEFT JOIN decisions k ON k.rid=d.representative_rid
          WHERE d.decision='duplicate_code_commit_metadata' AND (k.decision IS NULL OR k.decision!='keep')''').fetchone()[0]
        counts['bad_code_metadata_representative_mappings']=bad_code_map
        if bad_code_map:raise ValueError('invalid code duplicate mapping')
        # Check every materialized group against the previous candidate inputs.
        plan_path=DATA/'code_metadata_duplicate_groups.jsonl'
        if digest(plan_path)!=m['outputs'][plan_path.name]['sha256']:raise ValueError('code plan hash mismatch')
        needed={}
        for line in plan_path.read_text(encoding='utf-8').splitlines():
            group=json.loads(line)
            for x in group['members']:
                key=(group['split'],x['source_line'])
                if key in needed:raise ValueError('duplicate code-plan member')
                needed[key]=(group['normalized_task_contract_sha256'],x['sample_id'])
        previous=ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_4'
        prior_manifest=json.loads((previous/'manifest.json').read_text(encoding='utf-8'))
        for split in ('train','validation'):
            old=previous/('candidate_'+split+'.jsonl');old_hash=sha256()
            with old.open('rb') as f:
                for n,raw in enumerate(f,1):
                    old_hash.update(raw);key=(split,n)
                    if key in needed:
                        z=json.loads(raw);sig=code_dedup.code_signature(z);expected,sid=needed.pop(key)
                        if sig is None or sig[0].hex()!=expected or z['sample_id']!=sid:
                            raise ValueError('code metadata group member does not match')
                        counts['code_metadata_group_members_checked']+=1
            if old_hash.hexdigest()!=prior_manifest['outputs'][old.name]['sha256']:
                raise ValueError('previous candidate source changed')
        if needed:raise ValueError('code metadata group member not found')
        val_groups=set();batch=[];by_split={};code_seen={}
        for split in ('validation','train'):
            name='candidate_'+split+'.jsonl';path=DATA/name;h=sha256();local=Counter()
            cursor=mapping.execute('''SELECT d.rid,d.output_line,d.post_input_hash,d.post_contract_hash,r.sample_id
              FROM decisions d JOIN src.records r USING(rid)
              WHERE d.decision='keep' AND d.output_split=? ORDER BY d.output_line''',(split,))
            atomic({'status':'rescanning','split':split,'counts':dict(counts)})
            with path.open('rb') as f:
                for line_no,raw in enumerate(f,1):
                    h.update(raw);z=json.loads(raw);orig=cursor.fetchone()
                    if orig is None or orig[1]!=line_no or orig[4]!=z.get('sample_id'):
                        raise ValueError('output-line mapping mismatch')
                    if z.get('candidate_split')!='candidate_'+split:raise ValueError('split field mismatch')
                    task=[z.get('operation'),z.get('function_id'),z.get('language'),z.get('input')]
                    contract={'reference':z.get('reference'),'has_evaluation':'evaluation' in z,'evaluation':z.get('evaluation')}
                    ih=sha256(canonical(task)).digest();ch=sha256(canonical(contract)).digest()
                    if ih!=orig[2] or ch!=orig[3]:raise ValueError('output content or contract mismatch')
                    nh=sha256(canonical(norm(task))).digest()
                    batch.append((ih,nh,split));local['rows']+=1
                    groups=z.get('group_keys') or []
                    if split=='validation':val_groups.update(groups)
                    else:local['rows_shared_recorded_validation_group']+=bool(val_groups.intersection(groups))
                    source=z.get('source') or {}
                    by_function[(split,z.get('operation'),z.get('function_id'),source.get('dataset_id'))]+=1
                    cs=code_dedup.code_signature(z)
                    if cs is not None:code_seen.setdefault((split,cs[0]),[]).append((cs[1],cs[2]))
                    if len(batch)>=5000:
                        scratch.executemany('INSERT INTO fingerprints VALUES(?,?,?)',batch);batch.clear()
                    if line_no%100000==0:
                        scratch.commit();atomic({'status':'rescanning','split':split,'rows':line_no,
                                                 'elapsed_seconds':round(time.monotonic()-started,1)})
                        print('checked',split,line_no,flush=True)
            if cursor.fetchone() is not None or local['rows']!=m['outputs'][name]['rows'] or h.hexdigest()!=m['outputs'][name]['sha256']:
                raise ValueError('output count/hash mismatch')
            counts.update({split+'_rows':local['rows'],split+'_shared_group_rows':local['rows_shared_recorded_validation_group']})
            by_split[split]=dict(local)
        if batch:scratch.executemany('INSERT INTO fingerprints VALUES(?,?,?)',batch)
        scratch.commit();atomic({'status':'checking_duplicate_fingerprints','counts':dict(counts)})
        scratch.execute('CREATE INDEX exact_hash ON fingerprints(input_hash)');scratch.commit()
        a=scratch.execute('''SELECT count(*),COALESCE(sum(n),0),COALESCE(sum(cross_split),0)
          FROM (SELECT count(*) n, COUNT(DISTINCT split)>1 cross_split FROM fingerprints
                GROUP BY input_hash HAVING count(*)>1)''').fetchone()
        counts['exact_task_groups_repeated']=a[0];counts['exact_task_rows_repeated']=a[1];counts['exact_task_cross_split_groups']=a[2]
        scratch.execute('CREATE INDEX normalized_hash ON fingerprints(normalized_hash)');scratch.commit()
        b=scratch.execute('''SELECT count(*),COALESCE(sum(n),0),COALESCE(sum(cross_split),0)
          FROM (SELECT count(*) n,COUNT(DISTINCT split)>1 cross_split FROM fingerprints
                GROUP BY normalized_hash HAVING count(DISTINCT input_hash)>1)''').fetchone()
        counts['normalized_distinct_input_groups']=b[0];counts['normalized_distinct_input_rows']=b[1];counts['normalized_cross_split_groups']=b[2]
        counts['remaining_code_metadata_duplicate_groups']=sum(
            len(v)>1 and any(x[0] for x in v) and len({x[1] for x in v})>1 for v in code_seen.values())
        scratch.close();mapping.close()
        rows=[{'split':k[0],'operation':k[1],'function_id':k[2],'dataset':k[3],'rows':v}
              for k,v in sorted(by_function.items(),key=lambda x:tuple(str(y) for y in x[0]))]
        with (OUT/'kept_task_distribution.jsonl').open('w',encoding='utf-8',newline='\n') as f:
            for z in rows:f.write(json.dumps(z,ensure_ascii=False)+'\n')
        result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'data_integrity_checks_complete_not_semantic_certification',
          'elapsed_seconds':round(time.monotonic()-started,1),'counts':dict(counts),'by_split':by_split,
          'data_manifest_sha256':digest(DATA/'manifest.json'),'index_manifest_sha256':digest(INDEX/'manifest.json'),
          'script_sha256':digest(Path(__file__)),'distribution_sha256':digest(OUT/'kept_task_distribution.jsonl'),
          'limits':['Exact task means equality of operation, function_id, language and complete structured input.',
                    'Normalized match can change meaning; absence here does not exclude paraphrases, translations, template variants or pretraining overlap.',
                    'Recorded group-key isolation is not proof of full material independence.',
                    'Data integrity checks are not a semantic, license, privacy or final-test approval.']}
        (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        atomic({'status':'complete','counts':dict(counts)})
        print(json.dumps({'status':'complete','counts':dict(counts)},ensure_ascii=False),flush=True)
    except BaseException:
        atomic({'status':'failed','traceback':traceback.format_exc()});raise


if __name__=='__main__':main()

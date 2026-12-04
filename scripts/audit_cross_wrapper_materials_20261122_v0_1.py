#!/usr/bin/env python3
"""Find shared long input fragments across candidate train/validation.

This is an identity/whitespace-normalized lead, not an automatic deletion rule.
No protected final-test answers are read.
"""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,os,shutil,sqlite3,time,traceback,unicodedata

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_3'
OUT=ROOT/'outputs/data_audits/cross_wrapper_material_leads_20261122_v0_1'
FIELDS=('material','materials','passage','evidence','original_code','original_text',
        'premise','instruction_and_text','sentences')
MIN_CHARS=120


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def leaves(value,path):
    if isinstance(value,str):
        if len(value)>=MIN_CHARS:yield path,value
    elif isinstance(value,list):
        for i,v in enumerate(value):yield from leaves(v,path+'/'+str(i))
    elif isinstance(value,dict):
        for key,v in value.items():
            if key not in ('instruction','instructions'):yield from leaves(v,path+'/'+key.replace('~','~0').replace('/','~1'))


def status(obj):
    p=OUT/'status.json';t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(t,p)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free<38*1024**3:raise RuntimeError('insufficient free space')
    m=json.loads((SOURCE/'manifest.json').read_text(encoding='utf-8'))
    if m['status']!='working_candidate_not_training_approval':raise ValueError('candidate incomplete')
    OUT.mkdir(parents=True);started=time.monotonic();counts=Counter()
    try:
        db=sqlite3.connect(OUT/'material_leads.sqlite')
        db.executescript('''PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL;
          PRAGMA cache_size=-131072; PRAGMA temp_store=FILE;
          CREATE TABLE fragments(normalized_hash BLOB NOT NULL,exact_hash BLOB NOT NULL,
            split TEXT NOT NULL,line_no INTEGER NOT NULL,sample_id TEXT NOT NULL,
            operation TEXT,function_id TEXT,dataset TEXT,input_path TEXT NOT NULL,characters INTEGER NOT NULL);''')
        batch=[]
        for split in ('train','validation'):
            path=SOURCE/('candidate_'+split+'.jsonl');h=sha256();n=0
            status({'status':'indexing','split':split})
            with path.open('rb') as f:
                for n,line in enumerate(f,1):
                    h.update(line);z=json.loads(line);inp=z['input'];seen=set()
                    for field in FIELDS:
                        if field not in inp:continue
                        for path_key,text in leaves(inp[field],'/input/'+field):
                            exact=sha256(text.encode('utf-8')).digest()
                            normalized=' '.join(unicodedata.normalize('NFKC',text).split())
                            nh=sha256(normalized.encode('utf-8')).digest()
                            if (path_key,exact) in seen:continue
                            seen.add((path_key,exact))
                            batch.append((nh,exact,split,n,z['sample_id'],z['operation'],z['function_id'],
                                          z['source'].get('dataset_id'),path_key,len(text)))
                            counts['fragments']+=1
                    counts['rows']+=1
                    if len(batch)>=5000:
                        db.executemany('INSERT INTO fragments VALUES(?,?,?,?,?,?,?,?,?,?)',batch);batch.clear()
                    if n%100000==0:
                        db.commit();status({'status':'indexing','split':split,'rows':n,'counts':dict(counts)})
                        print('indexed',split,n,flush=True)
            if batch:db.executemany('INSERT INTO fragments VALUES(?,?,?,?,?,?,?,?,?,?)',batch);batch.clear()
            db.commit()
            if n!=m['outputs'][path.name]['rows'] or h.hexdigest()!=m['outputs'][path.name]['sha256']:
                raise ValueError('source count/hash mismatch')
        status({'status':'grouping_shared_fragments','counts':dict(counts)})
        db.execute('CREATE INDEX fragment_normalized ON fragments(normalized_hash)');db.commit()
        db.execute('''CREATE TABLE cross_split_groups AS
          SELECT normalized_hash,COUNT(*) occurrences,COUNT(DISTINCT split||':'||line_no) record_rows,
                 COUNT(DISTINCT exact_hash) exact_variants
          FROM fragments GROUP BY normalized_hash HAVING COUNT(DISTINCT split)>1''')
        db.execute('CREATE UNIQUE INDEX cross_group_hash ON cross_split_groups(normalized_hash)');db.commit()
        counts['cross_split_fragment_groups']=db.execute('SELECT COUNT(*) FROM cross_split_groups').fetchone()[0]
        counts['cross_split_fragment_occurrences']=db.execute('SELECT COALESCE(SUM(occurrences),0) FROM cross_split_groups').fetchone()[0]
        counts['cross_split_exact_variant_groups']=db.execute('SELECT COUNT(*) FROM cross_split_groups WHERE exact_variants=1').fetchone()[0]
        for split in ('train','validation'):
            counts[split+'_records_with_fragment_lead']=db.execute('''SELECT COUNT(DISTINCT f.line_no)
              FROM fragments f JOIN cross_split_groups g USING(normalized_hash) WHERE f.split=?''',(split,)).fetchone()[0]
        target=OUT/'cross_split_group_summary.jsonl'
        with target.open('w',encoding='utf-8',newline='\n') as out:
            for row in db.execute('''SELECT hex(normalized_hash),occurrences,record_rows,exact_variants
                                      FROM cross_split_groups ORDER BY occurrences DESC,normalized_hash'''):
                out.write(json.dumps({'normalized_sha256':row[0].lower(),'fragment_occurrences':row[1],
                  'distinct_candidate_rows':row[2],'distinct_exact_strings':row[3]})+'\n')
        db.close()
        result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'material_leads_not_proven_leakage',
          'elapsed_seconds':round(time.monotonic()-started,1),'counts':dict(counts),'fields':list(FIELDS),
          'minimum_characters':MIN_CHARS,'normalization':'Unicode NFKC then whitespace collapse; case preserved',
          'source_manifest_sha256':digest(SOURCE/'manifest.json'),'script_sha256':digest(Path(__file__)),
          'database_sha256':digest(OUT/'material_leads.sqlite'),'summary_sha256':digest(target),
          'limits':['Shared fields/fragments may be valid distinct tasks, templates or common code; no records were removed.',
                    'NFKC and whitespace normalization may change meaning, especially code.',
                    'Excluded fields, short texts, paraphrases, translations and different phrasings can still overlap.',
                    'The scan covers candidate train and validation only, not the protected final test.']}
        (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        status({'status':'complete','counts':dict(counts)})
        print(json.dumps({'counts':dict(counts)},ensure_ascii=False),flush=True)
    except BaseException:
        status({'status':'failed','traceback':traceback.format_exc()});raise


if __name__=='__main__':main()

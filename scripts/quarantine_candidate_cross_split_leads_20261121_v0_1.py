#!/usr/bin/env python3
"""Create a separate group-level exclusion index from cross-split input leads.

Does not edit source data, remove records, or assert semantic equivalence of
different tasks. The source index uses normalized JSON representations.
"""
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,json,sqlite3
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/data_audits/full_candidate_row_index_20261121_v0_2'
OUT=ROOT/'outputs/data_audits/candidate_cross_split_quarantine_20261121_v0_1'


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def main():
 if OUT.exists():raise FileExistsError(OUT)
 manifest=json.loads((BASE/'manifest.json').read_text(encoding='utf8'))
 if manifest['status']!='all_listed_candidate_rows_indexed_semantics_pending':
  raise ValueError('source index is not complete')
 dbpath=BASE/'exact_overlap_index.sqlite3'
 db=sqlite3.connect('file:'+str(dbpath)+'?mode=ro',uri=True)
 direct=list(db.execute("SELECT r.input_hash,r.pool,r.line,r.sample_id,r.split FROM rows r JOIN input_cross_split i USING(input_hash) WHERE r.split IN ('candidate_train','candidate_validation') ORDER BY r.input_hash,r.split,r.pool,r.line"))
 if len({x[0] for x in direct})!=manifest['cross_train_validation_canonical_input_hashes']:
  raise ValueError('cross-split hash count mismatch')
 OUT.mkdir(parents=True)
 dpath=OUT/'direct_records.jsonl.gz';qpath=OUT/'quarantine_records_by_group.jsonl.gz'
 with gzip.open(dpath,'wt',encoding='utf8',newline='\n') as f:
  for h,pool,line,sid,split in direct:
   f.write(json.dumps({'canonical_input_hash':h,'pool':pool,'source_line':line,'sample_id':sid,'split':split},ensure_ascii=False)+'\n')
 query="""WITH direct AS (
  SELECT r.pool,r.line FROM rows r JOIN input_cross_split i USING(input_hash)
  WHERE r.split IN ('candidate_train','candidate_validation')
 ), blocked_groups AS (
  SELECT DISTINCT g.group_key FROM groups g JOIN direct d ON d.pool=g.pool AND d.line=g.line
 )
 SELECT DISTINCT g.group_key,r.pool,r.line,r.sample_id,r.split
 FROM groups g JOIN blocked_groups b ON b.group_key=g.group_key
 JOIN rows r ON r.pool=g.pool AND r.line=g.line
 ORDER BY g.group_key,r.pool,r.line"""
 total=Counter();groups=set();ids=set()
 with gzip.open(qpath,'wt',encoding='utf8',newline='\n') as f:
  for group,pool,line,sid,split in db.execute(query):
   f.write(json.dumps({'recorded_group_key':group,'pool':pool,'source_line':line,
                       'sample_id':sid,'split':split},ensure_ascii=False)+'\n')
   total['group_record_links']+=1;groups.add(group);ids.add((pool,line));total['link/'+pool+'/'+split]+=1
 db.close()
 result={'status':'conservative_group_exclusion_index_source_data_unchanged',
  'created_utc':datetime.now(timezone.utc).isoformat(),
  'source_index_manifest_sha256':sha(BASE/'manifest.json'),
  'source_database_sha256':sha(dbpath),'direct_normalized_input_hashes':len({x[0] for x in direct}),
  'direct_record_count':len(direct),'quarantined_recorded_groups':len(groups),
  'unique_pool_record_positions':len(ids),'group_record_links':total['group_record_links'],
  'links_by_pool_split':{k:v for k,v in total.items() if k.startswith('link/')},
  'files_sha256':{'direct_records.jsonl.gz':sha(dpath),'quarantine_records_by_group.jsonl.gz':sha(qpath)},
  'script_sha256':sha(Path(__file__)),
  'limitations':['Exclusion index is separate and must be explicitly applied by future dataset builders.',
   'Overlaps are normalized exact representations, not proof of duplicate annotations or complete dialogue identity.',
   'Directly checked inputs in this run were short initial user messages in ProsocialDialog; same words can be generic.',
   'Known group expansion only covers recorded keys in indexed candidate files.',
   'No paraphrase, translation, final-test reference, source rights or pretrained-model exposure was checked.',
   'Neither input equality nor exclusion approves any remaining record.']}
 (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({k:result[k] for k in ('direct_normalized_input_hashes','direct_record_count','quarantined_recorded_groups','unique_pool_record_positions')},ensure_ascii=False))


if __name__=='__main__':main()

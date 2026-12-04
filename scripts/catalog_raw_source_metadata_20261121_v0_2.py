#!/usr/bin/env python3
"""Catalog raw Parquet footers and parse explicitly train-side JSONL records.

Parquet access is footer/schema only, including potential holdouts: no cell
values are read. JSONL content is parsed only when the path identifies train
and is not protected, validation, test, or quarantined. Never outputs text.
"""
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,json,os,re,shutil,time,traceback
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
REGISTER=ROOT/'outputs/data_audits/project_dataset_coverage_register_20261121_v0_1'
INV=REGISTER/'manifest.json'
FILE_INDEX=REGISTER/'files.jsonl'
OUT=ROOT/'outputs/data_audits/raw_source_metadata_catalog_20261121_v0_2'
RESERVE=35*1024**3


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def atomic(p,obj):
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(tmp,p)


def classify(path):
 p=path.lower()
 if 'quarantine' in p:return 'quarantined'
 if re.search(r'(^|[/_.-])(test|holdout|protected|eval)([/_.-]|$)',p):return 'potential_test_or_protected'
 if re.search(r'(^|[/_.-])(validation|valid|val|dev)([/_.-]|$)',p):return 'potential_validation'
 if re.search(r'(^|[/_.-])train([/_.-]|$)',p):return 'train_named_candidate'
 return 'unknown_or_unspecified'


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free<RESERVE+1024**3:raise RuntimeError('disk reserve below 36 GiB')
 inventory=json.loads(INV.read_text(encoding='utf8'))
 files=[json.loads(line) for line in FILE_INDEX.read_text(encoding='utf8').splitlines() if line.strip()]
 if len(files)!=inventory['files'] or sha(FILE_INDEX)!=inventory['files_index_sha256']:
  raise ValueError('coverage register file count or checksum mismatch')
 paths=[x for x in files if x['path'].startswith('data/raw/')
        and x['path'].lower().endswith(('.parquet','.jsonl','.jsonl.gz'))]
 OUT.mkdir(parents=True);start=time.monotonic();counts=Counter();reports=[]
 state={'status':'scanning','files_completed':0,'input_files':len(paths)};atomic(OUT/'status.json',state)
 try:
  for i,item in enumerate(paths,1):
   if shutil.disk_usage(ROOT).free<RESERVE:raise RuntimeError('disk reserve below 35 GiB')
   rel=item['path'];p=ROOT/rel;kind=classify(rel)
   result={'path':rel,'bytes_in_snapshot':item['bytes'],'mtime_ns_in_snapshot':item['mtime_ns'],
           'file_split_hint':kind,'source_rights_status':'not_inferred',
           'semantic_status':'not_assessed','read_scope':None}
   try:
    if not p.is_file():
     result['status']='missing_at_scan';counts['missing_at_scan']+=1
    elif p.stat().st_size!=item['bytes'] or p.stat().st_mtime_ns!=item['mtime_ns']:
     result['status']='changed_since_inventory_not_read';counts[result['status']]+=1
    elif rel.lower().endswith('.parquet'):
     result['read_scope']='parquet_footer_schema_only_no_cell_values'
     pf=pq.ParquetFile(p);meta=pf.metadata;schema=pf.schema_arrow
     result.update(status='parquet_footer_read',num_rows=meta.num_rows,num_row_groups=meta.num_row_groups,
                   schema=[{'name':f.name,'type':str(f.type),'nullable':f.nullable} for f in schema])
     counts[result['status']]+=1;counts['parquet_footer_rows']+=meta.num_rows
    elif kind=='train_named_candidate':
     result['read_scope']='train_named_jsonl_parsed_top_level_structure_only'
     opener=gzip.open if rel.lower().endswith('.gz') else open
     row_count=0;bad=0;types=Counter();keys=Counter();errors=[]
     with opener(p,'rt',encoding='utf8',errors='strict') as f:
      for line_no,line in enumerate(f,1):
       if not line.strip():continue
       try:row=json.loads(line)
       except json.JSONDecodeError as exc:
        bad+=1
        if len(errors)<30:errors.append({'line':line_no,'kind':type(exc).__name__,'message':exc.msg})
        continue
       row_count+=1;types[type(row).__name__]+=1
       if isinstance(row,dict):keys.update(row.keys())
     result.update(status='train_jsonl_structure_scanned',parsed_rows=row_count,malformed_lines=bad,
                   top_level_types=dict(types),top_level_key_occurrences=dict(keys),
                   first_malformed_lines=errors)
     counts[result['status']]+=1;counts['train_jsonl_parsed_rows']+=row_count;counts['train_jsonl_malformed_lines']+=bad
    else:
     result.update(status='jsonl_not_read_due_to_split_or_quarantine',read_scope='file_metadata_only')
     counts[result['status']]+=1
   except (OSError,UnicodeError,ValueError,pa.ArrowException) as exc:
    result.update(status='read_error',error_type=type(exc).__name__,error=str(exc)[:500]);counts['read_error']+=1
   reports.append(result)
   if i%10==0 or i==len(paths):
    state={'status':'scanning','files_completed':i,'input_files':len(paths),
           'current_path':rel,'counts':dict(counts),'elapsed_seconds':round(time.monotonic()-start,1)}
    atomic(OUT/'status.json',state);print('PROGRESS',json.dumps(state),flush=True)
  path=OUT/'files.jsonl'
  path.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in reports),encoding='utf8',newline='\n')
  result={'status':'raw_metadata_catalog_complete_not_semantic_processing',
   'created_utc':datetime.now(timezone.utc).isoformat(),'source_snapshot_created_utc':inventory['inventory_created_utc'],
   'coverage_register_created_utc':inventory['created_utc'],'coverage_file_index_sha256':sha(FILE_INDEX),
   'coverage_register_manifest_sha256':sha(INV),'original_inventory_sha256':inventory['inventory_source_sha256'],'files_considered':len(paths),'counts':dict(counts),
   'elapsed_seconds':round(time.monotonic()-start,1),'pyarrow_version':pa.__version__,
   'files_sha256':sha(path),'script_sha256':sha(Path(__file__)),
   'limitations':['Path-based split hints are conservative heuristics, not source split verification.',
    'Parquet uses only footer row counts and schemas, never cell content.',
    'Test, validation, quarantine, and unknown JSONL content was not opened.',
    'Schema or JSON parse success is not functional adequacy, reference correctness, license, or privacy approval.',
    'Rows across sources, subsets, files or versions can overlap and are not summed as unique examples.',
    'Byte size and mtime guard against changes but do not prove source file integrity; source hash verification remains needed.',
    'Other file formats, newer files, and raw task conversion are outside this catalog.']}
  atomic(OUT/'manifest.json',result);atomic(OUT/'status.json',result)
  print('COMPLETE',json.dumps({'files':len(paths),'counts':dict(counts)}),flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted',error=str(exc),traceback=traceback.format_exc())
  atomic(OUT/'status.json',state);raise


if __name__=='__main__':main()

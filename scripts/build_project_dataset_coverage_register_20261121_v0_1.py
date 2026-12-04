#!/usr/bin/env python3
"""Register processing coverage for every file in the existing cloud inventory.

The source inventory is a time-stamped metadata snapshot, not a fresh scan. A
file registration is not equivalent to reading or semantically reviewing it.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AUDITS=ROOT/'outputs/data_audits'
INVENTORY=AUDITS/'all_project_data_inventory_20261121_v0_1/inventory.json'
INDEX=AUDITS/'full_candidate_row_index_20261121_v0_2/manifest.json'
OUT=AUDITS/'project_dataset_coverage_register_20261121_v0_1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 if OUT.exists():raise FileExistsError(OUT)
 inv=json.loads(INVENTORY.read_text(encoding='utf8'))
 idx=json.loads(INDEX.read_text(encoding='utf8'))
 indexed={x['path']:x['pool'] for x in idx['sources']}
 if len(indexed)!=len(idx['sources']):raise ValueError('duplicate source paths in index')
 groups=defaultdict(Counter);totals=Counter();records=[]
 for f in inv['file_metadata']:
  path=f['path'];parts=path.split('/')
  if len(parts)<2 or parts[0]!='data':raise ValueError('unexpected inventory path: '+path)
  section=parts[1];family=parts[2] if len(parts)>2 else '[root]'
  lower=path.lower();name=parts[-1].lower()
  if path in indexed:
   state='candidate_rows_indexed_semantics_not_approved'
  elif section=='raw':
   state='raw_source_snapshot_file_not_processed_in_current_row_index'
  elif 'final_test' in lower or 'holdout' in lower or 'protected' in lower:
   state='heldout_or_protected_file_not_opened_by_current_row_index'
  elif 'quarantine' in lower:
   state='quarantine_or_exclusion_file_not_processed_in_current_row_index'
  elif name.endswith(('.jsonl','.jsonl.gz','.parquet','.csv','.tsv','.arrow','.tar.gz','.zip')):
   state='other_dataset_or_view_not_processed_in_current_row_index'
  else:
   state='metadata_or_other_file_not_row_processed'
  row={'path':path,'bytes':f['bytes'],'mtime_ns':f['mtime_ns'],'symlink':f['symlink'],
       'section':section,'dataset_family_or_source':family,'processing_coverage':state,
       'row_index_pool':indexed.get(path),
       'semantic_status':'not_inferred_from_file_registration',
       'inventory_timestamp_utc':inv['created_utc']}
  records.append(row);groups[(section,family)][state]+=1;totals[state]+=1
 if len(records)!=inv['files']:raise ValueError('inventory metadata file count mismatch')
 OUT.mkdir(parents=True,exist_ok=False)
 p=OUT/'files.jsonl'
 p.write_text(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in records),encoding='utf8',newline='\n')
 report={'status':'coverage_registered_not_all_sources_semantically_processed',
  'created_utc':datetime.now(timezone.utc).isoformat(),
  'inventory_created_utc':inv['created_utc'],'inventory_source_sha256':sha(INVENTORY),
  'candidate_index_manifest_sha256':sha(INDEX),'files':len(records),
  'file_coverage_counts':dict(totals),
  'by_source_or_family':[{'section':k[0],'dataset_family_or_source':k[1],
                          'files':sum(c.values()),'coverage':dict(c)} for k,c in sorted(groups.items())],
  'files_index_sha256':sha(p),'script_sha256':sha(Path(__file__)),
  'limitations':['Cloud snapshot only; later additions or deletions are not covered.',
   'A file count is not a sample count; raw sources, derived views and old versions overlap.',
   'The row index covers only explicitly listed candidate train/development files.',
   'The path classifier is a navigation aid and does not prove split, license, rights or semantic correctness.',
   'Protected files remain separate and are not approved as independent tests.']}
 (OUT/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'files':len(records),'file_coverage_counts':dict(totals)},ensure_ascii=False))


if __name__=='__main__':main()

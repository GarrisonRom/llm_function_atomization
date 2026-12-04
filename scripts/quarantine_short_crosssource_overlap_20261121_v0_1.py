#!/usr/bin/env python3
"""Mark groups involved in 32-char overlap leads pending review.

The output is an additive overlay, not a modification of source partitions.
Short literal overlaps may be ordinary phrases and are not duplicate labels.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SCREEN=ROOT/'outputs/data_audits/crosssource_protected_input_screen_20261121_v0_2'
RP=ROOT/'outputs/data_audits/real_process_calibration_partition_20261120_v0_1'
WIKI=ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
MW=ROOT/'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/short_crosssource_overlap_triage_20261121_v0_1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def main():
 if DEST.exists():raise FileExistsError(DEST)
 sm=json.loads((SCREEN/'manifest.json').read_text(encoding='utf8'))
 leads=SCREEN/'group_pair_overlap_leads.jsonl.gz'
 if sha(leads)!=sm['output_sha256'] or sm['algorithm']['window_characters']!=32:
  raise ValueError('screen checksum or parameters mismatch')
 rp=json.loads((RP/'manifest.json').read_text(encoding='utf8'))
 wiki=json.loads((WIKI/'manifest.json').read_text(encoding='utf8'))
 mw=json.loads((MW/'manifest.json').read_text(encoding='utf8'))
 files={RP/'protected_reviewer_a_empty_index.jsonl.gz':rp['files']['protected_reviewer_a_empty_index.jsonl.gz'],
        WIKI/'protected_before_only.jsonl.gz':wiki['files']['protected_before_only.jsonl.gz'],
        MW/'protected_index.jsonl.gz':mw['files_sha256']['protected_index.jsonl.gz']}
 for f,h in files.items():
  if sha(f)!=h:raise ValueError('source checksum mismatch: '+str(f))
 groups=defaultdict(set);pairs=0
 for r in read(leads):
  groups[r['left_dataset']].add(r['left_group'])
  groups[r['right_dataset']].add(r['right_group']);pairs+=1
 if set(groups)-{'ragtruth','hh','coedit','wikiedits','multiwoz'}:raise ValueError('unexpected dataset')
 result=[];found=defaultdict(set)
 def mark(dataset,group,sid):
  if group not in groups[dataset]:return
  found[dataset].add(group)
  result.append({'dataset':dataset,'source_group':group,'sample_id':sid,
                 'status':'triage_pending_exclude_from_final_until_resolved',
                 'reason':'cross_dataset_32_character_literal_overlap_lead'})
 for r in read(RP/'protected_reviewer_a_empty_index.jsonl.gz'):
  dataset={'judge':'ragtruth','choose':'hh','change':'coedit'}[r['candidate_operation']]
  mark(dataset,r['source_group_sha256'],r['sample_id'])
 for r in read(WIKI/'protected_before_only.jsonl.gz'):
  mark('wikiedits',r['page_group'],r['sample_id'])
 for r in read(MW/'protected_index.jsonl.gz'):
  mark('multiwoz',r['dialogue_id'],r['dialogue_id'])
 expected={k:v for k,v in groups.items() if v}
 if {k:v for k,v in found.items() if v}!=expected:raise ValueError('some lead groups absent from protected inputs')
 result.sort(key=lambda r:(r['dataset'],r['source_group'],r['sample_id']))
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in result)
 m={'created_utc':datetime.now(timezone.utc).isoformat(),
    'status':'additive_triage_overlay_not_a_final_partition',
    'pair_leads':pairs,'source_groups':{k:len(v) for k,v in groups.items()},
    'records_by_dataset':dict(Counter(r['dataset'] for r in result)),
    'source_screen_manifest_sha256':sha(SCREEN/'manifest.json'),
    'source_indices_sha256':{str(p.relative_to(ROOT)):h for p,h in files.items()},
    'script_sha256':sha(Path(__file__)),'overlay_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
    'limitations':['A 32-character match is a weak lead and often may be common wording.',
      'No semantic confirmation of duplicate or leakage was performed.',
      'Consumers must explicitly combine this and all previous quarantine overlays.',
      'Other unflagged records are not proven independent.',
      'Existing source files and partitions are unchanged.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'triage_ids.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'pair_leads':pairs,'source_groups':m['source_groups'],
                   'records_by_dataset':m['records_by_dataset']},ensure_ascii=False))
if __name__=='__main__':main()

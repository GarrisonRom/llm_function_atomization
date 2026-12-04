#!/usr/bin/env python3
"""Select ten training-side ANLI lexical leads for direct reading.

Two per cue kind, with distinct recorded groups and a size limit; the result
is a non-proportionate check of example cases, not a population estimate.
"""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'outputs/data_audits/anli_rationale_leads_20261121_v0_1'
INDEX=ROOT/'outputs/data_audits/full_candidate_row_index_20261121_v0_2/manifest.json'
OUT=ROOT/'outputs/data_audits/anli_rationale_direct_review_20261121_v0_1'
SEED='anli-rationale-lead-direct-review-20261121-v1'
CUES=('nothing_about','no_evidence','not_stated','cannot_infer','uncertain_word')


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def main():
 if OUT.exists():raise FileExistsError(OUT)
 m=json.loads((AUDIT/'manifest.json').read_text(encoding='utf8'))
 if sha(AUDIT/'leads.jsonl.gz')!=m['leads_sha256']:raise ValueError('lead checksum mismatch')
 leads=[]
 with gzip.open(AUDIT/'leads.jsonl.gz','rt',encoding='utf8') as f:
  for line in f:
   r=json.loads(line)
   if r['pool']=='master_v0.9.1':leads.append(r)
 idx=json.loads(INDEX.read_text(encoding='utf8'))
 src=next(x for x in idx['sources'] if x['pool']=='master_v0.9.1');path=ROOT/src['path']
 if sha(path)!=src['sha256']:raise ValueError('source checksum mismatch')
 byline={x['source_line']:x for x in leads};rows=[]
 with path.open(encoding='utf8') as f:
  for lineno,line in enumerate(f,1):
   if lineno not in byline:continue
   original=json.loads(line);lead=byline[lineno]
   if original.get('sample_id')!=lead['sample_id']:raise ValueError('source identity mismatch')
   if len(json.dumps(original,ensure_ascii=False))<=4500:rows.append((lead,original))
 if len(byline)!=len(leads):raise ValueError('duplicate lead lines')
 selected=[];seen_ids=set();seen_groups=set()
 for cue in CUES:
  choices=sorted((x for x in rows if cue in {z['kind'] for z in x[0]['matched_cues']}),
   key=lambda x:(hashlib.sha256((SEED+'|'+cue+'|'+x[0]['sample_id']).encode()).hexdigest(),x[0]['sample_id']))
  chosen=0
  for lead,original in choices:
   groups=set(original.get('group_keys') or [])
   if lead['sample_id'] in seen_ids or not groups or groups&seen_groups:continue
   selected.append({'selection_cue':cue,'lead':lead,'original_record':original})
   seen_ids.add(lead['sample_id']);seen_groups.update(groups);chosen+=1
   if chosen==2:break
  if chosen!=2:raise ValueError('not enough distinct candidates for '+cue)
 OUT.mkdir(parents=True);out=OUT/'selected_records.jsonl'
 out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected),encoding='utf8')
 report={'status':'selected_for_direct_review_not_yet_reviewed','created_utc':datetime.now(timezone.utc).isoformat(),
  'selected':len(selected),'seed':SEED,'cue_quota':2,'max_serialized_characters':4500,
  'source_sha256':sha(path),'lead_sha256':sha(AUDIT/'leads.jsonl.gz'),
  'selection_sha256':sha(out),'script_sha256':sha(Path(__file__)),
  'limitations':['Two per cue after size and group restrictions is not a proportionate sample.',
   'Lexical leads are not errors; original ANLI labels and rationales can themselves be noisy.',
   'Only candidate training records were selected; no protected test data were opened.']}
 (OUT/'selection_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'selected':len(selected),'cue_quota':2}))


if __name__=='__main__':main()

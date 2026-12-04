#!/usr/bin/env python3
"""Preserve v0.1; split one compound claim into separately cited checks."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/data_audits/assistant_direct_judge_claims_20261121_v0_1'
SRC=ROOT/'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST=ROOT/'outputs/data_audits/assistant_direct_judge_claims_20261121_v0_2'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 old_m=json.loads((OLD/'manifest.json').read_text(encoding='utf8'))
 if sha(OLD/'reviews.jsonl')!=old_m['reviews_sha256'] or sha(SRC)!=old_m['source_sha256']:
  raise ValueError('old artifact checksum mismatch')
 rows=[json.loads(x) for x in (OLD/'reviews.jsonl').read_text(encoding='utf8').splitlines()]
 src=json.loads(SRC.read_text(encoding='utf8'))['judge_existing_group_responses']
 source={r['sample_id']:r for r in src}
 corrected=[]
 for r in rows:
  if r['sample_id']!='ragtruth_train:c14ae31ff459:6662':continue
  found=[x for x in r['claim_checks'] if x['response_quote']=='outdoor seating and takeout options']
  if len(found)!=1:raise ValueError('old compound claim mismatch')
  r['claim_checks'].remove(found[0])
  for claim,quote,reason in [
   ('outdoor seating',"'OutdoorSeating': True",'户外座位字段为 True。'),
   ('takeout options',"'RestaurantsTakeOut': True",'外带字段为 True。'),
  ]:
   if claim not in source[r['sample_id']]['response_to_assess'] or quote not in source[r['sample_id']]['source_context']:
    raise ValueError('corrected evidence quote missing')
   r['claim_checks'].append({'response_quote':claim,'relation_to_supplied_material':'supported',
                            'source_quote':quote,'explanation':reason,'quote_presence_checked':True,
                            'absence_claim_cannot_be_proved_by_a_quote':False})
  r['correction']='v0.1 将两个主张合并，仅引用户外座位字段；本版将外带与户外座位分别引用其各自字段。'
  corrected.append(r['sample_id'])
 if len(corrected)!=1:raise ValueError('expected exactly one corrected record')
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
 counts=Counter(c['relation_to_supplied_material'] for r in rows for c in r['claim_checks'])
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'single_assistant_partial_calibration_review',
    'parent_manifest_sha256':sha(OLD/'manifest.json'),'parent_reviews_sha256':sha(OLD/'reviews.jsonl'),
    'source_sha256':sha(SRC),'script_sha256':sha(Path(__file__)),'records':len(rows),
    'corrected_sample_ids':corrected,'selected_claim_checks':dict(counts),
    'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
    'limitations':old_m['limitations']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(rows),'selected_claim_checks':dict(counts),'corrected':corrected},ensure_ascii=False))
if __name__=='__main__':main()

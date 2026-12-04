#!/usr/bin/env python3
"""Add a missing source anchor to one previously recorded full review."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'outputs/data_audits/assistant_complete_judge_calibration_20261121_v0_1'
SRC=ROOT/'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST=ROOT/'outputs/data_audits/assistant_complete_judge_calibration_20261121_v0_2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 parent=json.loads((OLD/'manifest.json').read_text(encoding='utf8'))
 if sha(OLD/'reviews.jsonl')!=parent['reviews_sha256'] or sha(SRC)!=parent['source_sha256']:
  raise ValueError('source checksum mismatch')
 rows=[json.loads(x) for x in (OLD/'reviews.jsonl').read_text(encoding='utf8').splitlines()]
 sources=json.loads(SRC.read_text(encoding='utf8'))['judge_existing_group_responses']
 changed=[];quote='You can start lavender from hardwood or softwood cuttings'
 for r in rows:
  if not r['sample_id'].endswith(':14785'):continue
  source=next(x for x in sources if x['sample_id']==r['sample_id'])
  if quote not in source['source_context']:raise ValueError('new anchor not in source')
  item=next(x for x in r['claims'] if x['claim_quote'].startswith('use either hardwood or softwood cuttings'))
  item['source_quotes'].insert(0,quote)
  r['correction']='v0.1 只引用了选择条件，本版补充了硬枝和软枝两种扦插材料的来源原句。'
  changed.append(r['sample_id'])
 if len(changed)!=1:raise ValueError('expected one correction')
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'single_assistant_calibration_review',
    'parent_manifest_sha256':sha(OLD/'manifest.json'),'parent_reviews_sha256':sha(OLD/'reviews.jsonl'),
    'script_sha256':sha(Path(__file__)),'source_sha256':sha(SRC),'records':len(rows),
    'claim_counts':parent['claim_counts'],'corrected_sample_ids':changed,
    'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),'limitations':parent['limitations']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(rows),'corrected':changed},ensure_ascii=False))
if __name__=='__main__':main()

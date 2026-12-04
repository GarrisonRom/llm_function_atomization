#!/usr/bin/env python3
"""Correct one source-dialogue claim in a new draft; retain v0.1."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'data/processed/natural_function_holdout/multiwoz_multistep_calibration_20261121_v0_1'
DEST=ROOT/'data/processed/natural_function_holdout/multiwoz_multistep_calibration_20261121_v0_2'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 m=json.loads((OLD/'manifest.json').read_text(encoding='utf8'))
 for name,key in [('requests.jsonl','requests_sha256'),('provisional_contracts.jsonl','contracts_sha256')]:
  if sha(OLD/name)!=m[key]:raise ValueError('old version checksum mismatch: '+name)
 requests=(OLD/'requests.jsonl').read_bytes()
 contracts=[json.loads(x) for x in (OLD/'provisional_contracts.jsonl').read_text(encoding='utf8').splitlines()]
 changed=[]
 for row in contracts:
  if row['sample_id']!='mwz2_judge_booking_change_02':continue
  items=[x for x in row['required_items'] if x['item']=='4']
  if len(items)!=1 or items[0]['relation']!='insufficient':raise ValueError('unexpected old contract')
  items[0]['relation']='conflicts_with_dialogue'
  items[0]['reason']='完整可见对话中，系统成功回复没有重述人数；“系统明确复述了三人”这一关于对话内容的主张与对话不符。实际预订人数仍未核验。'
  row['correction']='v0.1 把是否明确复述误标为信息不足；可见对话已足以判定未复述，但不足以判定实际人数。'
  changed.append(row['sample_id'])
 if len(changed)!=1:raise ValueError('expected one corrected contract')
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in contracts).encode('utf8')
 result={'created_utc':datetime.now(timezone.utc).isoformat(),
  'status':'corrected_calibration_drafts_not_training_or_frozen_test',
  'reviewer':'same_assistant_as_task_author_not_independent',
  'parent_manifest_sha256':sha(OLD/'manifest.json'),'parent_contracts_sha256':sha(OLD/'provisional_contracts.jsonl'),
  'script_sha256':sha(Path(__file__)),'requests_sha256':hashlib.sha256(requests).hexdigest(),
  'contracts_sha256':hashlib.sha256(body).hexdigest(),'changed_sample_ids':changed,
  'tasks':m['tasks'],'by_operation':m['by_operation'],
  'limitations':m['limitations']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'requests.jsonl').write_bytes(requests)
 (DEST/'provisional_contracts.jsonl').write_bytes(body)
 (DEST/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'corrected':changed,'tasks':result['tasks']},ensure_ascii=False))
if __name__=='__main__':main()

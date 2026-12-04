#!/usr/bin/env python3
"""Record direct review of remaining sampled synthetic numeric Judge items."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,re,runpy,tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_remaining_synthetic_judge_20261122_v0_1'
CLAIM=re.compile(r'Candidate ([A-Za-z0-9]+) has ([A-Za-z0-9_]+) equal to (-?\d+)\.')

# Manually inspected label sequences; S=supported, C=contradicted.
PATTERNS={1:'SCSC',2:'SCSC',3:'SCSC',4:'CSCS',5:'SCSC',7:'SCSC',10:'SCSC',11:'CSCS',
27:'SCSC',29:'SCSC',32:'CSCS',33:'CSCS',34:'CSCS',35:'CSCS',39:'CSCS',41:'SCSC',
45:'SCSC',47:'CSCS',51:'SCSC',53:'CSCS',56:'CSCS',62:'CSCS',69:'SCSC',72:'CSCS',
73:'SCSC',76:'CSCS',78:'CSCS',79:'SCSC',83:'CSCS',86:'CSCS',90:'CSCS',91:'SCSC',
95:'CSCS',97:'SCSC',100:'SCSC',112:'SCSC',113:'SCSC'}
DUPLICATES={62:('s1','s3'),90:('s2','s4')}


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 samples={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 prev=('random_master_round2_direct_review_20261121_v0_1','ai_semantic_review_round2_20261122_v0_1',
 'ai_semantic_review_vitaminc_20261122_v0_1','ai_semantic_review_code_20261122_v0_1',
 'ai_semantic_review_produce_20261122_v0_1','ai_semantic_review_squad_20261122_v0_1',
 'ai_semantic_review_choice_20261122_v0_1','ai_semantic_review_multilingual_choice_20261122_v0_1',
 'ai_semantic_review_round2_remaining_20261122_v0_1','ai_semantic_review_prior_mechanical_20261122_v0_1',
 'ai_semantic_review_prior_redaction_20261122_v0_1','ai_semantic_review_round2_synthetic_code_20261122_v0_1',
 'ai_semantic_review_multilingual_redaction_20261122_v0_1','ai_semantic_review_missing_values_20261122_v0_1')
 prior={r['round2_review_item'] for n in prev for r in map(json.loads,(ROOT/'outputs/data_audits'/n/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
 rows=[];holds=[]
 for item,pattern in PATTERNS.items():
  if item in prior:raise ValueError(f'already reviewed {item}')
  r=samples[item];z=r['record'];x=z['input'];ref=z['reference']
  assert z['function_id']=='itemized_response_check_synthetic' and len(x['candidate_response'])==4
  cs={v['id']:v for v in x['case']['candidates']};rs={v['item_id']:v for v in ref['items']};details=[]
  for i,claim in enumerate(x['candidate_response']):
   m=CLAIM.fullmatch(claim['text']);assert m,item
   cand,field,raw=m.groups();claimed=int(raw);actual=cs[cand][field];assert actual is not None,item
   label='supported' if pattern[i]=='S' else 'contradicted'
   assert (claimed==actual)==(label=='supported'),item
   answer=rs[claim['item_id']]
   assert answer['label']==label and answer['evidence']=={'candidate_id':cand,'field':field,'observed':actual},item
   assert answer['explanation']==f'The table reports {cand}.{field} as {actual}; the claim states {claimed}.',item
   details.append({'claim_id':claim['item_id'],'candidate_id':cand,'field':field,'claim_value':claimed,'table_value':actual,'label':label})
  texts={v['item_id']:v['text'] for v in x['candidate_response']}
  if item in DUPLICATES:
   a,b=DUPLICATES[item];assert texts[a]==texts[b]
   status='issue';finding=f'四项数值标签与表一致，但 {a} 与 {b} 的主张完全重复，不能当作两个不同核对点。'
  else:
   assert len(set(texts.values()))==len(texts),item
   status='conditional_consistent';finding='逐项检查主张数值、表格值、参考标签和解释，在该合成规则下相符。'
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],
   'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
   'sample_id':r['sample_id'],'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':status,'review_scope':'四项数值主张、引用和理由',
   'finding':finding,'itemized_evidence':details,'task_limit':'合成数值查表不代表真实复杂判断；已观察到标签交替等模板风险。'},
   'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
   'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
  if status!='conditional_consistent':holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.judge_ai_',dir=OUT.parent) as tmp:
  stage=Path(tmp);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
   'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
   'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(r['review']['status'] for r in rows)),
   'outputs':{p:BASE['digest'](stage/p) for p in ('reviews.jsonl','semantic_hold_keys.jsonl')},
   'limits':['Single AI reviewer; no independent adjudication.', 'Synthetic numeric lookup tasks are narrow.',
             'Rights, privacy and split isolation unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'reviews':len(rows),'holds':len(holds),'counts':m['counts_by_status']},ensure_ascii=False))


if __name__=='__main__':main()

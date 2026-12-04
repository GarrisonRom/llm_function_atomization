#!/usr/bin/env python3
"""Record direct review of remaining sampled synthetic choice cases."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,runpy,tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_remaining_synthetic_choose_20261122_v0_1'

# Manual inspection: candidate statuses in input order (E eligible, I ineligible)
# and the selection, where None means no candidate satisfies the conditions.
MANUAL={8:('IIII',None),9:('EIE','C'),12:('EIE','A'),14:('IEI','B'),15:('IIIIII',None),
17:('IIIIII',None),18:('III',None),19:('EII','A'),20:('IEIIEI','E'),23:('IIIIIE','F'),
25:('EII','A'),38:('IIEII','C'),40:('EEI','B'),42:('IEII','B'),43:('IEIIIE','B'),
44:('IIIIII',None),48:('IEIEI','B'),50:('IEI','B'),52:('IIIE','D'),55:('IEI','B'),
58:('III',None),59:('IIIIII',None),60:('IIII',None),61:('IEIII','B'),63:('IIEE','D'),
64:('III',None),67:('IEI','B'),71:('IEIEII','B'),74:('IEE','C'),77:('IIEEI','D'),
80:('IEI','B'),87:('EIIIEI','A'),89:('IIEEI','C'),93:('IIIII',None),94:('EII','A'),
96:('IIIEE','D'),102:('IIIIEI','E'),103:('IIIIIE','F'),104:('EIIE','A'),105:('IIIIEI','E'),
106:('IIIII',None),107:('IIII',None),109:('IIIIII',None)}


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
 'ai_semantic_review_multilingual_redaction_20261122_v0_1','ai_semantic_review_missing_values_20261122_v0_1',
 'ai_semantic_review_remaining_synthetic_judge_20261122_v0_1')
 prior={r['round2_review_item'] for n in prev for r in map(json.loads,(ROOT/'outputs/data_audits'/n/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
 rows=[]
 for item,(manual,decision) in MANUAL.items():
  if item in prior:raise ValueError(f'already reviewed {item}')
  r=samples[item];z=r['record'];case=z['input']['case'];ref=z['reference'];fs=case['fields'];lim=case['limits']
  assert z['function_id']=='multi_constraint_choice_or_abstain'
  specs=[(fs['cost'],'<=',lim['maximum_cost']),(fs['minimum'],'>=',lim['minimum_requirement']),(fs['maximum'],'<=',lim['maximum_requirement'])]
  assessments={v['candidate_id']:v for v in ref['candidate_assessments']};details=[];eligible=[]
  assert len(manual)==len(case['candidates'])
  for index,candidate in enumerate(case['candidates']):
   checks=[]
   for field,op,bound in specs:
    val=candidate[field];assert val is not None,item
    checks.append({'field':field,'observed':val,'operator':op,'limit':bound,'passes':val<=bound if op=='<=' else val>=bound})
   status='eligible' if all(q['passes'] for q in checks) else 'ineligible'
   assert manual[index]=={'ineligible':'I','eligible':'E'}[status],item
   assert assessments[candidate['id']]['status']==status and assessments[candidate['id']]['checks']==checks,item
   if status=='eligible':eligible.append((candidate[fs['cost']],candidate['id']))
   details.append({'candidate_id':candidate['id'],'status':status,'checks':checks})
  assert decision==(min(eligible)[1] if eligible else None),item
  assert ref['decision']==decision and ref['abstain']==(decision is None),item
  assert ref['reason']==('lowest_cost_eligible_then_id' if eligible else 'no_eligible_candidate'),item
  finding=('符合限制的候选及成本为 '+', '.join(f'{cid}:{cost}' for cost,cid in eligible)+'；按最低成本与 ID 规则选择 '+decision+'。') if eligible else '各候选至少违反一项约束，依指令无合格候选时弃答。'
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],
   'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
   'sample_id':r['sample_id'],'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':'conditional_consistent','review_scope':'各候选三项约束、成本取舍及弃答',
   'finding':finding,'itemized_evidence':details,'task_limit':'合成数值约束表，不能代表真实复杂方案取舍。'},
   'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
   'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.choose_ai_',dir=OUT.parent) as tmp:
  stage=Path(tmp);BASE['write_jsonl'](stage/'reviews.jsonl',rows)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
   'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
   'review_count':len(rows),'counts_by_status':dict(Counter(r['review']['status'] for r in rows)),
   'reviews_sha256':BASE['digest'](stage/'reviews.jsonl'),
   'limits':['Single AI reviewer; no independent adjudication.', 'Synthetic numeric choices are narrow tasks.',
             'Rights, privacy and split isolation unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'reviews':len(rows),'counts':m['counts_by_status']},ensure_ascii=False))


if __name__=='__main__':main()

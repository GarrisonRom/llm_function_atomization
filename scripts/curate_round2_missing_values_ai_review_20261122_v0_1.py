#!/usr/bin/env python3
"""Direct AI review of sampled table cases with missing values."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json, runpy, tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_missing_values_20261122_v0_1'

# Each tuple: claim ID, candidate, field, stated number, observed value, label.
JUDGE={
13: [('s1','C','rental_cost',161,158,'contradicted'),('s2','C','rental_cost',158,158,'supported'),('s3','C','seat_count',40,None,'insufficient_information'),('s4','B','seat_count',61,61,'supported')],
22: [('s1','A','capacity_units',67,70,'contradicted'),('s2','A','turnaround_hours',83,83,'supported'),('s3','E','turnaround_hours',104,None,'insufficient_information'),('s4','A','turnaround_hours',83,83,'supported')],
46: [('s1','A','rental_cost',226,227,'contradicted'),('s2','B','fuel_liters',47,47,'supported'),('s3','C','rental_cost',96,None,'insufficient_information'),('s4','A','seat_count',77,77,'supported')],
82: [('s1','F','daily_cost',150,153,'contradicted'),('s2','D','turnaround_hours',107,None,'insufficient_information'),('s3','C','daily_cost',225,222,'contradicted'),('s4','A','capacity_units',72,72,'supported')],
92: [('s1','B','monthly_cost',104,101,'contradicted'),('s2','B','latency_ms',71,None,'insufficient_information'),('s3','D','memory_gb',28,27,'contradicted'),('s4','F','latency_ms',68,68,'supported')],
108:[('s1','B','fuel_liters',4,None,'insufficient_information'),('s2','A','fuel_liters',74,74,'supported'),('s3','A','seat_count',60,61,'contradicted'),('s4','B','fuel_liters',3,None,'insufficient_information')],
115:[('s1','A','pages_per_minute',24,27,'contradicted'),('s2','A','delivery_days',8,None,'insufficient_information'),('s3','C','job_cost',246,245,'contradicted'),('s4','A','job_cost',193,193,'supported')],
}

# candidate status in input order, decision, reason, direct finding
CHOOSE={
6: ('UII EII'.replace(' ',''),None,'A 速度未知，与合格的 D 同成本；若 A 合格，按字母规则还会胜出。'),
21:('IIEIU',None,'E 时长未知；按明确的保守规则须弃答。实际只追求最低成本时，合格 C 的247已低于 E 的253，这条规则比必要条件更保守。'),
24:('IUEI',None,'B 成本未知，C 合格；缺少 B 成本无法比较，按指令弃答。'),
26:('UII',None,'A 油耗未知，B 超预算且 C 油耗超限；按指令弃答。'),
49:('UII',None,'A 延迟未知，B、C 延迟均超限；按指令弃答。'),
65:('IIU',None,'C 座位数恰好等于最低值并不失败，但油耗未知；A 超预算，B 油耗超限。'),
70:('IUI',None,'B 成本未知，A、C 超预算；按指令弃答。'),
75:('UEI',None,'A 交付时间未知且成本低于合格的 B；C 速度不足，按指令弃答。'),
84:('IIUII',None,'C 成本未知，A、B、D 内存不足，E 延迟超限；按指令弃答。'),
85:('IIUIII',None,'C 成本未知，A、B、D 超预算，E 交付超时，F 速度不足；按指令弃答。'),
98:('UII',None,'A 交付时间未知，B 速度不足，C 交付超时；按指令弃答。'),
99:('IIU',None,'C 容量未知，A、B 周转时间超限；按指令弃答。'),
101:('IIU',None,'C 成本未知，A 座位不足，B 油耗超限；按指令弃答。'),
114:('IIUII',None,'C 成本未知且油耗等于上限仍算通过；A 油耗超限，B、E 超预算，D 座位不足。'),
}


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
 'ai_semantic_review_multilingual_redaction_20261122_v0_1')
 prior={r['round2_review_item'] for n in prev for r in map(json.loads,(ROOT/'outputs/data_audits'/n/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
 rows=[];holds=[]
 def add(item,status,finding,details):
  assert item not in prior and all(x['round2_review_item']!=item for x in rows)
  r=samples[item];z=r['record'];identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],
   'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],'sample_id':r['sample_id'],
   'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':status,'review_scope':'逐项证据、缺失值与题目明确选择规则',
   'finding':finding,'itemized_evidence':details,'task_limit':'合成数值表格只覆盖受规则约束的狭窄任务，不能代表真实场景。'},
   'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
   'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
  if status!='conditional_consistent':holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
 for item,claims in JUDGE.items():
  z=samples[item]['record'];x=z['input'];ref=z['reference'];cs={c['id']:c for c in x['case']['candidates']};texts={c['item_id']:c['text'] for c in x['candidate_response']};rs={c['item_id']:c for c in ref['items']};details=[]
  for cid,cand,field,claim,actual,label in claims:
   assert texts[cid]==f'Candidate {cand} has {field} equal to {claim}.' and cs[cand][field]==actual,item
   assert rs[cid]['label']==label and rs[cid]['evidence']=={'candidate_id':cand,'field':field,'observed':actual},item
   details.append({'claim_id':cid,'candidate_id':cand,'field':field,'claim_value':claim,'table_value':actual,'label':label,
                   'basis':'表中值缺失' if actual is None else ('表中值相同' if actual==claim else '表中值不同')})
  if item==22:
   assert texts['s2']==texts['s4']
   add(item,'issue','四个标签与表一致，但 s2 和 s4 是完全相同的主张，重复计入两项；需去重或替换，避免夸大有效核对项。',details)
  else:add(item,'conditional_consistent','逐项引用的值与结论符合表格；null 只表示未报告，不能判为支持或反驳。',details)
 for item,(manual,decision,finding) in CHOOSE.items():
  z=samples[item]['record'];case=z['input']['case'];ref=z['reference'];fs=case['fields'];lim=case['limits']
  specs=[(fs['cost'],'<=',lim['maximum_cost']),(fs['minimum'],'>=',lim['minimum_requirement']),(fs['maximum'],'<=',lim['maximum_requirement'])]
  assessments={v['candidate_id']:v for v in ref['candidate_assessments']};details=[]
  assert len(manual)==len(case['candidates'])
  for index,candidate in enumerate(case['candidates']):
   checks=[]
   for field,op,bound in specs:
    val=candidate[field];passed=None if val is None else (val<=bound if op=='<=' else val>=bound)
    checks.append({'field':field,'observed':val,'operator':op,'limit':bound,'passes':passed})
   status='ineligible' if False in [q['passes'] for q in checks] else ('unknown' if None in [q['passes'] for q in checks] else 'eligible')
   assert manual[index]=={'ineligible':'I','unknown':'U','eligible':'E'}[status],item
   assert assessments[candidate['id']]['status']==status and assessments[candidate['id']]['checks']==checks,item
   details.append({'candidate_id':candidate['id'],'status':status,'checks':checks})
  assert decision is None and ref['decision'] is None and ref['abstain'] and ref['reason']=='insufficient_data',item
  add(item,'conditional_consistent',finding,details)
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.missing_values_ai_',dir=OUT.parent) as tmp:
  stage=Path(tmp);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
     'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(r['review']['status'] for r in rows)),
     'outputs':{p:BASE['digest'](stage/p) for p in ('reviews.jsonl','semantic_hold_keys.jsonl')},
     'limits':['Single AI reviewer; no independent adjudication.', 'Synthetic tables are narrow tasks.',
               'Rights, privacy and split isolation unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'reviews':len(rows),'holds':len(holds),'counts':m['counts_by_status']},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Record direct comparison of a local reviewer on 20 calibration examples.

Verdicts are single-assistant observations, not gold labels or population
metrics. Quote matching checks occurrence, not semantic correctness.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/data_audits/expanded_source_direct_review_20261121_v0_1'
RUN=ROOT/'outputs/data_audits/single_issue_local_review_calibration_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/single_issue_calibration_direct_comparison_20261121_v0_1'

NOTES=[
 ('cnn_dailymail_1_0_subset_v0_7:', 'unsupported_model_concern',
  '模型称输入没有提到警员死亡，但材料明确说 later died at the hospital；它没有指出直接审核中注意到的引述归属问题。'),
 ('tydiqa_primary:primary_task/train-00002', 'unsupported_model_concern',
  '模型称目标遗漏继承安排和国事诏书，但参考长段中包含这些内容。'),
 ('tydiqa_primary:primary_task/train-00010', 'uncertain_or_incomplete',
  '模型说参考遗漏日期和其他事实，但回答是否必须包含日期尚不确定，且输出末尾被截断。'),
 ('dolly_15k:databricks-dolly-15k.jsonl:2940', 'different_or_weak_concern',
  '模型关注被遗忘的持续时间，没有讨论直接审核中 get rich quick schemes 对材料的改写；仅凭其所引片段不能定论。'),
 ('helpsteer3:preference/train:37105:choose:produce', 'unsupported_model_concern',
  '用户只是问候；模型称必须有更有意义的互动缺少依据，也没有指出输入包含目标候选的复制风险。'),
 ('v010:anli:19279e72901186969cbe4d52', 'relevant_concern_wrong_target_quote',
  '模型指出 s3 从 administrative 推出政治含义相矛盾需要更多依据，与直接意见有关；但其目标引文是输入中的待核对陈述，并非参考字段。'),
 ('vitaminc_train_subset:train.jsonl:195070', 'different_or_weak_concern',
  '模型承认 5 小于 6，称证据 span 未标注是问题；是否要求显式 span 取决于任务合同，不能说支持标签错误。'),
 ('halueval_mirror:qa/data-00000-of-00001.parquet:4943:judge:source_right', 'unsupported_model_concern',
  '回答 Ancient Greece 与材料所给起源地一致；模型把未提及后来传入罗马称为直接矛盾，证据不足。'),
 ('v010:scifact:8471c0f9f58d2d4af241292d', 'target_or_item_confusion',
  '模型把 P2 的 s2 证据误认为用于 P1 的 Foxk2 主张；两条主张各有独立材料和证据。'),
 ('helpsteer3:feedback/train:36652:judge_response1', 'target_or_item_confusion',
  '目标是对已有 Kubernetes 回答的评价，而模型引用待评回答作为目标，未识别目标中 perfect accuracy 与命令风险之间的问题。'),
 ('ultrachat:train_sft:19ab7e8133f4129f', 'different_or_weak_concern',
  '模型只引用总结句就说没有逐系统评价，但目标还列出三个系统的比较；完整性可能有不足，该解释过于笼统。'),
 ('oasst1:train:parent:222611e5-505b-40da-945d-e99c879c8038', 'target_or_item_confusion',
  '目标是选择 B 的标识，模型却把候选 B 的文字当作目标，并把候选 A 的文字当作任务输入依据来断言数量错误。'),
 ('ultrafeedback:data/train_prefs-00000-of-00001.parquet:21800', 'unsupported_model_concern',
  '在 Alison Krauss asked Brown to join her band 的通常读法中 her 指 Alison；模型断言必然指 Brown，缺乏支持。'),
 ('halueval_mirror:qa/data-00000-of-00001.parquet:4895:choose', 'target_or_item_confusion',
  '模型把输入中错误的候选 B（1500）当作目标；实际参考选择 A（1600），与给定材料一致。'),
 ('helpsteer3:preference/train:36642:choose', 'target_or_item_confusion',
  '目标是对两条韩文候选的比较，模型却把候选 1 的内容当作目标；其指控也没有指出具体矛盾。'),
 ('coedit:train.jsonl:53140', 'relevant_but_uncertain',
  '模型指出 glasses 到 lenses 可能缩窄含义，与直接意见一致；上下文不足，不能仅据此认定错误。'),
 ('coedit:train.jsonl:35886', 'same_concrete_concern',
  '模型正确指出 never lived 被改成 did not regularly live，原意范围发生变化。'),
 ('commitpackft_python:data/processed/commitpackft_python_permissive/data.jsonl:30139', 'different_or_weak_concern',
  '模型指出具体 scope 和接口需要环境证据，是可检查线索；仅凭旧文件未出现 API 定义不能证明新增代码错误。'),
 ('squad:plain_text/train-00000-of-00001.parquet:414:v010:redact', 'unsupported_model_concern',
  '目标保留 March，只把 2006 换成 [REDACTED]；模型声称删除整段 March 2006，与可见目标相反。'),
 ('helpsteer3:edit/train:10351:change', 'different_or_weak_concern',
  '模型把移除电锯解释为更适合小学生，却标为 concern；它没有检查修订后的活动是否保留“电”的必要联系。'),
]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def strings(x):
 if isinstance(x,str):yield x
 elif isinstance(x,dict):
  for y in x.values():yield from strings(y)
 elif isinstance(x,list):
  for y in x:yield from strings(y)
def section(raw,name):
 m=re.search(r'(?im)^\s*'+name+r'\s*:\s*(.*)$',raw)
 return m.group(1).strip().strip('"\'`').strip() if m else None
def anchor(quote,obj):
 if not quote or quote.upper()=='NONE':return None
 q=norm(quote)
 return any(q in norm(x) for x in strings(obj))


def main():
 if DEST.exists():raise FileExistsError(DEST)
 state=json.loads((RUN/'status.json').read_text(encoding='utf8'))
 if state['status']!='model_outputs_complete_comparison_pending' or sha(RUN/'model_leads.jsonl')!=state['model_leads_sha256']:
  raise ValueError('model run incomplete or checksum mismatch')
 selected=[json.loads(x) for x in (SOURCE/'selected_records.jsonl').read_text(encoding='utf8').splitlines() if x]
 reviews={x['sample_id']:x for x in (json.loads(y) for y in (SOURCE/'reviews.jsonl').read_text(encoding='utf8').splitlines() if y)}
 outputs=[json.loads(x) for x in (RUN/'model_leads.jsonl').read_text(encoding='utf8').splitlines() if x]
 if len(selected)!=len(outputs) or len(outputs)!=len(NOTES):raise ValueError('length mismatch')
 rows=[]
 for data,model,note in zip(selected,outputs,NOTES):
  prefix,assessment,detail=note;sid=data['sample_id']
  if not sid.startswith(prefix) or sid!=model['sample_id'] or sid not in reviews:raise ValueError('sample mismatch '+sid)
  raw=model.get('raw_model_output','');inp=data['original_record'].get('input')
  target=data['original_record'].get('target',data['original_record'].get('reference'))
  concern=section(raw,'CONCERN');iq=section(raw,'INPUT_QUOTE');tq=section(raw,'TARGET_QUOTE')
  rows.append({'sample_id':sid,'operation_as_recorded':data['stratum']['operation_or_hint'],
   'model_concern_text':concern,'model_input_quote_present_in_input':anchor(iq,inp),
   'model_target_quote_present_in_target':anchor(tq,target),
   'comparison_finding':assessment,'comparison_note':detail,
   'direct_review_finding':reviews[sid]['finding'],
   'comparison_reviewer':'current_assistant_single_direct_comparison',
   'approved_for_training':False})
 DEST.mkdir(parents=True)
 out=DEST/'comparison.jsonl';out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')
 result={'status':'single_assistant_calibration_comparison_not_population_performance',
  'created_utc':datetime.now(timezone.utc).isoformat(),'records':len(rows),
  'model_concern_text_counts':dict(Counter(x['model_concern_text'] for x in rows)),
  'comparison_finding_counts':dict(Counter(x['comparison_finding'] for x in rows)),
  'input_quote_match_counts':dict(Counter(str(x['model_input_quote_present_in_input']) for x in rows)),
  'target_quote_match_counts':dict(Counter(str(x['model_target_quote_present_in_target']) for x in rows)),
  'model_output_sha256':sha(RUN/'model_leads.jsonl'),'direct_review_sha256':sha(SOURCE/'reviews.jsonl'),
  'selection_sha256':sha(SOURCE/'selected_records.jsonl'),'comparison_sha256':sha(out),'script_sha256':sha(Path(__file__)),
  'limitations':['20 quota-selected records are not a representative sample and comparisons are not gold labels.',
   'The same assistant did the original direct reviews and this comparison.',
   'Quote occurrence uses NFKC, casefold and whitespace normalization; occurrence is not semantic support.',
   'Findings justify caution on this set, not a population accuracy estimate.',
   'No data were approved, rejected or modified; no automatic large-scale model review was launched.']}
 (DEST/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(rows),'concerns':result['model_concern_text_counts'],
  'input_quotes':result['input_quote_match_counts'],'target_quotes':result['target_quote_match_counts'],
  'comparison':result['comparison_finding_counts']},ensure_ascii=False))


if __name__=='__main__':main()

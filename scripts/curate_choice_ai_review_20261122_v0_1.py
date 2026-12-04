#!/usr/bin/env python3
"""Record AI review of selected multiple-choice training candidates."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,runpy,tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_choice_20261122_v0_1'
DATA=[
 (257,'conditional_consistent','example of a chemical reaction','nails rusting','锈蚀形成新物质；熔化、溶解与汽化在题目常见解释下为物理变化。'),
 (258,'hold','enters a denser medium','it is refracted','预期是折射，但题目未说明光学密度、入射角和界面；反射亦可能同时发生，唯一选项合同需澄清。'),
 (259,'hold','buying things with the agreement that payment would be made later','Buying materials without paying','B 的不付款可能理解为赊购，也可能理解为永不付款；材料明确允许延期付款，唯一答案有歧义。'),
 (261,'conditional_consistent','more people with dark skin are using skin-lighting products','try to make their skin whiter','材料直接说明社会偏见带来使用美白产品的结果；社会偏见是原文描述，不作为审核者的价值判断。'),
 (262,'conditional_consistent','they know little or nothing about it','they have little knowledge of it','材料明确将不反对归因于了解不足；只核对作者观点。'),
 (263,'conditional_consistent','avoid others by looking up at the floor numbers','looking up at the floor numbers','材料明确列出看楼层数字作为回避策略，C 与之匹配。'),
 (264,'conditional_consistent','Fri. 9:30 am to 5 pm','Fridays','给定时段中周五营业到 5 点，比周一至周四更长；只评价文章给出的历史时段。'),
 (265,'conditional_consistent','his friends began to call the bread "sandwich"','the friends of Lord Sandwich','依材料叙述是朋友开始用此名称；不作外部词源核查。'),
 (267,'conditional_consistent','is enjoying himself','pleasant','材料说他乐在其中，问其感受时 pleasant 比其他选项更吻合。'),
 (268,'conditional_consistent','other systems and techniques also express human thoughts and feelings','many different ways','文章主题是多种沟通方式；选项 A 最概括。'),
 (269,'issue','wanted to find a cheaper and environmentally friendly replacement','will take the place','寻找替代品或未来可能生产，不能保证环保产品必然取代全部非环保产品；其他选项也不明显成立。'),
 (278,'hold','has provided comfort to thousands','help those people who miss the dead','材料描述绘画为人带来慰藉，但未明说这一结果就是其作画目的；purpose 与结果需区分。'),
 (279,'conditional_consistent','downstairs to the basement of the shops','basement of two shops','材料说明罗马浴场位于两家商店下面的地下室，D 符合。'),
 (281,'conditional_consistent','The printer prints layer by layer','prints layer by layer','材料直接说明逐层打印。'),
 (282,'conditional_consistent',"didn't have legs",'He has no legs','材料明确写 Roybal 没有双腿；仅依原题表述回答。'),
 (283,'conditional_consistent','In the dining hall there are many tables and chairs. We have meals','the dining hall','文字已明确吃饭地点，尽管题干提到图片，回答此问题不依赖图片。'),
 (284,'conditional_consistent','made a volunteer group','volunteered for a campaign','材料说 11 名学生组织志愿团体倡导光盘行动。'),
 (285,'issue','the fresh water is still enough for us',"we haven't had enough fresh water",'材料说目前淡水仍足够、以后可能短缺；参考 B 用现在完成时称已不够，与材料时间范围冲突。'),
 (287,'conditional_consistent','Oolong tea from Taiwan or Fujian is very expensive','Oolong tea is very expensive','参考 D 与给定段落一致；不外推所有乌龙茶实际价格。'),
 (288,'conditional_consistent','in the garden for half an hour','Half an hour','材料直接给出半小时。'),
 (289,'conditional_consistent','including whales, seals and penguins','Three','按题目指列出的野生动物种类，分别为鲸、海豹、企鹅共三类。'),
 (290,'hold','something worthwhile','aluminium','题干只说有用、有价值且非建筑用途，缺少明确采矿对象；选项 roxys 也损坏，无法判断唯一答案。'),
 (291,'conditional_consistent','Recycling happens','old Pepsi bottles are turned into t-shirts','把旧瓶加工成 T 恤是材料再利用的例子，其余选项未描述回收。'),
]


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 samples={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 files=[BASE['PRIOR']]+[ROOT/'outputs/data_audits'/n/'reviews.jsonl' for n in ('ai_semantic_review_round2_20261122_v0_1','ai_semantic_review_vitaminc_20261122_v0_1','ai_semantic_review_code_20261122_v0_1','ai_semantic_review_produce_20261122_v0_1','ai_semantic_review_squad_20261122_v0_1')]
 previous={r['round2_review_item'] for p in files for r in map(json.loads,p.read_text(encoding='utf-8').splitlines())}
 if len(DATA)!=len({x[0] for x in DATA}):raise ValueError('duplicate item')
 rows=[];holds=[]
 for item,status,quote,candidate_quote,finding in DATA:
  r=samples[item];z=r['record'];inp=z['input'];answer=z['reference']['answer_id']
  if item in previous or z['function_id']!='multiple_choice':raise ValueError(f'wrong item {item}')
  if quote not in inp['question'] or not any(c['id']==answer and candidate_quote in c['text'] for c in inp['candidates']):raise ValueError(f'anchor missing {item}')
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],'source_sha256':r['source_sha256'],
            'source_line_1based':r['source_line_one_based'],'sample_id':r['sample_id'],
            'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':status,'review_scope':'题意、材料、选项和多解可能',
               'finding':finding,'anchors':[{'pointer':'/input/question','quote':quote},
                                            {'pointer':'/input/candidates','quote':candidate_quote}],
               'original_answer_id':answer,'recommended_action':'核对备选答案、题目歧义和依据；本类考试式选择仅作为功能辅助'},
               'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
               'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
  if status!='conditional_consistent':holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.choice_review_',dir=OUT.parent) as d:
  stage=Path(d);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
     'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(x['review']['status'] for x in rows)),
     'outputs':{x:BASE['digest'](stage/x) for x in ('reviews.jsonl','semantic_hold_keys.jsonl')},
     'limits':['One AI reviewer; no independent cross-check.',
               'Reading comprehension is checked against the given article, not external truth.',
               'These multiple-choice questions do not by themselves cover realistic choice or tradeoffs.',
               'Rights, privacy, and split isolation are unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'review_count':len(rows),'hold_count':len(holds),'counts_by_status':m['counts_by_status']},ensure_ascii=False))

if __name__=='__main__':main()

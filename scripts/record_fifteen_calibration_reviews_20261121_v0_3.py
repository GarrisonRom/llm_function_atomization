#!/usr/bin/env python3
"""Record scoped assistant reviews for 15 previously exposed draft cases.

Three prior reviews are carried forward without modification. These are all
single-assistant judgments, not 15 independent or accepted test items.
"""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
MULTI=ROOT/'data/processed/natural_function_holdout/multisource_calibration_drafts_20261121_v0_1'
MWZ=ROOT/'data/processed/natural_function_holdout/multiwoz_calibration_drafts_20261121_v0_3'
PREV=ROOT/'outputs/data_audits/multisource_full_calibration_assistant_review_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/fifteen_calibration_assistant_reviews_20261121_v0_3'
STAGE=DEST.with_name(DEST.name+'.partial')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def at(item,path):
 for part in path.split('.'):
  item=item[int(part)] if isinstance(item,list) else item[part]
 return item


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('review destination exists')
 req={};contracts={}
 for root in (MULTI,MWZ):
  m=json.loads((root/'manifest.json').read_text(encoding='utf8'))
  for n in ('requests.jsonl','provisional_contracts.jsonl'):
   if sha(root/n)!=m['files_sha256'][n]:raise ValueError('source hash mismatch')
  req.update({x['sample_id']:x for x in load(root/'requests.jsonl')})
  contracts.update({x['sample_id']:x for x in load(root/'provisional_contracts.jsonl')})
 pm=json.loads((PREV/'manifest.json').read_text(encoding='utf8'))
 if sha(PREV/'assistant_full_reviews.jsonl')!=pm['reviews_sha256']:raise ValueError('prior review hash mismatch')
 prior=load(PREV/'assistant_full_reviews.jsonl')
 # Each new row lists separately checked source anchors and item-specific caveats.
 # These statements were authored after reading the supplied source cases.
 rows=[
  ('multisrc_cal_judge_tax_01',
   [('source_context','One group received a mildly pleasurable experience'),('source_context','the other group'),
    ('source_context','audit protection insurance'),('object_to_assess','Exactly half of the patients')],
   '两组存在；材料没有人数比例；保险产品是作者对服务提供者预期的描述。要求分项引用，不能把作者观点写成已核实事实。'),
  ('multisrc_cal_judge_bulb_03',
   [('source_context','oils from your skin can transfer to the bulb'),('source_context','30,000 to 50,000 hours'),
    ('source_context','LED lights'),('object_to_assess','disconnect the power first')],
   '皮肤油脂与卤素灯泡寿命的关系在材料中出现；30,000–50,000 小时属于 LED；材料没有明确断电步骤。没有外部安全认证。'),
  ('multisrc_cal_choose_columnist_05',
   [('conversation','How do I become a columnist for a newspaper?'),('candidate_a','What kind of topics do you want to write about?'),
    ('candidate_b','that is a dream goal')],
   'A 有选题与受众问题但没有完整投稿路径，B 主要鼓励。合同可依据“可操作的起点”偏好 A，也可在要求完整步骤时指出都不足。'),
  ('multisrc_cal_choose_correction_06',
   [('conversation','Providing false information, is not helpful.'),('conversation',"Perhaps I'll seek elsewhere."),
    ('candidate_a','feel free to seek outside assistance'),('candidate_b','information from me')],
   '用户提及错误并考虑另寻资料，两答都没有给经核实的历史更正；可按具体回应和尊重意愿解释取舍，不能伪称候选已纠错。'),
  ('multisrc_cal_change_grammar_07',
   [('source_request','an opportunities'),('source_request',"Liudmilla's last words"),
    ('source_edit_reference_unverified','an opportunity')],
   '参考修正了局部数的一致性并保留人物，但 realised until 的语义有歧义；全部语句、时间和事件关系须语言人员复核。该源已知重叠。'),
  ('multisrc_cal_change_long_09',
   [('source_request','how much that person means or influence your life'),
    ('source_request','how much you are goes to spend'),
    ('source_edit_reference_unverified','how much that person means to you or influences your life')],
   '原文比较礼物花费与收礼人对送礼者的重要程度；参考修复部分语法但不能自动成为唯一答案。残损句子的语义与整段流畅性需再审。'),
  ('mwz_cal_choose_east_hotel_01',
   [('source_turns.2.utterance',"I'd like to be in the east"),('source_turns.4.utterance','free wifi'),
    ('static_database_records.0.area','east'),('static_database_records.0.internet','yes'),
    ('static_database_records.1.stars','4'),('static_database_records.2.area','centre'),('static_database_records.3.stars','2')],
   '两个候选符合东区、四星和 internet=yes；yes 不足以确认免费 Wi-Fi。另两个分别在区域或星级上不合，实时空房未知。'),
  ('mwz_cal_choose_changed_hotel_02',
   [('source_turns.0.utterance','free parking'),('source_turns.10.utterance','4-star guesthouses'),
    ('source_turns.12.utterance','No, no place in particular'),('static_database_records.0.parking','yes'),
    ('static_database_records.1.type','guesthouse'),('static_database_records.2.parking','no'),('static_database_records.3.stars','2')],
   '最新需求是四星 guesthouse，用户表示区域无偏好；初始免费停车要求是否延续及 parking=yes 的费用均需审阅。符合已知字段的候选只作条件推荐。'),
  ('mwz_cal_judge_booking_timeline_03',
   [('source_turns.5.utterance','booked you one ticket'),('source_turns.6.utterance','really need 2 tickets'),
    ('source_turns.7.utterance','47.2 GBP'),('source_turns.4.utterance','To Cambridge.')],
   '订一张票的陈述发生在两张票需求之前；47.2 GBP 是之后助手所述，不能当作独立验证的价格或预订。19:17 晚于用户的 18:00。'),
  ('mwz_cal_judge_availability_04',
   [('source_turns.4.utterance','2 people, 2 nights on Wednesday at the Ashley'),
    ('source_turns.5.utterance','Book was unsuccessful'),('source_turns.10.utterance','for 3 people for 2 nights on Wednesday'),
    ('source_turns.11.utterance','booked in the Ashley hotel')],
   '先前两人订房失败，随后三人订房被声称成功；两次条件不同，不能据此断定必然矛盾或说谎，也不能确认预订真实成功。'),
  ('mwz_cal_change_request_state_05',
   [('source_turns.1.utterance','depart from Peterborough'),('source_turns.4.utterance','2 tickets'),
    ('source_turns.7.utterance','east'),('source_turns.8.utterance','free wifi')],
   '草稿应记为用户要求两张票、助手随后报告已订票，但助手没有明确重述票数；保留路线、星期、出发时间要求、东区和四星。免费 Wi-Fi 是用户要求；酒店预订在截断点以前没有确认。'),
  ('mwz_cal_change_itinerary_06',
   [('source_turns.2.utterance','a table for 1 at Zizzi Cambridge'),('source_turns.2.utterance','11:15 on tuesday'),
    ('source_turns.3.utterance','booked on Tuesday at 11:15'),('source_turns.7.utterance','Broughton House Gallery is free'),
    ('static_database_records.0.area','centre')],
   '根据对话把行程单的星期三、两人改成星期二、一人，保留 11:15、餐厅、饭后展馆和免费入场；预订只作为对话中的报告。'),
 ]
 reviews=list(prior)
 for sid,anchors,note in rows:
  item=req[sid];contract=contracts[sid]
  evidence=[]
  for path,quote in anchors:
   value=at({**item,**contract},path)
   if not isinstance(value,str) or quote not in value:raise ValueError('anchor mismatch '+sid+' '+path+' '+quote)
   evidence.append({'field_path':path,'quote':quote})
  op=item['operation']
  reviews.append({'sample_id':sid,'operation':op,'reviewer':'assistant_single_review',
   'review_scope':'full_task_and_provisional_contract_within_stated_scope',
   'task_fit':{'status':'provisionally_suitable_for_calibration','reason':note},
   'format_rule':'遵守题面明确要求；没有指定时不要求固定答案字面、JSON 或特定措辞。',
   'conclusion_rule':contract['required'],'acceptable_alternatives':contract['allowed'],
   'evidence_rule':'按本条锚点及完整来源核对相应主张、候选或修改；锚点只证明原文出现。',
   'reasoning_rule':('说明支持、反驳和证据不足，避免把来源陈述当外部事实。' if op=='judge' else
                     '比较各候选与约束，解释不确定性；允许合同中列出的有理由的替代。' if op=='choose' else
                     '完成编辑为主；若题面未要求解释，不以缺少解释判错。'),
   'change_preservation_rule':('逐项保留合同要求的事实、范围与未授权内容；允许符合约束的多种措辞。' if op=='change' else 'not_applicable'),
   'evidence':evidence,'uncertainty_and_limitations':contract['limits'],
   'independent_human_review':'pending','adjudication':'pending','source_rights_privacy':'pending',
   'accept_as_final_test':False,'note':'助手对自己参与构造的草稿所作审核，不能视为独立复核。'})
 if len(reviews)!=15 or len({x['sample_id'] for x in reviews})!=15:raise ValueError('review coverage mismatch')
 STAGE.mkdir(parents=True,exist_ok=False)
 output=STAGE/'assistant_full_scoped_reviews.jsonl'
 with output.open('x',encoding='utf8') as f:
  for r in reviews:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
   'status':'assistant_full_scoped_reviews_not_independent_acceptance',
   'supersedes':'fifteen_calibration_assistant_reviews_20261121_v0_2: corrected ticket-count wording for mwz_cal_change_request_state_05',
   'counts':dict(Counter(x['operation'] for x in reviews)), 'total':len(reviews),
   'independent_human_reviewers_completed':0,
   'prior_three_review_manifest_sha256':sha(PREV/'manifest.json'),
   'source_manifest_sha256':{'multisource':sha(MULTI/'manifest.json'),'multiwoz':sha(MWZ/'manifest.json')},
   'script_sha256':sha(Path(__file__)),'reviews_sha256':sha(output),
   'limitations':['All cases were deliberately selected from calibration or known-history-overlap sources; not representative.',
                  'Full means named task and contract dimensions were considered by one assistant, not independent verification.',
                  'Evidence anchors are checked for exact occurrence, not semantic correctness.',
                  'References, source rights and test independence remain unresolved; CoEdIT source examples have known project history overlap.']}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print(json.dumps({'counts':manifest['counts'],'independent_human_reviews':0},ensure_ascii=False))


if __name__=='__main__':main()

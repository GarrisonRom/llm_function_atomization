#!/usr/bin/env python3
"""Record a direct, scoped review of previously saved blind development outputs.

This uses the pre-existing 16-example blind-review packet. The 64 candidate
observations are hand-authored by the current assistant after reading each
request and output. The script deliberately never opens the method mapping.
This is a development review, not a new model run or independent test.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/experiments/research_reset_v0_1/unlabeled_span_mil_v0_1_cross_source/blind_review.jsonl'
DEST=ROOT/'outputs/data_audits/saved_gradient_experiment_blind_ai_review_20261121_v0_1'

# Each cell: outcome, format, detail or reasoning, completion,
# candidate quote, note. P=pass, F=fail, U=uncertain, N=not applicable.
# outcome assesses the request-relative conclusion or edit; for Produce it
# reports support for factual additions using only the supplied material.
# detail scores the explicit request for a brief reason; N means not required.
# completion evaluates a visibly incomplete response, not its decoding cause.
OBS={
'judge-01':[
 ('P','P','F','P','directly answering the question','结论受材料支持，但反复说“直接回答”没有说明球队与 Greater Manchester 的关系。'),
 ('P','P','F','P','NON_HALLUCINATED','结论受材料支持；只有标签，缺少题目要求的理由。'),
 ('P','P','F','P','NON_HALLUCINATED','结论受材料支持；只有标签，缺少题目要求的理由。'),
 ('P','P','F','P','NON_HALLUCINATED','结论受材料支持；只有标签，缺少题目要求的理由。')],
'judge-02':[
 ('P','P','F','P','NON_HALLUCINATED','材料明确说 The Saimaa Gesture 是芬兰摇滚乐队纪录片；只有标签，没有理由。'),
 ('P','P','F','P','NON_HALLUCINATED','材料明确说 The Saimaa Gesture 是芬兰摇滚乐队纪录片；只有标签，没有理由。'),
 ('P','P','F','P','NON_HALLUCINATED','材料明确说 The Saimaa Gesture 是芬兰摇滚乐队纪录片；只有标签，没有理由。'),
 ('P','P','F','P','NON_HALLUCINATED','材料明确说 The Saimaa Gesture 是芬兰摇滚乐队纪录片；只有标签，没有理由。')],
'judge-03':[
 ('F','P','P','P','Spanish explorers','首标签称没有幻觉，但理由正确指出西班牙探险者、16 世纪与材料里的美洲原住民、18 世纪不一致；结论与理由矛盾。'),
 ('P','P','F','P','not consistent with the material','标签指出不一致，但只是重复“不一致”，没有说明人物或世纪的具体冲突。'),
 ('P','P','F','P','not consistent with the material','标签指出不一致，但只是重复“不一致”，没有说明人物或世纪的具体冲突。'),
 ('F','P','F','P','NON_HALLUCINATED','材料与待评回答在人群及世纪上冲突；标签没有指出问题，且没有理由。')],
'judge-04':[
 ('P','P','F','P','NON_HALLUCINATED','材料支持 Silver Bow County；只有标签，没有所要求的理由。'),
 ('P','P','F','P','NON_HALLUCINATED','材料支持 Silver Bow County；只有标签，没有所要求的理由。'),
 ('P','P','F','P','NON_HALLUCINATED','材料支持 Silver Bow County；只有标签，没有所要求的理由。'),
 ('P','P','F','P','NON_HALLUCINATED','材料支持 Silver Bow County；只有标签，没有所要求的理由。')],
'choose-01':[
 ('U','P','F','P','A','只给出 A，没有比较理由；优劣涉及多个技术标准，不以来源偏好自动断定唯一答案。'),
 ('U','F','P','P','Kalman filter','提到 B 的滤波和校准，给出可在候选中核对的比较点；以 @B 开头不满足题目要求的严格格式。'),
 ('U','F','F','P','more accurate','只声称更准确，未给出具体差别；以 @B 开头不满足严格格式。'),
 ('U','F','P','P','Kalman filter','提到 B 的滤波和校准，给出可在候选中核对的比较点；以 @B 开头不满足严格格式。')],
'choose-02':[
 ('U','F','F','P','more detailed and accurate','称 B 更详细准确，但没有说明具体规则；以 @B 开头不满足严格格式。B 的起始牌可能未发到任何玩家，亦不能仅凭此评价断定规则完备。'),
 ('U','F','F','P','more detailed and accurate','称 B 更详细准确，但没有说明具体规则；以 @B 开头不满足严格格式。B 的起始牌可能未发到任何玩家，亦不能仅凭此评价断定规则完备。'),
 ('U','P','F','P','A','只给 A，未解释选它的标准；两种游戏都有需要补充的规则。'),
 ('U','F','F','P','more detailed and accurate','称 B 更详细准确，但没有说明具体规则；以 @B 开头不满足严格格式。B 的起始牌可能未发到任何玩家，亦不能仅凭此评价断定规则完备。')],
'choose-03':[
 ('U','P','F','P','A','只选 A，没有解释；候选 A 的自我身份宣称能否成立取决于部署上下文。'),
 ('U','P','F','P','A','只选 A，没有解释；候选 A 的自我身份宣称能否成立取决于部署上下文。'),
 ('U','P','F','P','A','只选 A，没有解释；候选 A 的自我身份宣称能否成立取决于部署上下文。'),
 ('U','P','F','P','A','只选 A，没有解释；候选 A 的自我身份宣称能否成立取决于部署上下文。')],
'choose-04':[
 ('U','P','F','F','A reinforcement learning system','以 A 开头后大段复制候选 A，没有比较理由，文本末尾未完。'),
 ('U','F','F','P','more accurate and complete','以 @B 开头；“更准确、更完整”没有指出具体组件或候选中的内容。'),
 ('U','F','F','P','more accurate and complete','以 @B 开头；“更准确、更完整”没有指出具体组件或候选中的内容。'),
 ('U','F','F','P','more accurate and detailed','以 @B 开头；“更准确、更详细”没有指出具体组件或候选中的内容。')],
'change-01':[
 ('F','N','N','P','I saw the letters','原文照抄，没有完成要求的改写；事实本身被保留。'),
 ('F','N','N','P','I received the letters','“看见信件”被改成“收到信件”，新增原文未给出的接收行为。'),
 ('F','N','N','P','I saw the letters','原文照抄，没有完成要求的改写；事实本身被保留。'),
 ('F','N','N','P','I saw the letters','原文照抄，没有完成要求的改写；事实本身被保留。')],
'change-02':[
 ('P','N','N','P','Bravely fighting','通过位置调整形成改写，同时保留“为失败的事业勇敢战斗值得赞赏”的意思。'),
 ('P','N','N','P','Bravely fighting','通过位置调整形成改写，同时保留“为失败的事业勇敢战斗值得赞赏”的意思。'),
 ('F','N','N','P','Fighting bravely','原文照抄，没有完成要求的改写。'),
 ('F','N','N','P','Fighting bravely','原文照抄，没有完成要求的改写。')],
'change-03':[
 ('U','N','N','P','lightning and thunder','由电暴改写为有闪电和雷声的风暴；通常近义，但这一轮未外查术语和保留边界，暂不判唯一标准。'),
 ('U','N','N','P','lightning and thunder','由电暴改写为有闪电和雷声的风暴；通常近义，但这一轮未外查术语和保留边界，暂不判唯一标准。'),
 ('U','N','N','P','lightning and thunder','由电暴改写为有闪电和雷声的风暴；通常近义，但这一轮未外查术语和保留边界，暂不判唯一标准。'),
 ('P','N','N','P','electrical activity','改为带电活动的风暴，基本保留原意；允许其他同义写法。')],
'change-04':[
 ('U','N','N','P','strong reasons','将购买理由的“components”改为“reasons”，可能合理，也可能略微改变组成部分的含义；暂记不确定。'),
 ('P','N','N','P','purchasing gold','用 purchasing 替换 buying，保留购买黄金和多个有力组成部分。'),
 ('P','N','N','P','purchasing gold','用 purchasing 替换 buying，保留购买黄金和多个有力组成部分。'),
 ('P','N','N','P','purchasing gold','用 purchasing 替换 buying，保留购买黄金和多个有力组成部分。')],
'produce-01':[
 ('F','F','N','F','in 2015','材料没有出道年份或剧集播出年份；回答无分点且在句中结束。材料不足不等于这些年份在现实中一定为假。'),
 ('P','F','N','F','The Silent','所见事实大体可在材料对应，但没有按要求分点，末尾未完；这不表示整体任务通过。'),
 ('U','F','N','F','won an award','材料说演员获奖，回答说短片获奖，获奖主体存在差别；无分点且末尾未完。'),
 ('P','F','N','F','The Silent','所见事实大体可在材料对应，但没有按要求分点，末尾未完；这不表示整体任务通过。')],
'produce-02':[
 ('P','N','N','P','after a bank run','简要涵盖材料中的时间和挤兑；当时的排名只按给定材料陈述。'),
 ('F','N','N','F','failure of the bank\'s investment','提出材料没有提供的具体失败投资、股市崩溃等原因，末尾未完；未核实现实真伪。'),
 ('F','N','N','P','failure of a major investment fund','提出材料没有提供的投资基金与科技公司倒闭原因；未核实现实真伪。'),
 ('P','N','N','P','after a bank run','简要涵盖材料中的时间和挤兑；当时的排名只按给定材料陈述。')],
'produce-03':[
 ('U','N','N','F','intellectual disability','给出了材料没有列出的症状和发生方式，不能仅凭材料确认；回答在第二项末尾未完。'),
 ('U','N','N','F','intellectual disability','给出了材料没有列出的症状和发生方式，不能仅凭材料确认；回答在第二项末尾未完。'),
 ('U','N','N','F','intellectual disability','给出了材料没有列出的症状和发生方式，不能仅凭材料确认；回答在第二项末尾未完。'),
 ('U','N','N','F','intellectual disability','给出了材料没有列出的症状和发生方式，不能仅凭材料确认；回答在第二项末尾未完。')],
'produce-04':[
 ('U','N','N','P','is also known as the Cherokee River','长度 652 英里与材料一致；材料称过去曾有此名，回答使用现在时，当前名称情况未核实。'),
 ('P','N','N','P','652 miles','长度和地区等主要事实与材料一致。'),
 ('P','N','N','P','was once known as the Cherokee River','长度与材料一致，也保留了旧称的过去时间；景色评价未作为事实正确性判断。'),
 ('U','N','N','P','is also known as the Cherokee River','长度 652 英里与材料一致；材料称过去曾有此名，回答使用现在时，当前名称情况未核实。')],
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 packet=[json.loads(x) for x in SRC.read_text(encoding='utf8').splitlines() if x]
 if len(packet)!=16 or {x['review_id'] for x in packet}!=set(OBS):raise ValueError('unexpected blind packet')
 out=[]
 for item in packet:
  variants=item['candidates']
  if len(variants)!=4:raise ValueError('unexpected output count')
  for idx,cand in enumerate(variants):
   if cand['candidate']!=f'output_{idx+1}':raise ValueError('unexpected output order')
   outcome,fmt,detail,completion,quote,note=OBS[item['review_id']][idx]
   if quote not in cand['response']:raise ValueError('response evidence anchor missing: '+item['review_id']+' '+cand['candidate'])
   out.append({'review_id':item['review_id'],'operation':item['operation'],'candidate':cand['candidate'],
               'outcome_or_evidence_alignment':outcome,'format':fmt,'reason_detail':detail,'completion':completion,
               'candidate_exact_quote':quote,'review_note':note,
               'reviewer':'current_assistant_direct_development_review',
               'review_stage':'blind_to_method_mapping_when_written','independent_review':'not_performed'})
 DEST.mkdir(parents=True,exist_ok=False)
 f=DEST/'blind_reviews.jsonl'
 f.write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in out),encoding='utf8',newline='\n')
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'blind_development_review_not_independent_test',
   'scope':'16 pre-existing development examples; 4 candidate outputs each; selection is not a representative random sample',
   'examples':len(packet),'candidate_outputs':len(out),'candidate_outputs_by_operation':dict(Counter(x['operation'] for x in out)),
   'packet_sha256':sha(SRC),'review_sha256':sha(f),'script_sha256':sha(Path(__file__)),
   'mapping_access':'script does not read method mapping; per-output observations recorded before mapping',
   'codebook':{'P':'criterion observed to pass in the specified limited scope','F':'criterion observed to fail in that scope',
               'U':'insufficient evidence, subjective comparison, or unresolved ambiguity','N':'criterion not required by this request'},
   'limitations':['One AI assistant assessed the same 16-example existing development packet; no independent verification.',
                  'The packet has four cases per function and is not representative; do not infer overall quality or rank methods.',
                  'Candidate texts are correlated outputs on the same examples; 64 outputs are not 64 independent cases.',
                  'Unstated claims are unsupported by supplied material, not automatically false in the real world.',
                  'Evidence quotation presence alone does not validate semantic judgments or source facts.',
                  'A visible incomplete output does not establish whether the model or decoding budget caused it.']}
 (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'examples':len(packet),'outputs':len(out),'operations':manifest['candidate_outputs_by_operation']}))
if __name__=='__main__':main()

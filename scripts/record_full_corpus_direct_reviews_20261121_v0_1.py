#!/usr/bin/env python3
"""Record the present assistant's first-pass observations on 16 full SFT records."""
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'outputs/data_audits/full_corpus_direct_ai_review_20261121_v0_1'
SOURCE = DEST / 'selected_records.jsonl'

# Each observation addresses only what the quoted material supports.
# These are historical training samples, not a final test or a new gold set.
NOTES = {
 'helpsteer3:preference/train:16613:choose:produce': (
  'uncertain', 'OSCOLA style', 'Fuller, Lon L',
  '所需书目信息大体保留，但用户未说明是脚注还是书目；作者姓名顺序和标点是否符合所选 OSCOLA 场景应核对规范，不能仅凭此参考认定唯一写法。'),
 'helpsteer3:preference/train:11717:choose:produce': (
  'task_fit_issue', 'Freedom planet react to Torque', 'without more context',
  '用户似乎希望看到角色对反差情节的反应；参考主要解释笑点并要求补充信息，没有给角色反应。原请求简短，具体期待仍可能有歧义。'),
 'helpsteer3:preference/train:32130:choose:produce': (
  'plausible_narrow', '能不能体现铁杵磨针', '体现“铁杵磨针”的精神',
  '参考直接肯定这一成语并联系坚持不懈，与给定故事相符；没有检查该故事的历史真实性，也不代表唯一合格表述。'),
 'helpsteer3:preference/train:31716:choose:produce': (
  'visible_reference_issue', '他姓什么，名什么？', '他们被称为“老子”、“孔子”或“荀子”等尊称',
  '参考把古代哲学家姓名常不被记载的说法扩展到孔子等人，并直接声称老子姓名未知；至少应区分传统记载和历史争议，不能省去已知传统说法。具体史料尚未核验。'),
 'helpsteer3:feedback/train:16568:judge_response2': (
  'visible_reference_issue', 'if in english we never used "double-u"', 'speculating why "double-u" is not used in English',
  '用户假设不使用 double-u 并询问字母的替代名称；参考却批评回答未解释为何英语不用 double-u，混淆假设与现实，也没有针对所列名称提供具体分析。'),
 'helpsteer3:feedback/train:12100:judge_response2': (
  'uncertain_external_evidence', 'Dewey, 1897', 'most of the quote is inaccurate',
  '参考断言选项正确且长引文大部分不准确，但可见题面没有完整来源，须查原文才能核实。此题也是引文选择题，不足以代表本项目希望增加的真实工作判断任务。'),
 'helpsteer3:feedback/train:38521:judge_response2': (
  'insufficient_reason', '并没有明确规定加班需要审批', 'the argument is to the point and convincing',
  '待评回答承认制度没有明确规定审批，又反复坚持未经申请不能付费，但未说明审批依据，也未分析打车制度的证明作用；参考笼统称论点有说服力，未讨论这些缺口。角色指令本身也有歧义。'),
 'helpsteer3:feedback/train:35954:judge_response1': (
  'visible_reference_issue', '請你回話之前都先加上大B', 'The response is perfectly helpful',
  '用户要求回话之前先加称呼；待评回答开头为“了解，大B”，并非以“大B”开头。它在下一段以“大B”开头并承诺以后遵守，故应分开评价，而不是无条件称完全满足。'),
 'helpsteer3:preference/train:19634:choose': (
  'visible_reference_issue', '**Classic Characters:**', 'lacks concrete references to established characters',
  '候选 2 明确提及 Goku、Vegeta、Gohan 等角色，参考说其缺少具体既有角色与原文不符。候选 1 所列原始配色是否准确以及总体偏好，仍需外部核实和明确评价标准。'),
 'helpsteer3:preference/train:22149:choose': (
  'insufficient_comparison', 'Clear your browser cache and cookies', 'because it offers tips that are reasonable troubleshooting options',
  '两个候选都提供清理缓存等排障建议，因此仅用这一理由不能区分二者；候选 2 额外承诺查询进度并索取信息，其合适性依用户是否真的要扮演 Jacqueline 而定。'),
 'helpsteer3:preference/train:37208:choose': (
  'plausible_narrow', '早上喝茶的最多的人是老年人', 'there is a grammatical problem in the second response',
  '第二个候选“喝茶的最多的人”有不自然的重复表达，二者都传达老人居多；偏好第一项可以由语言流畅度支持，仍不是必须唯一选择。'),
 'helpsteer3:preference/train:36372:choose': (
  'insufficient_reason', 'Information Extracted', 'misses one specific prompt requirement',
  '候选 2 提供额外的信息抽取列，候选 1 主要整理原对话；偏好 2 有可讨论的依据，但参考没有说出被遗漏的具体要求，也没有讨论英文输出是否合适。'),
 'helpsteer3:edit/train:4496:change': (
  'visible_reference_issue', 'that was very impressed with her results', 'that was very impressed with her result',
  '参考把被分析原句中的复数 results 改写成单数 result，却未说明；任务要求识别原句词类，不应悄悄改动原句。her 的词类名称可能随教学语法体系变化，反馈还相互冲突。'),
 'helpsteer3:edit/train:5592:change': (
  'plausible_narrow', 'Family Circle - Aaron (1974)', 'Can you provide additional information on the opening',
  '在无法判断歌曲相似性时，参考询问开头的更多信息，有助于避免凭空断言；是否还能提出其他合适做法取决于能否获取录音及用户期望。'),
 'helpsteer3:edit/train:12197:change': (
  'uncertain_unsupported_details', "The user's request for “express vpn” is not clear", 'more than 3,000 physical servers',
  '反馈指出用户意图不清；参考直接给出服务器数量等可能随时间变化的细节，当前材料没有来源支持，也未回应澄清建议。来源语言字段为 chinese，但此处可见文本为英语。'),
 'helpsteer3:edit/train:9629:change': (
  'uncertain_high_stakes', '紅線接的黑色墊片', '是指接地墊片',
  '仅凭颜色、连线和前文不能确认设备型号或垫片用途；参考作确定识别。涉及医疗设备，需依据具体型号、说明书或具备资质人员核实，不能仅据来源反馈确定。'),
}


def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 rows=[json.loads(line) for line in SOURCE.read_text(encoding='utf8').splitlines() if line.strip()]
 assert len(rows)==len(NOTES)==16 and {r['sample_id'] for r in rows}==set(NOTES)
 out=DEST/'reviews.jsonl'
 if out.exists():
  raise FileExistsError(out)
 records=[]
 for r in rows:
  status,iq,tq,note=NOTES[r['sample_id']]
  if iq not in r['prompt'] or tq not in r['target']:
   raise ValueError('anchor missing: '+r['sample_id'])
  records.append({'sample_id':r['sample_id'], 'operation_as_used':r['operation'],
   'source_language_as_declared':r['source_language_field'], 'context_group':r['context_group'],
   'reviewer':'current_assistant_single_direct_review', 'finding':status,
   'input_quote':iq, 'target_quote':tq, 'observation':note,
   'external_fact_check':'not_done', 'rights_privacy':'not_cleared',
   'independent_second_review':'not_performed', 'training_ready':False,
   'usable_as_final_test':False})
 out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf8',newline='\n')
 manifest={'status':'16_assistant_direct_observations_not_full_corpus_approval',
  'created_utc':datetime.now(timezone.utc).isoformat(),'records':len(records),
  'by_function':dict(Counter(r['operation_as_used'] for r in records)),
  'by_finding':dict(Counter(r['finding'] for r in records)),
  'selected_sha256':sha(SOURCE),'reviews_sha256':sha(out),'script_sha256':sha(Path(__file__)),
  'limitations':['Historical training data only; not independent test.',
   'Non-proportionate selection; findings cannot estimate population error rate.',
   'One assistant; exact quote matches do not prove the semantic observation.',
   'No external fact or rights verification; no corrected training targets produced.']}
 (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(records),'by_function':manifest['by_function']},ensure_ascii=False))


if __name__=='__main__':
 main()

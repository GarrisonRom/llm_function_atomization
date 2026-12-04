#!/usr/bin/env python3
"""Persist assistant inspection of remaining sampled exact redaction tasks."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import runpy
import tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_multilingual_redaction_20261122_v0_1'

# The notes concern the requested literal edit, not factual accuracy or privacy.
NOTES={
143:('conditional_consistent','只遮盖公司成立年份 1998，段落其余字符按要求保留。'),
145:('conditional_consistent','只遮盖孟加拉语片段“Ali Quraysh”，其余人物和族群上下文仍保留。'),
147:('conditional_consistent','只遮盖 Northern France，周围地区列表保持原样。'),
148:('conditional_consistent','只遮盖发现年代 9000 BC，附近其他年代按要求保留。'),
149:('conditional_consistent','只遮盖球场开放日期 March 17, 1988，开工日期仍保留。'),
150:('conditional_consistent','只遮盖 Zoroastrianism，前面的所有格和其他宗教名称保留。'),
151:('conditional_consistent','只遮盖指定时间短语 the evening，不改变其余语句。'),
152:('conditional_consistent','只遮盖指定名词 intermediaries，其余列举内容保留。'),
153:('conditional_consistent','只遮盖数字 90，不修改其他物种数量。'),
154:('conditional_consistent','只遮盖 becomes temporarily magnetized，后续转子说明仍保留。'),
156:('conditional_consistent','只遮盖指定人名 Joseph-Louis Lagrange；不能推断实现身份匿名。'),
157:('conditional_consistent','只遮盖指定年份 2000，其他人口统计数字不变。'),
159:('conditional_consistent','遮盖 Pillar of the Church 并保留该目标外的引号及句点。'),
160:('conditional_consistent','遮盖 surprisingly resilient，保留目标片段外的引号。'),
161:('conditional_consistent','只遮盖指定的自证其罪保障短语，其余法律材料不作事实判断。'),
162:('conditional_consistent','只遮盖出生地 Westchester County, New York，其他人物线索仍在。'),
163:('conditional_consistent','只遮盖 Oregon，周围城市及国家名称保留。'),
164:('conditional_consistent','只遮盖指定人口数字短语，其他人口和比例保留。'),
165:('conditional_consistent','只遮盖 World Wide Web，不改变其他网络与机构文本。'),
166:('conditional_consistent','只遮盖 Civil law states，其余句子按原样保留。'),
167:('conditional_consistent','只遮盖 A narthex，括号内定义仍保留；不是语义概念遮盖。'),
168:('conditional_consistent','只遮盖芬兰语时长 2,5 vuotta，原句与引用标记保留。'),
169:('conditional_consistent','只遮盖指定的出生地字符串，后文另一地点仍保留。'),
170:('conditional_consistent','只遮盖印尼语年代短语 800 sebelum masehi，其余材料保留。'),
171:('conditional_consistent','只遮盖韩语 니코틴，括号里的 Nicotine 仍可揭示同一概念；不等于语义脱敏。'),
172:('conditional_consistent','只遮盖指定的丹麦克朗韩语短语，其他货币和代码按要求保留。'),
173:('conditional_consistent','只遮盖俄语俱乐部名 Конти Булонь，其他人名和俱乐部仍保留。'),
174:('conditional_consistent','只遮盖俄语世纪短语 XVII века，不更改其他内容。'),
176:('hold','精确替换 Algiers 符合指令，但片段只有地名列表；仅凭该片段无法证明其提供斯瓦希里语能力覆盖，语言元数据需复核。'),
177:('conditional_consistent','只遮盖全名 Franz Joseph Haydn，前面较短的人名 Joseph Haydn 仍在，不构成匿名。'),
178:('conditional_consistent','只遮盖泰卢固语材料中的 4036，其他人口数字保留。'),
179:('conditional_consistent','只遮盖 680 与面积短语的指定部分；剩余词尾按逐字符指令保留，不保证自然语言改写流畅。'),
}


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 samples={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 prior_names=('random_master_round2_direct_review_20261121_v0_1','ai_semantic_review_round2_20261122_v0_1',
 'ai_semantic_review_vitaminc_20261122_v0_1','ai_semantic_review_code_20261122_v0_1',
 'ai_semantic_review_produce_20261122_v0_1','ai_semantic_review_squad_20261122_v0_1',
 'ai_semantic_review_choice_20261122_v0_1','ai_semantic_review_multilingual_choice_20261122_v0_1',
 'ai_semantic_review_round2_remaining_20261122_v0_1','ai_semantic_review_prior_mechanical_20261122_v0_1',
 'ai_semantic_review_prior_redaction_20261122_v0_1','ai_semantic_review_round2_synthetic_code_20261122_v0_1')
 prior={r['round2_review_item'] for name in prior_names for r in map(json.loads,(ROOT/'outputs/data_audits'/name/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
 rows=[];holds=[]
 for item,(status,finding) in NOTES.items():
  if item in prior:raise ValueError(f'already reviewed {item}')
  r=samples[item];z=r['record'];x=z['input'];ref=z['reference'];original=x['original_text'];old=x['old_text']
  assert z['function_id']=='multilingual_exact_span_redaction' and original.count(old)==1
  assert ref['output_text']==original.replace(old,x['replacement'],1),item
  s=ref['original_span'];assert original[s['start_char']:s['end_char']]==old==s['text'],item
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],
    'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
    'sample_id':r['sample_id'],'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':status,'review_scope':'具体字符替换、边界、周围内容与任务适用范围',
    'finding':finding,'anchors':[{'pointer':'/input/old_text','quote':old},{'pointer':'/input/replacement','quote':x['replacement']}],
    'task_limit':'逐字符编辑不证明语义修改、隐私去标识、事实真实性或语言能力。'},
    'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
    'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
  if status!='conditional_consistent':
   holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.redaction_ai_',dir=OUT.parent) as tmp:
  stage=Path(tmp);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
     'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(r['review']['status'] for r in rows)),
     'outputs':{p:BASE['digest'](stage/p) for p in ('reviews.jsonl','semantic_hold_keys.jsonl')},
     'limits':['Single AI reviewer; no independent adjudication.', 'Literal redaction does not prove privacy anonymization.',
               'Rights, privacy and split isolation remain unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'reviews':len(rows),'holds':len(holds),'counts':m['counts_by_status']},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Record material-grounded AI reviews of sampled training-side SQuAD answers."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,runpy,tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_squad_20261122_v0_1'
DATA=[
 (337,'conditional_consistent','In 2008, the BBC began experimenting','2008','参考年份与材料一致。'),
 (338,'conditional_consistent','On May 20, 2011','May 20','材料给出 2011 年 5 月 20 日，问题已指定 2011；年份写全也应接受。'),
 (340,'hold','giving the animal the energy required for motion','giving the animal','原问题语法损坏，但按询问分解后结果理解，材料给出运动所需能量；先修复问题再判合同。'),
 (341,'conditional_consistent','Arda Turan and Aleix Vidal','Aleix Vidal','除 Arda Turan 外，材料提到同日获得资格的是 Aleix Vidal。'),
 (342,'conditional_consistent','the Capetian court in Paris','Capetian','材料直接说明其认为 Langton 受到巴黎 Capetian 朝廷过度影响。'),
 (343,'conditional_consistent','In November John retook Rochester Castle','November','材料明确为 November；没有必要将从文外补充的年份当成唯一输出。'),
 (344,'conditional_consistent','terrain at Mount Tangjia','Mount Tangjia','材料把最危险的堰塞湖定位在 Mount Tangjia；本审核将 worst 理解为最危险。'),
 (345,'conditional_consistent','promised "torment for many years"','torment for many years','参考引用她认为母亲距离过近将造成长期痛苦，语义可回答问题。'),
 (346,'conditional_consistent','as a continuum','continuum','材料建议以连续谱理解分类，而非孤立形式；接受简短或完整表达。'),
 (347,'conditional_consistent','befriend a boy named Dill','Dill','材料直接说 Jem 和 Scout 与 Dill 成为朋友。'),
 (348,'conditional_consistent','King Rudolph I','King Rudolph I','材料直接列出 King Rudolph I 及其 1273 年皇帝身份。'),
 (349,'conditional_consistent','between Tajikistan, Pakistan, and Afghanistan','Tajikistan, Pakistan, and Afghanistan','参考列出全部三方；只回答与塔吉克斯坦达成协议的 Pakistan 和 Afghanistan 也应接受。'),
 (350,'conditional_consistent',"evident 'aesthetic' qualities",'aesthetic','参考与材料中关注的审美特征一致。'),
 (351,'conditional_consistent','Senator Hubert Humphrey','Hubert Humphrey','材料说 Humphrey 纠正对 Title VII 的批评性解读。'),
 (352,'conditional_consistent','Glagolitice (1483)','1483','1483 与材料一致；带或不带括号都应接受。'),
 (356,'issue','the cult of Diana from Aricia','Diana','问题问来自 Africa，材料却写 Aricia；不能假定二者相同而给出 Diana，应修问题或标注信息不足。'),
]


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 samples={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 files=[BASE['PRIOR']]+[ROOT/'outputs/data_audits'/n/'reviews.jsonl' for n in ('ai_semantic_review_round2_20261122_v0_1','ai_semantic_review_vitaminc_20261122_v0_1','ai_semantic_review_code_20261122_v0_1','ai_semantic_review_produce_20261122_v0_1')]
 previous={r['round2_review_item'] for p in files for r in map(json.loads,p.read_text(encoding='utf-8').splitlines())}
 if len(DATA)!=len({x[0] for x in DATA}):raise ValueError('duplicate item')
 rows=[];holds=[]
 for item,status,pq,aq,finding in DATA:
  r=samples[item];z=r['record']
  if item in previous or z['function_id']!='answer_from_given_passage' or z['source']['dataset_id']!='squad':raise ValueError(f'wrong item {item}')
  if pq not in z['input']['passage'] or aq not in z['reference']['output_text']:raise ValueError(f'anchor missing {item}')
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],'source_sha256':r['source_sha256'],
            'source_line_1based':r['source_line_one_based'],'sample_id':r['sample_id'],
            'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':status,'review_scope':'问题、给定材料与可接受回答',
               'finding':finding,'anchors':[{'pointer':'/input/passage','quote':pq},
                                            {'pointer':'/reference/output_text','quote':aq}],
               'recommended_action':'材料支持的多种表达应由评分合同接受；存在歧义时补全或暂缓'},
               'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
               'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
  if status!='conditional_consistent':holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.squad_review_',dir=OUT.parent) as d:
  stage=Path(d);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
     'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(x['review']['status'] for x in rows)),
     'outputs':{x:BASE['digest'](stage/x) for x in ('reviews.jsonl','semantic_hold_keys.jsonl')},
     'limits':['One AI reviewer; no independent cross-check.',
               'Only the provided passage and question are checked, not external truth.',
               'Alternative answers and lexical variants require a scoring contract.',
               'Rights, privacy, and split isolation are unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'review_count':len(rows),'hold_count':len(holds),'counts_by_status':m['counts_by_status']},ensure_ascii=False))

if __name__=='__main__':main()

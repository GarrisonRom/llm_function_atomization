#!/usr/bin/env python3
"""Save direct observations on ten selected training-side ANLI cue hits."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/data_audits/anli_rationale_direct_review_20261121_v0_1'

NOTES=[
 ('anli:plain_text/train_r2-00000-of-00001.parquet:39944','revise_candidate',
  'In the middle of 1984 a Brazilian company','nothing about when the company was founded',
  '材料说公司在 1984 年经营，未说明成立于哪一年；成立于 1980 年代并不必然推出。理由指出缺失成立时间，entailment 应重新核对。',
  '若只按给定材料判断，可考虑 neutral；更早成立和 1980 年代成立都不被材料排除。'),
 ('anli:plain_text/train_r2-00000-of-00001.parquet:40526','revise_candidate',
  'known for many AKB48 related show','nothing about Ijily Okada\'s knowledge',
  '材料说他因多个节目而为人所知；这与他本人了解多少节目是两种关系，entailment 未被直接建立。',
  '可考虑 neutral；不应把 known for 自动转换成 knows of。'),
 ('anli:plain_text/train_r2-00000-of-00001.parquet:41890','verify',
  'used to be the smallest coal-fired power plant','no mention of it\'s current status',
  '原文比较的是燃煤电厂的过去规模，题目却说所有类型电厂且用现在时；改造正在进行，不直接给出当前全部电厂排序。',
  '可考虑 neutral；若把 used to be 视为已不再如此，也需处理燃煤电厂与全部电厂范围不同。'),
 ('anli:plain_text/train_r3-00000-of-00001.parquet:13188','revise_candidate',
  'she might do better','no indication that she is not performing acceptably',
  '能做得更好是相对判断，不能直接推出目前在学校表现不好；引用中的算术作业怀疑也不是确定结论。',
  '可考虑 neutral；不同的学校表现标准需要明确。'),
 ('anli:plain_text/train_r3-00000-of-00001.parquet:10068','verify',
  'lawmakers had brought concerns to him',"didn't say that people had been complaining",
  '向其表达 concerns 与 complaining 语义相近但语气可能不同；材料支持有人表达忧虑，是否足以称为抱怨需要具体标签合同。',
  '可根据对 complaint 的语义标准接受 entailment 或标为不确定，不宜只依赖单个触发词。'),
 ('anli:plain_text/train_r3-00000-of-00001.parquet:2670','verify',
  'just knowing a nap is coming is enough to lower your blood pressure',"health isn't mentioned",
  '材料说知道即将小睡会降低血压；假设说小睡对健康有益，前者并不直接等于实际小睡的普遍健康效果。理由也解释了可能使用的常识推断。',
  '按严格文本依据可保持不确定；若允许常识和宽泛健康表述，应明确该判断范围。'),
 ('anli:plain_text/train_r3-00000-of-00001.parquet:5361','cue_not_label_conflict',
  'these were not discovered until 1982 by Dan Shechtman',"system couldn't tell",
  '理由中的 couldn\'t tell 说的是系统没有识别同义表达，并非说文本不能支持主张；触发词本身不能证明标签有误。',
  'entailment 可以作为合理读法，仍可讨论发现准晶与发现衍射图样的措辞范围。'),
 ('anli:plain_text/train_r3-00000-of-00001.parquet:8541','revise_candidate',
  'could later increase to up to 300,000',"not clear whether it'll produce exactly 300,000",
  '材料说最初产量 150,000、未来可能增至最多 300,000；假设把可能上限说成会生产 300,000，而且将生产设施称为 dealer。',
  '按严格材料可考虑 neutral，需区分未来可能达到上限与确定产量。'),
 ('anli:plain_text/train_r3-00000-of-00001.parquet:13830','cue_not_label_conflict',
  'restricted to "perodic meetings", as promised by all three parties',
  'no indication of whether or not meetings will be arranged',
  '材料明确说媒体接触将限于各方承诺的定期会议；上游理由声称完全没有会议安排信息，与这段文字有张力，不能据此否定 entailment。',
  '通常语境下会议将安排是合理读法；严格逻辑下是否保证至少一次会议可另行说明。'),
 ('anli:plain_text/train_r2-00000-of-00001.parquet:41682','verify',
  'a village and a civil parish', 'not necessarily that it is rural',
  '村庄及不足百人的人口可以支持乡村的常识推测，但材料没有给出 rural 的判定标准；上游理由还称其 small town，原文实际说 village。',
  '若合同要求严格文本蕴含，可考虑 neutral；若允许地理常识，应先定义 rural 的边界。'),
]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def strings(x):
 if isinstance(x,str):yield x
 elif isinstance(x,dict):
  for y in x.values():yield from strings(y)
 elif isinstance(x,list):
  for y in x:yield from strings(y)


def main():
 sm=json.loads((OUT/'selection_manifest.json').read_text(encoding='utf8'))
 if sha(OUT/'selected_records.jsonl')!=sm['selection_sha256']:raise ValueError('selection checksum mismatch')
 rows=[json.loads(x) for x in (OUT/'selected_records.jsonl').read_text(encoding='utf8').splitlines() if x]
 if len(rows)!=len(NOTES):raise ValueError('selection count mismatch')
 if (OUT/'reviews.jsonl').exists() or (OUT/'manifest.json').exists():raise FileExistsError('review output exists')
 reviews=[]
 for r,n in zip(rows,NOTES):
  sid,finding,iq,rq,observation,alternatives=n;o=r['original_record']
  if o['sample_id']!=sid:raise ValueError('selection identity mismatch '+sid)
  if not any(iq in x for x in strings(o['input'])):raise ValueError('input quote missing '+sid)
  if not any(rq in x for x in strings(o['reference'])):raise ValueError('reference quote missing '+sid)
  reviews.append({'sample_id':sid,'source_pool':r['lead']['pool'],'source_line':r['lead']['source_line'],
   'selection_cue':r['selection_cue'],'reviewer':'current_assistant_single_direct_review',
   'finding':finding,'input_quote':iq,'reference_reason_quote':rq,'observation':observation,
   'acceptable_or_conditional_readings':alternatives,'independent_second_review':'not_performed',
   'source_rights_status':'not_cleared','training_ready':False,'usable_as_final_test':False})
 path=OUT/'reviews.jsonl';path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in reviews),encoding='utf8')
 result={'status':'10_direct_observations_not_dataset_approval','created_utc':datetime.now(timezone.utc).isoformat(),
  'records':len(reviews),'by_finding':dict(Counter(x['finding'] for x in reviews)),
  'selection_sha256':sha(OUT/'selected_records.jsonl'),'selection_manifest_sha256':sha(OUT/'selection_manifest.json'),
  'reviews_sha256':sha(path),'script_sha256':sha(Path(__file__)),
  'limitations':['Selected by cue quotas and size; findings cannot estimate a population error rate.',
   'Single-assistant textual judgments depend on the specified entailment contract and have not been independently adjudicated.',
   'No source labels or input files were changed and no record was approved for training.']}
 (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(reviews),'findings':result['by_finding']},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Record first-pass direct assistant observations on 16 old training candidates."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/data_audits/full_corpus_broad_direct_ai_review_20261121_v0_1'
SRC=OUT/'selected_records.jsonl'

NOTES={
 'dolly_15k:databricks-dolly-15k.jsonl:4032':('revise','partial_scope','3rd party support for the .NET CLR','3rd party programming language such as .NET CLR',
  '来源把 .NET CLR 作为第三方支持对象，参考却将其归为编程语言；CLR 是运行环境，这一改写混淆了不同概念。核心内置语言列表与材料一致。'),
 'dolly_15k:databricks-dolly-15k.jsonl:9768':('revise','partial_scope','contributions would need to be made to qualify for the full state pension would increase from 42 to 43','raise the retirement age from 62 to 65',
  '材料还列有缴费年限调整及合并计划，参考只回答退休年龄，未覆盖问题中的其他计划；材料是历史计划，不能当成现行法律。'),
 'dolly_15k:databricks-dolly-15k.jsonl:8382':('verify','partial_scope',"Morocco's official languages are Arabic and Berber",'English and Spanish are also used a lot',
  '参考新增英语及西班牙语“广泛使用”，给定材料未提供这项依据；未提供不等于现实中为假，需外部核实或限定为所给材料。'),
 'scifact:train:claim:1351:doc:28369117':('verify','partial_scope','without dynein, axons contain both plus- and minus-end distal microtubules','refuted',
  '证据讨论缺少 dynein 的情况，待核对主张讨论上调 dynein；仅凭引用句不能直接推出上调后的方向，需更完整实验材料或标注说明。'),
 'scifact:train:claim:197:doc:2177022':('plausible','partial_scope','the second CCR7 ligand, CCL19','supported',
  's4 直接称 CCL19 为 CCR7 的第二个配体，给定材料支持参考关系；真实生物学事实本轮未另行核验。'),
 'scifact:train:claim:1004:doc:301838':('plausible','partial_scope','demonstrated a Rank-mediated reciprocal link','refuted',
  's3 记述 Rank 介导的关联，s1 也提及 Rankl(+) 细胞参与，足以对“没有已知关联”的断言形成反例；详细通路机制仍需专业核验。'),
 'snli:plain_text/train-00000-of-00001.parquet:239523':('plausible','partial_scope','A dog wearing a collar yawning.','contradiction',
  '同一条狗戴项圈与没有项圈在通常语境下冲突；该条只提供短句分类标签，没有依据与理由的完整工作过程。'),
 'snli:plain_text/train-00000-of-00001.parquet:443363':('plausible','partial_scope','Two football players are preparing for the next play.','neutral',
  '前提说明两名球员正在准备，没有说明他们速度快，因此“Fast humans”未由材料推出；它是简短蕴含分类而非复杂证据审核。'),
 'ai2_arc:ARC-Easy/train-00000-of-00001.parquet:875':('verify','off_target_for_primary_choose','Which force causes rocks to roll downhill?','A',
  'A 的重力解释符合常见物理知识，但题面没有给材料或解释，未另检索物理来源；这是知识选择题，不能代表用户要求的真实方案取舍过程。'),
 'ai2_arc:ARC-Challenge/train-00000-of-00001.parquet:300':('verify','off_target_for_primary_choose','Which statement is an inference?','C',
  'C 的“better”相较直接测量更像评价或推断，但原题缺少判定依据和比较标准；它是考试式单选，不应充作复杂工作决策的代表。'),
 'ai2_arc:ARC-Easy/train-00000-of-00001.parquet:1257':('verify','off_target_for_primary_choose','Which type of fossil is best to use','D',
  'D 指准化石，是常见教材答案；题面无地质材料或理由，未独立核实。此题衡量领域知识选项，缺少方案比较与约束权衡。'),
 'coedit:train.jsonl:55913':('revise','fits_function','reopened the 1948 file','opened the ingredient in 1948',
  '参考把“重启关于 1948 年的问题”变成“在 1948 年打开 ingredient”，既改了时间关系又产生不通顺内容，不能作为保义改写目标。'),
 'coedit:train.jsonl:39667':('revise','fits_function','the third-largest post-secondary institution in the state','Wichita State University is in the city.',
  '参考删除了“全州第三大”的关键信息，还引入不明确的城市说法；简化措辞不应丢掉原句核心信息。'),
 'coedit:train.jsonl:1767':('plausible','fits_function','independency and accumulate a surplus of wealth for his old','independence and accumulate a surplus of wealth for his old age',
  '参考把 independency 改为 independence，并补成 old age，大体保留原意；原句中何时积累财富的修饰关系仍可以有其他更清晰表述。'),
 'wikipedia_zh_20231101:20231101.zh/train-00000-of-00006.parquet:113908':('plausible','limited_template','2004年12月30日','2005年12月30日',
  '参考可由原文逐字替换 2004 为 2005 得到；这是明确的反事实编辑练习，不能作为真实年份或一般复杂修改能力的证明。'),
 'wikipedia_zh_20231101:20231101.zh/train-00000-of-00006.parquet:117606':('plausible','limited_template','在2007年4月16日','在2008年4月16日',
  '参考可由原文逐字替换 2007 为 2008 得到；它是模板化的指定字符串替换，既不能当真实事实，也不能代表多约束编辑全貌。'),
}


def strings(obj):
 if isinstance(obj,str): yield obj
 elif isinstance(obj,dict):
  for v in obj.values(): yield from strings(v)
 elif isinstance(obj,list):
  for v in obj: yield from strings(v)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 rows=[json.loads(x) for x in SRC.read_text(encoding='utf8').splitlines() if x.strip()]
 if len(rows)!=16 or {x['sample_id'] for x in rows}!=set(NOTES):raise ValueError('selection differs')
 target=OUT/'reviews.jsonl'
 if target.exists():raise FileExistsError(target)
 reviews=[]
 for row in rows:
  status,scope,iq,rq,note=NOTES[row['sample_id']]
  if not any(iq in x for x in strings(row['input'])):raise ValueError('input quote not found '+row['sample_id'])
  if not any(rq in x for x in strings(row['reference'])):raise ValueError('reference quote not found '+row['sample_id'])
  if row['source']['dataset_id']=='wikipedia_zh_20231101':
   v=row['input'];expected=v['original_text'].replace(v['requested_old'],v['requested_new'])
   if expected!=row['reference']['edited_text']:raise ValueError('exact replacement differs')
  reviews.append({'sample_id':row['sample_id'],'operation_as_recorded':row['operation'],
   'source_dataset':row['source']['dataset_id'],'function_id':row['function_id'],
   'reviewer':'current_assistant_single_direct_review','finding':status,'research_scope_fit':scope,
   'input_quote':iq,'reference_quote':rq,'observation':note,
   'external_fact_check':'not_done','rights_privacy':'not_cleared',
   'independent_second_review':'not_performed','training_ready':False,'usable_as_final_test':False})
 target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in reviews),encoding='utf8',newline='\n')
 manifest={'status':'16_single_assistant_observations_not_dataset_approval',
  'created_utc':datetime.now(timezone.utc).isoformat(),'records':len(reviews),
  'by_source':dict(Counter(x['source_dataset'] for x in reviews)),
  'by_function':dict(Counter(x['operation_as_recorded'] for x in reviews)),
  'by_finding':dict(Counter(x['finding'] for x in reviews)),
  'selection_sha256':sha(SRC),'reviews_sha256':sha(target),'script_sha256':sha(Path(__file__)),
  'limitations':['Training-side examples only, not an independent test.',
   'Source/function quotas and length filter make this a non-proportionate selection.',
   'A single assistant checked visible content; source rights and external facts remain unresolved.',
   'A quote and exact string substitution do not establish wider semantic correctness.',
   'No source records or training targets were edited and no full dataset was approved.']}
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(reviews),'by_source':manifest['by_source']},ensure_ascii=False))


if __name__=='__main__':main()

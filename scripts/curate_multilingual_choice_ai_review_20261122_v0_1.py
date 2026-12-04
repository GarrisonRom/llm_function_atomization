#!/usr/bin/env python3
"""Record multilingual passage-answer and remaining sampled choice reviews."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,runpy,tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_multilingual_choice_20261122_v0_1'

# item, status, input field/passage quote, reference or selected answer quote, finding
DATA=[
 (270,'conditional_consistent','question','is expected to last into Monday evening','B','材料预计暴雨持续到周一晚，B 是所列较合适的推断；天气预测不能写成已经发生的事实。'),
 (271,'hold','question','lived sugar free for a whole year','C','材料说家人因女儿患糖尿病而一年不摄入糖，但没有描述医生提出建议；问题的前提需要修订。'),
 (272,'conditional_consistent','question','sleepover package is based','A','文章主要介绍乐高中心生日过夜聚会及费用，A 是较合适的主题。'),
 (273,'conditional_consistent','question','Humor is one of the most powerful tools','C','作者比较幽默对教学的正负影响，所给选项中 humor 最切题。'),
 (274,'hold','question',"they'd like to play a game or read a book",'C','材料只说可以告诉父母希望如何使用空闲时间；没有明确保证得到适量空闲时间，A 也可能合理。'),
 (275,'issue','question',"more interesting than these dull cold numbers are London's",'B','作者明确认为伦敦的街名比纽约数字更有趣，参考 B 与作者偏好不符；如题问街道整体则应澄清街道与街名。'),
 (276,'issue','question','one of the first of its kind','D','文章称这是此类研究中较早的研究之一，支持 B；没有说研究目的是让雇员更加高产，D 混淆研究结果与目的。'),
 (277,'hold','question','The topic has sparked a debate about relationships and divorce','A','社会版有合理依据，但报纸版面并非唯一合同，文化或其他栏目也可能收录，宜允许等价分类。'),
 (358,'conditional_consistent','passage','تشارلز لوتويدج دودسون تحت اسمه المستعار لويس كارول','لويس كارول','阿拉伯语材料说作者 Charles Dodgson 使用笔名 Lewis Carroll；问作者时笔名与给出本名均可接受。'),
 (359,'conditional_consistent','passage','партизанская война в Южном Вьетнаме (1957','1957','俄语材料将所述阶段起点写为 1957；只判断材料内回答，不认定外部历史定义唯一。'),
 (363,'conditional_consistent','passage','englantilainen elokuvatuottaja ja -ohjaaja','englantilainen elokuvatuottaja ja -ohjaaja','芬兰语材料将其描述为英国电影制片人与导演，参考照录该身份。'),
 (364,'issue','question','tunda la ndimu','Citrus aurantium','斯瓦希里语问题问 ndimu（柠檬或酸橙），材料谈 chungwa（橙子）；不能把材料中的橙子学名直接当问题答案。'),
 (367,'issue','question','متى أنتج','تيمور صافجي','阿拉伯语 متى 问“何时”，参考是制作人姓名 Taymour Safji；材料未给制作时间，不能以人名回答时间。'),
 (368,'conditional_consistent','passage','529年に','529年','日文材料记载 529 年建立，参考年份与给定段落一致；对象指代需以该段语境为限。'),
 (369,'issue','passage','C4H9OH','C4H9','参考在 C4H9 处截断材料的 C4H9OH，化学式不完整，不能把截取位置匹配当语义通过。'),
 (371,'hold','question','Chanzo cha hedhi','kijiyai kilichokomaa','问题涉及月经原因，材料含生理机制说明；斯瓦希里语细节与医学真实性需要可靠来源核对，不仅凭字符串匹配通过。'),
 (372,'issue','passage','Mifano ya kale kabisa iligunduliwa Olduvai','Olduvai','斯瓦希里语材料说一些最古老例子发现于 Olduvai，不等于一般意义上的技术历史必然起源于此；需收窄题意。'),
]


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 samples={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 names=('random_master_round2_direct_review_20261121_v0_1','ai_semantic_review_round2_20261122_v0_1','ai_semantic_review_vitaminc_20261122_v0_1','ai_semantic_review_code_20261122_v0_1','ai_semantic_review_produce_20261122_v0_1','ai_semantic_review_squad_20261122_v0_1','ai_semantic_review_choice_20261122_v0_1')
 previous={r['round2_review_item'] for n in names for r in map(json.loads,(ROOT/'outputs/data_audits'/n/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
 if len(DATA)!=len({x[0] for x in DATA}):raise ValueError('duplicate item')
 rows=[];holds=[]
 for item,status,field,quote,ref_quote,finding in DATA:
  r=samples[item];z=r['record'];inp=z['input']
  if item in previous or quote not in inp[field]:raise ValueError(f'wrong item or anchor {item}')
  if z['function_id']=='multiple_choice':
   ref_pointer='/reference/answer_id'; ref_text=z['reference']['answer_id']
  elif z['function_id']=='answer_from_given_passage' and z['source']['dataset_id']=='tydiqa_primary':
   ref_pointer='/reference/output_text';ref_text=z['reference']['output_text']
  else:raise ValueError('unexpected source or function')
  if ref_quote not in ref_text:raise ValueError(f'reference anchor missing {item}')
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],'source_sha256':r['source_sha256'],
            'source_line_1based':r['source_line_one_based'],'sample_id':r['sample_id'],
            'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  rows.append({**identity,'review':{'status':status,'review_scope':'任务、材料、参考和语义范围',
               'finding':finding,'anchors':[{'pointer':'/input/'+field,'quote':quote},{'pointer':ref_pointer,'quote':ref_quote}],
               'recommended_action':'修订含糊题目或参考；保留多解与未核实内容的状态'},
               'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
               'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
  if status!='conditional_consistent':holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.multilingual_review_',dir=OUT.parent) as d:
  stage=Path(d);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
     'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(x['review']['status'] for x in rows)),
     'counts_by_operation_status':{'/'.join(k):v for k,v in Counter((x['operation'],x['review']['status']) for x in rows).items()},
     'outputs':{x:BASE['digest'](stage/x) for x in ('reviews.jsonl','semantic_hold_keys.jsonl')},
     'limits':['One AI reviewer; no independent cross-check.',
               'Multilingual interpretation and medical content may need further review.',
               'Comparison is against provided passages; external facts are not established.',
               'Rights, privacy and split isolation are unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'review_count':len(rows),'hold_count':len(holds),'counts_by_status':m['counts_by_status'],'operations':m['counts_by_operation_status']},ensure_ascii=False))

if __name__=='__main__':main()

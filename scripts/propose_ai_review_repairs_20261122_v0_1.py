#!/usr/bin/env python3
"""Write transparent, unapproved repair proposals for directly reviewed rows."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,runpy,tempfile

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'data/processed/ai_review_repair_drafts_20261122_v0_1'
REVIEWS=[ROOT/'outputs/data_audits/ai_semantic_review_round2_20261122_v0_1/reviews.jsonl',
         ROOT/'outputs/data_audits/ai_semantic_review_vitaminc_20261122_v0_1/reviews.jsonl']

# item, change type, old substring/label, proposed value, reason
PROPOSALS=[
 (194,'change_reference','helping assistance',"So, if he wants to pee or poo, he needs the teacher's help.",'去除不自然的 helping assistance，保留需要教师帮助的意思。'),
 (196,'change_reference','nonalignment','Under Tito, Yugoslavia adopted a policy of neutrality in the Cold War.','去除无依据的术语替换，保留 neutrality；仅调整大小写。'),
 (197,'change_reference','a training ground','The depot also serves as a large training ground for service members.','保留规模 large，原句没有明显主观措辞需要删除。'),
 (202,'change_reference','have children','If you want to become pregnant, ask your doctor for advice.','保留想怀孕及向医生咨询，避免变成泛指生育或抚养孩子。'),
 (205,'change_reference','part of the Sun-Times',"It is the Sun-Times Media Group's flagship newspaper.",'保留旗舰报纸与集团之间的关系。'),
 (206,'change_reference','However, she left','For unknown reasons, Tosca rejected her cubs and left them on a rock in the polar bear enclosure.','补回原因未知、Tosca 和拒绝幼崽，去除无依据的转折词。'),
 (207,'change_reference','team then moved','In 1976, the team moved to Denver, Colorado, and became the Colorado Rockies.','补回年份；team 对 franchise 的转述可继续复核。'),
 (210,'change_reference','particular genus of turtles',"The name 'Chelonia' comes from the Greek word 'chelone', meaning turtle. The Greek word 'chelys', meaning tortoise, is also used in scientific names of chelonians.",'补回原文两组词源及其用途。'),
 (212,'change_reference','design improves','As a result, this design improved the safety of the SCWR.','原句语法可接受，保留过去时。'),
 (214,'change_reference','forgot about it','I had forgotten her until you mentioned her.','保留女性代词和先后关系。'),
 (216,'change_reference',"you'il",'You will need all your strength to undergo the transformation.','修复拼写并保留 transformation 的宽泛含义。'),
 (218,'change_reference','have also been identified','Several shortcomings were identified in monitoring, control and surveillance.','去掉新增的 also 并保留 surveillance。'),
 (219,'change_reference',"what he's capable of and I don't",'I know my son. I know what he can and cannot do.','保留知道儿子能做和不能做的事。'),
 (220,'change_reference','own idiolect','Remember that everyone is perfectly literate in their own dialect.','保留 dialect 并修复 literated。'),
 (221,'change_reference','house is impounded','Whenever a home goes into foreclosure, it affects everyone living around it.','保留 foreclosure 的法律情境和影响周围居民。'),
 (325,'judge_label','entailment','neutral','厨师谈论番茄不能必然推出曾用番茄烹饪。'),
 (328,'judge_label','contradiction','neutral','吃冰淇淋和牵手不排斥踢球，父子关系也缺证据。'),
 (329,'judge_label','contradiction','neutral','卖画不排除也卖马车服务，街道也可能在画廊前。'),
 (417,'judge_label','refuted','not_enough_information','证据只说湖人对热火，不排除湖人对国王的连续转播。'),
 (418,'judge_label','refuted','not_enough_information','rock 并不排斥 alternative rock；缺少更细类型说明。'),
 (428,'judge_label','supported','not_enough_information','个体家族血统不能确定整个姓氏起源或类别。'),
 (436,'judge_label','refuted','not_enough_information','篮球生涯不排除拳击生涯。'),
 (438,'judge_label','refuted','not_enough_information','获奖信息不说明是否有诗作。'),
 (443,'judge_label','refuted','not_enough_information','摔角头衔不排除举办演唱会。'),
 (448,'choose_contract','B',{'accepted_outcomes':['insufficient_evidence'],'reason':'材料未给 Sum 41 的专辑数量，无法仅凭材料比较。'},'在评分合同允许弃答时，可把信息不足设为可接受结果；不得无条件沿用 B。'),
]


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 sample={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 reviewed={r['round2_review_item']:r for p in REVIEWS for r in map(json.loads,p.read_text(encoding='utf-8').splitlines())}
 if len(PROPOSALS)!=len({x[0] for x in PROPOSALS}):raise ValueError('duplicate proposals')
 rows=[]
 for item,kind,old,new,reason in PROPOSALS:
  r=sample[item]; z=r['record']; review=reviewed[item]
  if review['review']['status'] not in {'issue','hold'}:raise ValueError(f'not held: {item}')
  if kind=='change_reference':
   path='/reference/edited_text'; current=z['reference']['edited_text']
  elif kind=='judge_label':
   path='/reference/label'; current=z['reference']['label']
  elif kind=='choose_contract':
   path='/reference/answer_id'; current=z['reference']['answer_id']
  else:raise ValueError('unknown repair type')
  if old not in current:raise ValueError(f'old reference anchor missing: {item}')
  rows.append({'round2_review_item':item,'sample_id':r['sample_id'],'source_path':r['source_path'],
               'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
               'proposed_type':kind,'reference_pointer':path,'original_value':current,'proposed_value':new,
               'reason':reason,'review_status':'draft_same_ai_reviewer_not_independent',
               'automatic_application':False,'approval_for_training_or_test':False})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.repair_drafts_',dir=OUT.parent) as d:
  stage=Path(d); BASE['write_jsonl'](stage/'proposed_repairs.jsonl',rows)
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'repair_proposals_only_not_applied_or_approved',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'review_file_sha256':[BASE['digest'](p) for p in REVIEWS],
     'script_sha256':BASE['digest'](Path(__file__)),'proposal_count':len(rows),
     'counts_by_type':dict(Counter(x['proposed_type'] for x in rows)),
     'outputs':{'proposed_repairs.jsonl':BASE['digest'](stage/'proposed_repairs.jsonl')},
     'limits':['Drafts share a reviewer with the initial judgments; no independent review.',
               'Source rights, privacy, splits, and task contracts remain unresolved.',
               'Choice abstention requires explicit contract change before use.',
               'No original row, upstream label, or training data is modified.']}
  (stage/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  stage.rename(OUT)
 print(json.dumps({'proposal_count':len(rows),'counts_by_type':m['counts_by_type']},ensure_ascii=False))

if __name__=='__main__':main()

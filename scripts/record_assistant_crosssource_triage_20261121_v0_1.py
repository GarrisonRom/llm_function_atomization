#!/usr/bin/env python3
"""Record one assistant's direct triage of 18 protected input-snippet pairs.

These observations do not modify the exclusion overlays or assert that any
entire task is independent. Inputs were deliberately inspected; answers and
reference annotations were not read.
"""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp/crosssource_higher_overlap_contexts_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/assistant_crosssource_triage_20261121_v0_1'
# Ordered as the frozen snippet extraction: first left/right sample suffixes,
# observation category, and evidence-bounded explanation.
OBS=[
('12444','291','substantive_shared_wording','双方片段都解释温室气体并含同一段辐射描述。多个锚点彼此重叠，不能当作 12 处独立证据；材料可能共享来源或复制措辞，但任务是否相同尚未审全。'),
('4027','4716','shared_institution_name','双方均提美国国家海洋和大气管理局；左侧讨论研究经历，右侧讨论冬季天气预测，仅凭机构名不能确认为同一材料。'),
('4027','1992','shared_institution_name','双方出现同一机构名称，左侧与研究经历有关，右侧讨论再次寻找某对象；当前片段不足以确认为同一材料。'),
('10372','1734','shared_institution_name','片段共同提到马萨诸塞大学；左侧为教师经历，右侧涉及学生及转学，机构重合本身不能证明材料相同。'),
('9485','1734','shared_institution_name','片段共同提到同一大学校区；左侧为经济学者任职，右侧是转学与人物证词，不能凭名称判为同一题。'),
('13154','3006','shared_institution_name','双方共有 NOAA 机构名称；局部上下文分别为研究经历与飓风飞机救援，尚无相同材料的依据。'),
('894','388','shared_institution_name','双方出现国际移民组织名称；左侧报道地中海死亡人数，右侧提乌克兰入侵后的情形，不能仅凭机构名确认重复。'),
('2058','388','shared_institution_name','双方出现国际移民组织名称；左侧为地中海救援新闻，右侧为另一情境，机构相同不足以证明来源相同。'),
('2550','388','shared_institution_name','双方匹配国际移民组织名称；一侧讲地中海移民，另一侧讲乌克兰情形，当前片段仅构成机构重叠。'),
('11557','2028','shared_institution_name','双方匹配美国国立卫生研究院名称；左侧为基金资助列表，右侧讨论神经科学研究资助，不能仅凭机构名确认重复。'),
('9659','2736','shared_institution_name','双方匹配联合国人道事务协调机构名称；一侧描述机构位置，另一侧转述地震信息，材料关系仍须整篇核查。'),
('14167','66','possible_shared_person_and_topic','双方片段均涉及 Zhou、家人财富和政治局常委相关描述；有同一人物或事件的可能，现有上下文不足以断定完整来源是否重复。'),
('13241','2616','shared_institution_name','共同片段为内布拉斯加大学奥马哈校区；上下文分别涉及院长经历和体育场建设，仅名称重合。'),
('17211','4590','shared_institution_name','双方共有得克萨斯大学奥斯汀分校名称；片段分别涉及工程学习和药学意见，不能仅凭机构名断定相同来源。'),
('16023','276','shared_institution_name','共同文字是哥伦比亚大学研究生项目名称前缀；一侧为电影项目，另一侧为新闻学院，前缀重合不足以证明同题。'),
('12984','858','generic_role_phrase','共同片段是 senior vice president and director 职务短语，片段中的人物和机构背景不同；常见职务表述不证明重复。'),
('18257','2376','shared_institution_name','双方出现美国过敏与传染病研究机构名称；一个描述机构任职、一个讨论艾滋病研究，机构名不足以确认相同材料。'),
('18560','4044','shared_institution_name','双方出现联合国大会名称；局部事件及年份不同，仅该公共机构名称的重复不足以确认同源。'),
]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 m=json.loads((SRC/'manifest.json').read_text(encoding='utf8'))
 if sha(SRC/'snippets.jsonl')!=m['snippets_sha256']:raise ValueError('snippet checksum mismatch')
 rows=[json.loads(x) for x in (SRC/'snippets.jsonl').read_text(encoding='utf8').splitlines()]
 if len(rows)!=len(OBS):raise ValueError('unexpected selected pair count')
 out=[]
 for r,(left,right,status,reason) in zip(rows,OBS):
  first=r['evidence'][0]
  if not first['left_sample_id'].endswith(':'+left) or not first['right_sample_id'].endswith(':'+right):
   raise ValueError('source pair order mismatch')
  anchors=[]
  for e in r['evidence']:
   if e['anchor'] not in e['left_context'] or e['anchor'] not in e['right_context']:
    raise ValueError('anchor context mismatch')
   if hashlib.sha256(e['anchor'].encode('utf8')).hexdigest()!=e['anchor_sha256']:
    raise ValueError('anchor hash mismatch')
   anchors.append({'left_sample_id':e['left_sample_id'],'right_sample_id':e['right_sample_id'],
                   'shared_normalized_anchor':e['anchor'],'anchor_sha256':e['anchor_sha256']})
  out.append({'left_dataset':r['left_dataset'],'left_group':r['left_group'],
   'right_dataset':r['right_dataset'],'right_group':r['right_group'],
   'distinct_matching_anchor_count':r['distinct_matching_anchor_count'],
   'reviewer':'current_assistant_direct_single_review','review_scope':'input_snippets_only_not_full_documents',
   'observation':status,'reason':reason,'checked_anchors':anchors,
   'disposition':'retain_existing_triage_overlay_pending_full_group_decision',
   'final_test_eligibility_established':False})
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in out)
 meta={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'single_assistant_input_snippet_triage',
   'reviewer':'current_assistant_direct_single_review','records':len(out),
   'observation_counts':dict(Counter(x['observation'] for x in out)),
   'source_snippets_sha256':sha(SRC/'snippets.jsonl'),'script_sha256':sha(Path(__file__)),
   'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
   'protected_access':'Assistant inspected selected protected input snippets; no protected reference answers or source annotation files were opened.',
   'limitations':['These are 18 convenience-selected group pairs with at least two anchors, not a representative sample.',
      'Overlapping anchors are not independent observations.',
      'Shared institution or job title alone is not proof of duplication; full documents were not reviewed.',
      'The other 151 group pairs are not reviewed here.',
      'No exclusion overlay was automatically relaxed or changed.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(out),'observations':meta['observation_counts']},ensure_ascii=False))
if __name__=='__main__':main()

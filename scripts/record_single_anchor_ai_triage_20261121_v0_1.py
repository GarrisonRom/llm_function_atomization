#!/usr/bin/env python3
"""Record current assistant's direct review of 151 input-side overlap snippets.

Every reason below was authored after reading the corresponding contexts.
This does not alter the quarantine overlays or establish full-document
independence. The indexed input excerpts are stored separately in tmp.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp/crosssource_single_anchor_contexts_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/assistant_single_anchor_triage_20261121_v0_1'

# Format: index -> (observation class, contextual rationale). These are scoped
# observations of excerpts, not determinations that full source groups differ.
O={
0:('generic_wording','共同短语是询问是否继续；一边讨论寻找地址，一边询问酒店预订。'),
1:('generic_wording','共同短语是请求更多信息；一边涉及某人，一边询问娱乐场所。'),
2:('shared_institution','两边出现社会保障机构；一边讨论福利字母代码，另一边讨论医疗保险。'),
3:('generic_wording','共同短语是对更多信息感兴趣；一边调查照护事件，一边讨论文化偏好。'),
4:('shared_institution','均提国际移民组织；一边涉及意大利移民数据，另一边是乌克兰战争难民。'),
5:('shared_institution','均出现消费品安全委员会；一边为滑板召回，另一边询问该机构性质。'),
6:('generic_question','共有比较提问开头，问题分别是公寓类型与质量单位。'),
7:('generic_question','共有比较提问开头，问题分别是公寓类型与护照种类。'),
8:('generic_question','共有比较提问开头，问题分别是公寓类型与红白葡萄酒。'),
9:('generic_question','共有比较提问开头，问题分别是公寓类型与几何图形。'),
10:('generic_question','共有比较提问开头，问题分别是公寓类型与素食类别。'),
11:('shared_institution','均提国际移民组织；局部一边是利比亚迁徙数据，另一边是乌克兰难民。'),
12:('shared_topic_or_event','均提美国在阿富汗的军事行动；一边是喀布尔袭击伤亡，另一边是政府政策。'),
13:('generic_question','共有比较提问开头，主题分别是头皮屑与句型。'),
14:('shared_institution','均提国际移民组织；一边统计地中海死亡人数，另一边是乌克兰难民。'),
15:('shared_institution','均提国际移民组织；一边是意大利抵达人数，另一边是乌克兰难民。'),
16:('generic_role_or_place','共同文字是美国总统职位；一边为政策辩论，另一边询问行政部门职称。'),
17:('generic_role_or_place','共同文字涉及美国总统职称；局部一边为政策辩论，另一边为副总统履历。'),
18:('generic_wording','共同短语是理解差异；一边比较价格与价值，另一边讨论惩罚和报复。'),
19:('shared_institution','均提国际移民组织；局部一边是地中海死亡人数，另一边是乌克兰难民。'),
20:('generic_wording','共同短语是提示注意；一边讨论药物停售，另一边讨论饮用水。'),
21:('generic_question','共有比较提问开头，问题分别是养老照护与质量单位。'),
22:('generic_question','共有比较提问开头，问题分别是养老照护与护照种类。'),
23:('generic_question','共有比较提问开头，问题分别是养老照护与红白葡萄酒。'),
24:('generic_question','共有比较提问开头，问题分别是养老照护与几何图形。'),
25:('generic_question','共有比较提问开头，问题分别是养老照护与素食类别。'),
26:('generic_question','共有比较提问开头，问题分别是医生类型与质量单位。'),
27:('generic_question','共有比较提问开头，问题分别是医生类型与护照种类。'),
28:('generic_question','共有比较提问开头，问题分别是医生类型与红白葡萄酒。'),
29:('generic_question','共有比较提问开头，问题分别是医生类型与几何图形。'),
30:('generic_question','共有比较提问开头，问题分别是医生类型与素食类别。'),
31:('generic_question','共有比较提问开头，主题分别是文凭学位与句型。'),
32:('generic_question','共有比较提问开头，问题分别是感冒流感与质量单位。'),
33:('generic_question','共有比较提问开头，问题分别是感冒流感与护照种类。'),
34:('generic_question','共有比较提问开头，问题分别是感冒流感与红白葡萄酒。'),
35:('generic_question','共有比较提问开头，问题分别是感冒流感与几何图形。'),
36:('generic_question','共有比较提问开头，问题分别是感冒流感与素食类别。'),
37:('generic_question','共有优缺点提问措辞，比较对象是核能与汇票。'),
38:('generic_wording','共有正在做某事的短语，一边讨论兴趣，一边讨论让人害怕的行为。'),
39:('shared_institution','均提医疗保险和医疗补助服务中心，局部分别为个案沟通与项目说明。'),
40:('generic_question','共有比较问题句式，主题分别是奶油种类与质量单位。'),
41:('generic_question','共有比较问题句式，主题分别是奶油种类与句型。'),
42:('generic_question','共有比较问题句式，主题分别是奶油种类与网络协议。'),
43:('generic_question','共有比较问题句式，主题分别是奶油种类与护照种类。'),
44:('generic_question','共有比较问题句式，主题分别是奶油种类与红白葡萄酒。'),
45:('generic_question','共有比较问题句式，主题分别是奶油种类与家庭电压。'),
46:('generic_question','共有比较问题句式，主题分别是奶油种类与几何图形。'),
47:('generic_question','共有比较问题句式，主题分别是奶油种类与素食类别。'),
48:('shared_institution','均提国际移民组织；局部分别为意大利抵达数据与乌克兰难民。'),
49:('generic_question','共有比较问题开头；对象分别是 halt/hass 与 HTTP/HTTPS。'),
50:('generic_wording','共同文字是服务结束时询问其他需求，一边是餐馆评论，一边是订餐对话。'),
51:('generic_wording','共同文字是服务结束时询问其他需求，一边是餐馆评论，一边是预订对话。'),
52:('generic_wording','共同文字是有很多可选事物，一边指校园食品，一边指市中心活动。'),
53:('generic_role_or_place','共同文字是创始成员短语；人物分别与学校图书馆和乐队有关。'),
54:('generic_role_or_place','共同提及刚果民主共和国；一边为书籍内容，另一边是河流行程。'),
55:('shared_topic_or_event','均出现格莱美提名；局部涉及不同作品及年份。'),
56:('shared_institution','均提摇滚名人堂；局部分别涉及不同乐队及人物。'),
57:('shared_institution','均提伦敦政治经济学院；局部分别为经济学者任职与歌手学习经历。'),
58:('shared_topic_or_event','均出现格莱美提名；局部一边是制作人经历，另一边是作品提名。'),
59:('generic_role_or_place','共有位于某大学的句式；学校分别为明斯特与剑桥。'),
60:('generic_role_or_place','共有“国家东南部”措辞；局部分别讨论历史地理和工厂选址。'),
61:('generic_wording','共有硕士毕业措辞；局部的专业和人物不同。'),
62:('shared_topic_or_event','两边均提同一部蝙蝠侠与超人电影；一边概述上映，一边讨论客串传闻。'),
63:('shared_institution','均提美国农业部；局部分别讨论食品安全任职和食品价格。'),
64:('shared_institution','均提美国犹太人联合分配委员会；一边为建筑支持者，一边为救援机构列表。'),
65:('shared_named_person','均提南非总统 Jacob Zuma；局部分别为世界杯活动与移民冲突应对。'),
66:('shared_topic_or_event','均提 9/11 袭击；局部分别为度假区客流与阿富汗行动。'),
67:('shared_institution','均提美国众议院；局部分别为竞选与议长任职。'),
68:('shared_institution','均提伦敦警察机构；局部分别为执法政策与报警响应。'),
69:('generic_wording','共同为枪击发生后的时序短语；两边局部人物与事件背景不同。'),
70:('generic_role_or_place','共有“州和哥伦比亚特区”短语；局部机构覆盖范围与大麻企业背景不同。'),
71:('generic_role_or_place','共有“州和哥伦比亚特区”短语；局部分别为机构覆盖范围和最低工资。'),
72:('shared_institution','均提 NOAA；一边为学校教育活动，一边为冬季天气预测。'),
73:('shared_institution','均提 NOAA；一边为学校活动，一边为沉船调查。'),
74:('shared_institution','均提 NOAA；一边为学校活动，一边为飓风飞机救援。'),
75:('generic_role_or_place','共同为国家其他地区的短语；一边谈报纸，一边谈弗吉尼亚历史。'),
76:('shared_institution','均提麻省理工学院；局部分别为学历和校园警察遇袭。'),
77:('shared_institution','均提加州大学洛杉矶分校；局部分别为科研经历与遇难者学历。'),
78:('generic_role_or_place','共同为美国和加拿大的地域短语；局部分别为巡演与野牛纪录片。'),
79:('shared_institution','均提美国国立卫生研究院；局部分别涉及心肌研究与神经科学资助。'),
80:('generic_role_or_place','均提纽约州威彻斯特县；局部分别涉及出版机构土地与婚姻登记。'),
81:('partial_entity','共有全国妇女委员会名称的一部分；局部分别是美国与新西兰组织。'),
82:('generic_wording','共同为获得批准和支持的短语；局部分别是教会与联邦政府。'),
83:('generic_wording','共同为基金会和慈善组织的短语；局部基金会名称不同。'),
84:('shared_institution','均提南加州大学；局部分别是工程顾问委员会与社会学教授。'),
85:('partial_entity','共同片段为加州大学名称前缀；局部分别为戴维斯与伯克利。'),
86:('shared_topic_or_event','均提 NBA；局部分别描述波士顿教练和湖人球员。'),
87:('generic_role_or_place','共有美国总统职位短语；一边讨论权力，一边讨论待人态度。'),
88:('generic_role_or_place','共有美国总统职位短语；局部分别讨论总统权力和政策观点。'),
89:('shared_institution','均提北卡罗来纳大学医学院；局部为两名不同医师的经历。'),
90:('shared_institution','均提美国精神医学协会；局部分别讨论历史分类和某术语的诊断地位。'),
91:('shared_institution','均提南加州大学；局部一边列举受访地点，另一边引述法学院人士。'),
92:('shared_topic_or_event','均提珍珠港袭击；局部分别是电视剧题材与军舰伤亡。'),
93:('shared_institution','均提南加州大学；局部分别为名单与社会学者受访。'),
94:('generic_role_or_place','共有众议院片语；局部一边是菲律宾广播案，另一边是日本议题决议。'),
95:('generic_role_or_place','共有总裁兼首席执行官职位词；局部组织与人物不同。'),
96:('generic_role_or_place','共有证券交易委员会名称；一边为网络公司资本申请，另一边为美国公司申报。'),
97:('generic_role_or_place','共有总裁兼首席执行官职位词；局部人物及组织不同。'),
98:('shared_topic_or_event','均出现电气与电子工程；局部分别为课程列表与计算机学科背景。'),
99:('generic_wording','共有位于工业区的措辞；局部分别为东洛杉矶商店与圣塔芭芭拉酒庄。'),
100:('partial_entity','共同为美国某部门的名称前缀；局部分别为国务院与司法部。'),
101:('shared_institution','均提联合国大会；局部分别为人权宣言与核试验禁令条约。'),
102:('shared_topic_or_event','均提儿科、妇产科；局部分别为住院医师项目和家庭医生培训。'),
103:('generic_wording','共同为对一项共谋罪认罪的短语；局部案件和犯罪类型不同。'),
104:('generic_role_or_place','共有总裁兼首席执行官职位词；局部人物与组织不同。'),
105:('generic_role_or_place','共有总裁兼首席执行官职位词；局部人物与组织不同。'),
106:('shared_institution','均提加州大学洛杉矶分校；局部分别为教授任职与遇难者学历。'),
107:('generic_wording','共有筹款组织的短语；局部用途分别为蚊帐与教育。'),
108:('generic_wording','共有国际关系学位短语；局部为不同人物和不同大学。'),
109:('partial_entity','共同片段为加州大学名称前缀；局部分别为洛杉矶与伯克利。'),
110:('shared_institution','均提香港中文大学；局部分别为艺术院系任职与政治评论。'),
111:('generic_wording','共同短语表示没有理由不能；局部分别为虚构人物繁殖与餐馆菜单。'),
112:('partial_entity','共有国际机构主席的短语；局部机构分别是管理研究组织与人道组织。'),
113:('shared_institution','均提南加州大学；局部分别为大学名单与法学人士。'),
114:('shared_institution','均提南加州大学；局部分别为大学名单与社会学家。'),
115:('generic_role_or_place','共有执行副总裁兼首席职务短语；局部一边为人事，一边为法律顾问。'),
116:('partial_entity','共同为大学教授措辞；局部分别是卡尔加里和加州大学。'),
117:('shared_institution','均提美国疾控中心；局部分别为流感趋势项目与脊髓灰质炎。'),
118:('shared_institution','均提美国疾控中心；局部分别为流感趋势项目与饮酒定义。'),
119:('shared_institution','均提美国疾控中心；局部分别为流感趋势项目和儿童相关统计。'),
120:('shared_institution','均提美国疾控中心；局部分别为流感趋势项目与麻疹基因型。'),
121:('shared_institution','均提国际刑事法院；局部分别为工作经历与巴勒斯坦成员资格。'),
122:('partial_entity','共有高级专员及人权措辞；局部分别是机构和专员对救援计划的评论。'),
123:('shared_institution','均提麻省理工学院；局部分别为学历与校园警察遇袭。'),
124:('partial_entity','共有北卡罗来纳大学名称前缀；局部涉及不同校区或医学院。'),
125:('generic_wording','共有提高对重要性的认识短语；局部分别为营养与家庭暴力预防。'),
126:('shared_topic_or_event','均提 UFC；局部分别为选手经历和综合格斗产业变化。'),
127:('generic_wording','共有在美国开展研究的短语；局部分别为临床试验与饮食成本研究。'),
128:('partial_entity','共有北卡罗来纳大学名称前缀；局部分别为夏洛特校区和医学院。'),
129:('generic_wording','共有制造某种印象的短语；局部分别为政治人物和极端组织宣传。'),
130:('generic_role_or_place','共同为美国和加拿大的地域短语；局部分别为舞蹈巡演与野牛纪录片。'),
131:('shared_institution','均提美国国立卫生研究院；局部分别为研究资助与神经科学培训资助。'),
132:('partial_entity','共有大学教授短语；局部分别为马萨诸塞与密歇根大学。'),
133:('partial_entity','共有大学教授短语；局部分别为马萨诸塞大学与加州大学伯克利分校。'),
134:('partial_entity','共有大学教授短语；局部分别为马萨诸塞大学与北卡罗来纳大学医学院。'),
135:('shared_institution','均提麻省理工学院；局部分别为研究所和校园警察遇袭。'),
136:('generic_wording','共有十九世纪后半叶的时间短语；局部分别为绘画和旅行社历史。'),
137:('generic_wording','共有担心某事影响的短语；局部分别为企业并购和移民庇护所。'),
138:('generic_role_or_place','共有首席执行官职位短语；局部机构与人物不同。'),
139:('generic_wording','共有被描述为最大规模的短语；局部分别为艺术活动与泄密。'),
140:('shared_institution','均提日内瓦的联合国机构；局部分别为展览与外交官。'),
141:('partial_entity','共有国际联合会名称前缀；局部是景观建筑师与红十字组织。'),
142:('shared_institution','均提加州大学河滨分校；局部分别为访问科学家与学生经历。'),
143:('shared_institution','均提加州大学河滨分校；局部涉及不同人的工作和学习经历。'),
144:('shared_institution','均提加州大学欧文分校；局部分别是心理学学历与社会学教授。'),
145:('generic_role_or_place','共有某中心执行主任的职位前缀；局部为不同研究中心。'),
146:('partial_entity','共有国际机构主席短语；局部机构分别为新兴市场和人道援助组织。'),
147:('shared_institution','均提联合国大会；局部分别为接纳成员决议与核试验禁令条约。'),
148:('shared_institution','均提南加州大学；局部分别为意大利语电影学习经历与法学人士。'),
149:('shared_institution','均提南加州大学；局部分别为意大利语电影学习经历与社会学者。'),
150:('partial_entity','共有北卡罗来纳大学下属学校名称前缀；局部分别是艺术学院和医学院。'),
}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 m=json.loads((SRC/'manifest.json').read_text(encoding='utf8'))
 if sha(SRC/'snippets.jsonl')!=m['snippets_sha256']:raise ValueError('snippet checksum mismatch')
 rows=[json.loads(line) for line in (SRC/'snippets.jsonl').read_text(encoding='utf8').splitlines()]
 if set(O)!=set(range(len(rows))) or len(rows)!=151:raise ValueError('incomplete indexed observations')
 out=[]
 for r in rows:
  idx=r['review_index_0based'];category,reason=O[idx];e=r['evidence'][0]
  if e['anchor'] not in e['left_context'] or e['anchor'] not in e['right_context']:
   raise ValueError('anchor absent in excerpt')
  if hashlib.sha256(e['anchor'].encode('utf8')).hexdigest()!=e['anchor_sha256']:
   raise ValueError('anchor hash mismatch')
  out.append({'review_index_0based':idx,'left_dataset':r['left_dataset'],'right_dataset':r['right_dataset'],
   'left_group':r['left_group'],'right_group':r['right_group'],
   'left_sample_id':e['left_sample_id'],'right_sample_id':e['right_sample_id'],
   'shared_anchor_sha256':e['anchor_sha256'],'observation':category,'reason':reason,
   'reviewer':'current_assistant_direct_single_review',
   'review_scope':'single matching 32-character anchor and up to 96 context characters on each side',
   'disposition':'retain_all_existing_quarantine_overlays','independence_established':False})
 body=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in out)
 meta={'created_utc':datetime.now(timezone.utc).isoformat(),
  'status':'single_assistant_protected_input_snippet_review_not_full_document_comparison',
  'records':len(out),'observation_counts':dict(Counter(x['observation'] for x in out)),
  'source_snippets_sha256':sha(SRC/'snippets.jsonl'),'script_sha256':sha(Path(__file__)),
  'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
  'protected_access':'Assistant read 151 selected input excerpts; extraction parsed combined source records but emitted input fields only. Wiki after-texts and separate annotation files were not opened.',
  'limitations':['One assistant, one selected anchor per pair; interpretation can be wrong.',
   'Short excerpts do not establish or rule out full-document or task overlap.',
   'Shared wording or entities are not proof of leakage; no quarantine decision was relaxed.',
   'Not a comparison with all historical training or validation datasets.',
   'No protected answer reference was exposed in the extracted snippets or used for score-contract calibration.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(out),'observation_counts':meta['observation_counts']},ensure_ascii=False))
if __name__=='__main__':main()

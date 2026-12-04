#!/usr/bin/env python3
"""Record the assistant's limited review of 15 multilingual Wiki pairs.

Pair inspection is restricted to the visible change. No source instruction,
translation-quality assurance or external fact checking is inferred.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST=ROOT/'outputs/data_audits/assistant_multilingual_wikiedits_review_20261121_v0_1'
# expected id, language, local category, observation, uncertainty, quote anchors
REVIEWS=[
('2494','german','language_quality_concern','修改把以 Dieser Limesabschnitt 开头的一句在 Nordsee 后断开，前半句似乎缺少谓语；原句的 wurde vorrangig 移到下一句。','只就可见语法结构提出疑点；具体修订目的未知。',[('before','Nordsee, wurde vorrangig'),('after','Nordsee. Er wurde vorrangig')]),
('2777','german','fact_omission','删除 ebenda，前文出生地是 Nürnberg；该词原来把死亡地点指回同一地点。','如果修改任务要求保留人物信息，死亡地点不能无故丢失；地名事实未外部核验。',[('before','† 23. Juni 2004 ebenda'),('after','† 23. Juni 2004')]),
('1574','german','truncation','后文在 Pfarrerstochter- und 处截断，原文中有关妻子和 Nietzsche 母亲的内容不见。','可见版本是片段不足；不判断这是上游编辑、提取还是对齐所致。',[('before','die Mutter Friedrich Nietzsches'),('after','Pfarrerstochter- und')]),
('2538','german','reference_resolution_uncertain','把 deren 改为 dessen；这会影响相关从句代词可能指向的名词。','需结合完整德语上下文判断指代及是否为修正；不据此确认法律事实。',[('before','deren Recht- und Gesetzmäßigkeit'),('after','dessen Recht- und Gesetzmäßigkeit')]),
('2694','german','wording_change','将 großteils 改为 großenteils，局部均可表达“大部分”。','对历史事件只作文本保留观察，历史事实未核验。',[('before','aber großteils von der Roten Armee'),('after','aber großenteils von der Roten Armee')]),
('21428','italian','wording_change','对 Luftwaffe 的描述和轰炸表述作改写，日期、城市及轴心国入侵的陈述仍可见。','不能由修辞相近断言全文历史事实准确；“名词解释”应结合原意和任务。',[('before','dalla Luftwaffe della Germania nazista'),('after','dalla Luftwaffe, le forze aeree della Germania nazista')]),
('22434','italian','quotation_change','将 cercà 改为 cercò，同时删除引语中一处省略号；这改变了引语的呈现。','动词拼写与原始引文准确性需分别核查；不能仅因语言更顺就默认引文保持不变。',[('before','cercà di incitare'),('after','cercò di incitare'),('before','farlo?...Voi'),('after','farlo? Voi')]),
('23053','italian','content_omission','后一版本删去对其作品“敏锐智慧”和论证的评价句，保留其他两类主题。','若任务要求全部语义保留，应指出删减；编辑者也可能有其他目的。',[('before','Alcune sue pubblicazioni testimoniano acuta intelligenza'),('after','i suoi interessi principali furono')]),
('20355','italian','content_omission','“哼唱并展示才华”的描述被缩短为工作时经常哼唱，原来展示才华的部分不再出现。','是否属于允许压缩要由任务决定；本轮没有对传记真实性核验。',[('before','canticchiare e far conoscere i suoi talenti'),('after','canticchiare spesso durante il lavoro')]),
('21304','italian','interpretation_change','原文含待澄清标记，后文把模糊片段改写成孩子将玩具从记忆中移除。','原句本身不清楚，不能断言新解释必错，也不能自动当作可靠的唯一修正。',[('before','{{da chiarire|da un bambino che cresce da un giocattolo.}}'),('after','se un bambino dovesse rimuoverlo dai suoi ricordi')]),
('25799','ukrainian','orthographic_change','一处 Проект 126-2 被改为 Проєкт 126-2；标识中的数字未变。','此为局部文字观察，不确认其他技术陈述或全文术语一致性。',[('before','Т-126-2 (Проект 126-2)'),('after','Т-126-2 (Проєкт 126-2)')]),
('26586','ukrainian','technical_meaning_uncertain','后文将 розніми фінішовані 换成 роз’єднувачі стабілізовані，并改写劳动成本措辞。','光纤连接器术语是否等价、是否改变技术含义需要相关语言及专业资料核实。',[('before','розніми фінішовані'),('after',"роз'єднувачі стабілізовані")]),
('27300','ukrainian','punctuation_change','删除 Водночас 后一处逗号；其余语句在可见对照中未见对应的大幅重写。','标点是否符合特定语言规范需进一步核查；不因此确认历史内容。',[('before','Водночас, ще з IX століття'),('after','Водночас ще з IX століття')]),
('28839','ukrainian','spacing_concern','改写总数表述时出现 у147 连写，147 和 142 两个数字仍保留。','仅就空格及数字保留作观察，不核验影片数量。',[('before','в 147 фільмах'),('after','у147 фільмах'),('after','142 —')]),
('25757','ukrainian','orthographic_change','移除了 Tва́нгсте 名称的引号和重音标记；前后均保留后面句号加 що 的片段。','不把原有标点疑点归因于这次编辑；名称的正确写法及来源未核实。',[('before','"Тва́нгсте". що'),('after','Твангсте. що')]),
]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 wiki=json.loads(SRC.read_text(encoding='utf8'))['wiki_source_pairs'][20:]
 if len(wiki)!=len(REVIEWS):raise ValueError('unexpected source count')
 out=[]
 for row,(expected,lang,category,observation,uncertainty,anchors) in zip(wiki,REVIEWS):
  if row['sample_id'].rsplit(':',1)[-1]!=expected or row['language_as_declared']!=lang:raise ValueError('ID or language mismatch')
  for field,quote in anchors:
   if quote not in row[field]:raise ValueError('quote missing: '+row['sample_id']+' '+quote)
  out.append({'sample_id':row['sample_id'],'operation':'change_source_pair',
   'language':lang,'page_group':row['page_group'], 'reviewer':'current_assistant_direct_single_review',
   'review_scope':'visible_local_change_only','category':category,'observation':observation,
   'uncertainty':uncertainty,'anchors':[{'field':f,'quote':q,'exact_match':True} for f,q in anchors],
   'edit_instruction':None,'rights_status':'pending','historical_independence_status':'not_established',
   'eligible_as_frozen_test':False})
 body=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in out)
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'reviewer':'current_assistant_direct_single_review',
    'source_sha256':sha(SRC),'script_sha256':sha(Path(__file__)),'records':len(out),
    'by_language':dict(Counter(r['language'] for r in out)),
    'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
    'limitations':['Single assistant, local visible changes only; language and domain judgments can be wrong.',
                   'No instruction was supplied for the source edits.',
                   'Quote presence does not verify interpretation.',
                   'Previously observed calibration, no eligibility for frozen independent test.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(out),'by_language':m['by_language']},ensure_ascii=False))
if __name__=='__main__':main()

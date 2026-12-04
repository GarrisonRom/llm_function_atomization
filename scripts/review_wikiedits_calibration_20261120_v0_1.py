#!/usr/bin/env python3
"""Record local observations on preselected WikiEdits calibration pairs."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp/wikiedits_calibration_material_20261120.json'
DEST=ROOT/'outputs/data_audits/wikiedits_calibration_assistant_review_20261120_v0_1'

OBSERVATIONS={
 'wikiedits_multigec:e97c87e8caa4:15538':
  ([('text','recognized as a leading figure'),('correction','Grishman is recognized in the field'),
    ('text','His ‘‘Proteus’’ system')],
   '后版本删除 leading figure 的程度信息，并把句尾保留为未完成的 His … system。是否允许删去评价性措辞取决于原始编辑目标；孤立片段需要更多上下文。',
   'uncertain'),
 'wikiedits_multigec:e97c87e8caa4:15448':
  ([('text','not a proper noun but rather an abbreviation'),('correction','not a proper noun, but an abbreviation')],
   '可见修改涉及措辞与标点；上游没有给出实际编辑指令，不能假定这是唯一正确语法答案。宗教和历史陈述未作事实核验。',
   'uncertain'),
 'wikiedits_multigec:e97c87e8caa4:17594':
  ([('text','color information can be obtained'),('correction','color information is obtained')],
   '修改将 can be obtained 改为 is obtained；如果合同要求保留可能性或条件，应检查这一语气变化，技术含义和原编辑意图未核验。',
   'uncertain'),
 'wikiedits_multigec:e97c87e8caa4:5293':
  ([('text','appointed von Hofe as a member'),('correction','appointed von Hofe, as a member')],
   '后版本在 appointed von Hofe 与 as a member 之间增加逗号；它是否符合该语境的风格和语法需英语审阅，不能由作者真实编辑直接推断一定更好。',
   'uncertain'),
 'wikiedits_multigec:e97c87e8caa4:9599':
  ([('text','the Dominican Republic and in every country in Central America'),
    ('correction','the Dominican Republic and every country in Central America'),('correction','Among them are articles entitled:')],
   '后版本删除并列成分前重复的 in，仍保留地区列表；节选以冒号结束而未包含后续列表，若要求完整文档编辑必须补足上下文。',
   'uncertain'),
 'wikiedits_multigec:e97c87e8caa4:13486':
  ([('text','there is no master database. Records are exchanged'),
    ('correction','there is no master database, records are exchanged')],
   '后版本用逗号连接两个独立分句，按常见正式英语规则构成 comma splice。若任务是修正语法，这个局部参考值得拒绝或修订；原始维基编辑指令未知。',
   'fail'),
 'wikiedits_multigec:e97c87e8caa4:9143':
  ([('text','DNA, RNA or proteins into cells.'),
    ('correction','Cells are typically electroporated in suspension using electroporation cuvettes.')],
   '后版本增添电穿孔方法的事实性句子。对只允许纠错并保留原意的假设任务，不能无依据添加该事实；这不说明维基编辑本身无效，外部事实未核验。',
   'uncertain'),
 'wikiedits_multigec:e97c87e8caa4:6437':
  ([('text','{{INR|73.4}}'),('correction','{{INR|73.4}}'),
    ('text','counselling via NGOs'),('correction','counseling via NGOs')],
   '片段含维基模板，两个版本都保留所示金额模板；counselling/counseling 可能是不同英语地区拼写，不能因不同于单一参考而失败。事实与模板完整性仍需复核。',
   'uncertain'),
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    if DEST.exists():raise FileExistsError('destination exists')
    data=json.loads(SRC.read_text(encoding='utf8'))
    records=data['records'];byid={x['metadata']['sample_id']:x for x in records}
    if len(byid)!=len(records) or set(OBSERVATIONS)!={x['metadata']['sample_id'] for x in records if x['metadata']['source_language_as_declared']=='english'}:
        raise ValueError('calibration ID mismatch')
    output=[]
    for sid,(anchors,note,subitem) in OBSERVATIONS.items():
        pair=byid[sid]['source_pair']
        for field,quote in anchors:
            if quote not in pair[field]:raise ValueError('literal anchor missing '+sid)
        output.append({'sample_id':sid,'source_language':'english','reviewer':'codex_assistant_single_pass',
          'scope':'partial_source_edit_observation_not_gold',
          'original_edit_instruction':'not_provided_by_source',
          'anchors':[{'field':field,'quote':quote} for field,quote in anchors],
          'observation':note,'proposed_scoped_status':subitem,'task_contract_confirmed':False,
          'external_fact_check':'not_done','independent_human_review':'pending','accepted_test':False})
    for x in records:
        m=x['metadata']
        if m['source_language_as_declared']=='english':continue
        output.append({'sample_id':m['sample_id'],'source_language':m['source_language_as_declared'],
          'reviewer':'not_assigned','scope':'not_semantically_reviewed',
          'original_edit_instruction':'not_provided_by_source',
          'observation':'待具有相应语言能力的独立审核者检查修改前后、任务目标及保留要求。',
          'proposed_scoped_status':'uncertain','task_contract_confirmed':False,
          'external_fact_check':'not_done','independent_human_review':'pending','accepted_test':False})
    DEST.mkdir(parents=True,exist_ok=False)
    with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for x in output:f.write(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n')
    with (DEST/'source_subset.json').open('xb') as f:f.write(SRC.read_bytes())
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'calibration_partial_assistant_observations_only',
       'selection':data['selection'],'english_partial_observations':len(OBSERVATIONS),
       'non_english_semantic_review_pending':len(records)-len(OBSERVATIONS),
       'non_english_languages':dict(Counter(x['metadata']['source_language_as_declared'] for x in records if x['metadata']['source_language_as_declared']!='english')),
       'independent_human_reviewed':0,'accepted_test':0,'source_subset_sha256':sha(SRC),
       'reviews_sha256':sha(DEST/'reviews.jsonl'),'script_sha256':sha(Path(__file__)),
       'warnings':['No original edit instruction available; do not treat revisions as verified task-answer pairs.',
          'Reference correctness, permissions, language competence, history overlap and complete semantic reviews remain unresolved.',
          'Selection size is not a population quality estimate.']}
    with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    print('SAVED',len(OBSERVATIONS),'ENGLISH_PARTIAL',len(records)-len(OBSERVATIONS),'OTHER_LANGUAGE_PENDING')

if __name__=='__main__':main()

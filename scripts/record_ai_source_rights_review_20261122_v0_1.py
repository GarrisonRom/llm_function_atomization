#!/usr/bin/env python3
"""Record evidence read from seven source cards, without granting permissions."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/data_audits/source_rights_ai_review_20261122_v0_1'
SNAP=OUT/'snapshots'

# family, card, repository revision, claimed terms, evidence quotes, reading, outstanding questions
DATA=[
 ('anli','data__raw__anli__README.md','8e4813d81f46d313dac7892e1c28076917cfcdf9','CC BY-NC 4.0',
  ['cc-by-nc-4.0','Attribution-NonCommercial'],
  '数据卡标记非商业许可；用户已允许收集非商业科研数据。再利用和改编仍应保留署名并遵循许可证的非商业等条件。',
  '卡片列有其他来源数据，底层材料权利、隐私和最终发布组合尚未逐项确认。'),
 ('coedit','data__raw__coedit__README.md','e9a255c33ef910bc33a9d2b522653fa87521583e','Apache-2.0',
  ['license: apache-2.0','due to licensing restrictions'],
  '公开版卡片声明 Apache-2.0，并明确部分受限数据没有收录；该声明不等于旧论文版中所有数据都能使用。',
  '逐样本上游语料、所用版本和发布归属仍须核查；公共许可不代替隐私与质量审核。'),
 ('snli','data__raw__snli__README.md','cdb5c3d5eed6ead6e5a341c8e56e669bb666725b','CC BY-SA 4.0',
  ['cc-by-sa-4.0','Each unique premise/caption shows up in only one split','Flickr 30k corpus'],
  '数据卡声明署名相同方式共享，并称原始划分的每个 premise 只出现在一个分区。',
  '应保留署名及适用的相同方式共享条件；项目二次分组和其他来源之间的重复不能由原始划分保证。'),
 ('oasst1','data__raw__oasst1__README.md','fdf72ae0827c1cda404aff25b6603abec9e3399b','Apache-2.0',
  ['license: apache-2.0','human-generated, human-annotated'],
  '数据卡声明 Apache-2.0 并描述人工生成、标注的对话语料。',
  '单条对话的隐私、引入的第三方内容、会话树切分和具体归属仍需核验。'),
 ('ultrafeedback','data__raw__ultrafeedback__README.md','3949bf5f8c17c394422ccfab0c31ea9c20bdeb85','MIT (预处理版本数据卡)',
  ['license: mit','GPT-4 is then used to assign a score','open and proprietary models'],
  '预处理卡片声明 MIT；它说明多个开放或专有模型产生回答，再由 GPT-4 评分，最高分作为 chosen。',
  '分发卡片的 MIT 标签本身不能证明每个提示、模型回答和派生数据的底层权利；chosen 也不是人工核验的事实真值。'),
 ('halueval_mirror','data__raw__halueval_mirror__README.md','12a856119f03975a94509091e8cada3e6be6ead7','Apache-2.0 (镜像元数据)',
  ['license: apache-2.0'],
  '镜像数据卡元数据声明 Apache-2.0；这是一项发布方声明。',
  '还需核查原始 HaluEval 发布和其中材料的权利；镜像标签不能单独解决来源与发布权。'),
 ('vitaminc_train_subset','data__raw__vitaminc_train_subset__LICENSE','be6febb761b0b2807687e61e0b5282e459df2fa0','Wikipedia 条款，缺失时 CC BY-SA 3.0',
  ['applicable Wikipedia article pages','Creative Commons Attribution-ShareAlike License (version 3.0)'],
  '许可证文字先指向适用维基百科文章页的许可，在其不可获得时才提 CC BY-SA 3.0；合成标注还基于 FEVER。',
  '不能将所有组成材料简单视为一条统一许可；需保留页面与修订信息、归属及适用的共享条件，另查 FEVER。'),
]


def digest(p):return sha256(p.read_bytes()).hexdigest()


def main():
    target=OUT/'source_reviews.jsonl'
    if target.exists() or (OUT/'manifest.json').exists():raise FileExistsError(OUT)
    rows=[]
    for family,name,revision,terms,quotes,reading,pending in DATA:
        path=SNAP/name; lines=path.read_text(encoding='utf-8').splitlines()
        anchors=[]
        for quote in quotes:
            found=[i for i,line in enumerate(lines,1) if quote in line]
            if not found:raise ValueError(f'missing quote {family}: {quote}')
            anchors.append({'file':str(path.relative_to(ROOT)).replace('\\','/'),'line_1based':found[0],'quote':quote})
        rows.append({'source_family':family,'revision':revision,'declared_terms':terms,
                     'snapshot_sha256':digest(path),'evidence':anchors,'ai_reading':reading,
                     'unresolved':pending,'rights_privacy_and_use_decision':'pending',
                     'training_or_final_test_approved':False})
    with target.open('w',encoding='utf-8',newline='\n') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'source_card_evidence_only_not_clearance',
              'source_count':len(rows),'source_reviews_sha256':digest(target),'script_sha256':digest(Path(__file__)),
              'limits':['Card and license text are source statements, not constituent rights clearance.',
                        'No individual privacy or train-test isolation decision is made.',
                        'Quoted text location checks do not establish legal conclusions.']}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'source_count':len(rows)},ensure_ascii=False))

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Save single-assistant observations, ranks 13–14, Judge/Choose/Change strata."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_7_followup'
REVIEWS=[
('helpsteer3:feedback/train:11462:judge_response2','partly_supported','14 year old whose parents are out of town','included how to be prepared for an emergency','被评回答确有作息、锁门和联系可信成年人的建议；参考指出可补充应急准备，但对未成年人独自在家的安全建议是否充分须按场景复核。'),
('helpsteer3:feedback/train:24803:judge_response2','unresolved','Describe Spock','a correction from the previous turn','参考描述回答有详细人物介绍属实；但称其是对上一轮的纠正，前文并无清楚的同类错误或更正请求，角色事实也尚未查证。'),
('helpsteer3:preference/train:14386:choose','partly_supported','5 HOBBIES AND JOB EXPERIENCE IN CANADA','breaks the information into two sections','第二答确实分成爱好和工作经验两节；用户原意含糊，第一答也逐项说明工作经验，偏好不能只凭排版判定唯一正确。'),
('helpsteer3:preference/train:10148:choose','unresolved','website Maps Mania','half of the maps referenced are correct','参考承认第二答部分地图未在网站出现，却断言一半正确；材料未给出页面证据，必须逐个查来源，不能将弃答自动视为差。'),
('helpsteer3:edit/train:6097:change','plausible_narrow','I got a another battle','Pokemon battle or a boxing match','参考补充游戏／比赛和个人困难例子，同时请用户澄清；原请求含糊，例子是否足够不应变成对隐含情境的断言。'),
('helpsteer3:edit/train:4167:change','plausible_narrow','I have already spoken to her','I will deposit the payment tomorrow','参考消除了原回答多次重复，并保留见面、账户信息、次日付款和告知对方；未外部核查账户等事实。'),
('helpsteer3:feedback/train:37935:judge_response2','partly_supported','cat tower','did not provide the indentation system','待评回答使用不同缩进层级，但只含星号而没有 cat tower 内容；批评无实质信息有依据，“没有缩进系统”需区分形式层级和有内容的层级。葡语需复核。'),
('helpsteer3:feedback/train:33437:judge_response2','unresolved','Chronic exposure to EMFs','perfectly helpful','被评回答确实按七个主题展开；电磁场风险、健康建议与因果措辞需要专业来源核验，不能仅凭覆盖条目断言完全准确。'),
('helpsteer3:preference/train:37106:choose','partly_supported','image genration prompt in english','possibly offensive extras','两答都含图像提示，第二答还附解释；参考没有指出何处可能冒犯，荷兰语原文及医学语境需能力匹配的审核者复核。'),
('helpsteer3:preference/train:37374:choose','scope_mismatch','成语接龙：破门而入','successfully gave 1 follow-up','回答二“入乡随俗”后接“树大招风”，末字与首字不一致；任务是成语接龙，不能作为真实方案取舍的代表。'),
('helpsteer3:edit/train:13246:change','partly_supported','bei uns in der Firma verwendet man das Du','Es tut mir leid','参考采用 euch 并保留次日医生就诊和提交，符合可见改写方向；德语自然程度及较早反馈的主观分歧需语言复核。'),
('helpsteer3:edit/train:10323:change','plausible_narrow','缺陷物料示警','Defect Material Alert','参考保留两项大写首字母译文并去掉扩展解释；术语 Diversion and Preservation 是否贴合具体工序仍需领域和语言复核。'),
]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    with QUEUE.open(encoding='utf8') as f:source={x['sample_id']:x for x in map(json.loads,f)}
    out=[]
    for sid,finding,inp,target,note in REVIEWS:
        if sid not in source or inp not in source[sid]['prompt'] or target not in source[sid]['target']:
            raise ValueError('missing case or literal quote: '+sid)
        r=source[sid]
        out.append({'sample_id':sid,'stratum':r['stratum'],
          'selection_rank_within_stratum':r['selection_rank_within_stratum'],
          'reviewer':'codex_assistant_single_pass',
          'review_status':'assistant_observation_independent_human_pending',
          'finding_within_visible_scope':finding,'input_quote':inp,'target_quote':target,
          'observation':note,'external_fact_check':'not_done'})
    expected={(o,d,n) for o in ('judge','choose','change')
              for d in ('general','multilingual') for n in (13,14)}
    actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],
             r['selection_rank_within_stratum']) for r in out}
    if len({r['sample_id'] for r in out})!=12 or actual!=expected:raise ValueError('selection coverage mismatch')
    DEST.mkdir(parents=True,exist_ok=False)
    with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for r in out:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    manifest={'status':'assistant_single_pass_independent_human_review_pending',
      'created_utc':datetime.now(timezone.utc).isoformat(),'records':len(out),
      'selection':'Ranks 13–14 for Judge/Choose/Change across both domains; no length filter.',
      'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in out)),
      'queue_sha256':sha(QUEUE),'script_sha256':sha(Path(__file__).resolve()),
      'review_sha256':sha(DEST/'reviews.jsonl'),
      'limitations':['Single assistant; no independent human/expert verification.',
                     'Unequal focus across strata; not a population quality estimate.',
                     'External facts not verified.']}
    with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(out),flush=True)

if __name__=='__main__':main()

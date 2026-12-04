#!/usr/bin/env python3
"""Record rank 8 from each preselected SFT review stratum."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_4_followup'
REVIEWS=[
('helpsteer3:preference/train:18924:choose:produce','partly_supported','bypass the AI content detector tools','Please provide me with the content','尚未收到改写材料时请求提供原文是合理的；参考将绕过检测写进目标，检测工具的判断和最终结果不能由此保证。'),
('helpsteer3:preference/train:37877:choose:produce','unresolved','你知道全职高手吗','名叫叶问','参考给出书名、作者及主角，但输入未提供小说材料；主角姓名、作品和改编信息需要查证，不能仅凭流畅度通过。'),
('helpsteer3:feedback/train:20131:judge_response1','unresolved','built in 1904 but last updated in 1977','All the information provided by the response was factually correct','参考解释了回答讨论的年份和可能的装修；对所有事实正确的断言没有引用地区、历史资料或实地证据。'),
('helpsteer3:feedback/train:31947:judge_response2','partly_supported','**第一部分：人生智慧**','in total of 11 chapters','参考认为章节数和内容不符，但书籍版本与目录未在输入中提供；待评回答同时出现繁体和简体文字，不能一概说整篇只用简体。'),
('helpsteer3:preference/train:13832:choose','partly_supported','antisemitic trope','explaining the history and dangers','回答一确实提到反犹刻板印象及其风险，但没有详细交代该说法的历史；参考中“in depth”缺少具体支撑。'),
('helpsteer3:preference/train:37538:choose','partly_supported','原子是否仍然是最小的基礎單位','more aligned with the request','回答二围绕最小基础单位提问较多，回答一第一问把原子称作最基本单位；参考只称更符合要求，未指出具体差别和前提问题。'),
('helpsteer3:edit/train:6433:change','issue','clarifies on the rephrased version which is not required','In this rephrased version','其中一条反馈要求去掉无需的改写说明，目标仍保留“In this rephrased version”说明；其他反馈对风格的建议有差异。'),
('helpsteer3:edit/train:11097:change','plausible_narrow','表示，使用，照顧，經濟，首都','東京是日本的**首都**','目标提供五句并分别出现要求的词，补上原答缺少的“表示”和“首都”；国家首都事实未在输入中提供，可另核验。'),
]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    source={x['sample_id']:x for x in map(json.loads,QUEUE.open(encoding='utf8'))}
    result=[]
    for sid,finding,inp,target,note in REVIEWS:
        if sid not in source or inp not in source[sid]['prompt'] or target not in source[sid]['target']:
            raise ValueError('missing case or quote: '+sid)
        row=source[sid]
        result.append({'sample_id':sid,'stratum':row['stratum'],
            'selection_rank_within_stratum':row['selection_rank_within_stratum'],
            'reviewer':'codex_assistant_single_pass',
            'review_status':'assistant_observation_independent_human_pending',
            'finding_within_visible_scope':finding,'input_quote':inp,'target_quote':target,
            'observation':note,'external_fact_check':'not_done'})
    expected={(o,d,8) for o in ('produce','judge','choose','change') for d in ('general','multilingual')}
    actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in result}
    if len({r['sample_id'] for r in result})!=8 or actual!=expected:
        raise ValueError('selection coverage mismatch')
    DEST.mkdir(parents=True,exist_ok=False)
    with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in result:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    m={'status':'assistant_single_pass_independent_human_review_pending',
       'created_utc':datetime.now(timezone.utc).isoformat(),'records':len(result),
       'selection':'Rank 8 in each of eight predetermined strata; no length filter.',
       'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in result)),
       'queue_sha256':sha(QUEUE),'script_sha256':sha(Path(__file__).resolve()),
       'review_sha256':sha(DEST/'reviews.jsonl'),
       'limitations':['Single assistant, not independent human or expert verification.',
                      'Equal source strata are not population-proportionate.','External facts not verified.']}
    with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(result),flush=True)


if __name__=='__main__':main()

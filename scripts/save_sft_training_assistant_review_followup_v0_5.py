#!/usr/bin/env python3
"""Record ranks 9–10 from each preselected SFT stratum.

Observations are a single assistant pass, not independent human approval.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_5_followup'
REVIEWS=[
('helpsteer3:preference/train:15505:choose:produce','plausible_narrow','Title for a painting with wildflowers','Wild Whispers','提供与野花有关的画作标题；标题是开放式创作，额外解释非用户明确要求。'),
('helpsteer3:preference/train:10973:choose:produce','unresolved','current salary and contractual framework','I am freely available for anyone to use and modify','用户只写 Answer 和问题，上下文不足以判断是回答求职问题还是询问助手；目标还声称模型可任意使用修改，输入不能证明该许可。'),
('helpsteer3:feedback/train:20416:judge_response2','partly_supported','own shop in greate place','Offering multiple variations','反馈确认语气提升；多给选项不是用户明确要求，且没有核查改写中新添的 thriving 和 hard-earned success 是否有依据。'),
('helpsteer3:feedback/train:24645:judge_response2','plausible_narrow','add an empathetic sentence','multiple sentence options','待评回答确有多个富有同情心的选项；有些是改写而非严格原句加一句，可接受程度依任务解释。'),
('helpsteer3:preference/train:25124:choose','unresolved','Who Voice Harry Potter In Russian','partially correct answer','参考依据俄语配音事实选择第二项；材料本身没有可靠证据能判断两人姓名和版本，需来源复核。'),
('helpsteer3:preference/train:18766:choose','issue','rewrite this letter','should not be considered a "rewrite"','第一回答改正并重写原信；参考断言其不算改写缺乏依据，第二回答优劣及额外内容能否接受仍可讨论。'),
('helpsteer3:edit/train:5779:change','issue','this case will be marked  as an error as Jorden advised',"Cases marked as 'error' will be given a priority",'目标去掉标题符合要求，但增加错误案例优先处理的说法，并遗漏由 Jorden 提及的具体信息；这与原有事实不同。'),
('helpsteer3:edit/train:4407:change','partly_supported','Short answer','briefly served as the Emperor','目标缩短原回答并保留人物身份；历史事实及具体在位时间未作外部核验，反馈对所需简洁程度存在分歧。'),
('helpsteer3:preference/train:35907:choose:produce','plausible_narrow','mes pneus sont en chocolat','spécialement conçus pour être comestibles','参考根据用户澄清讨论可食用的巧克力轮胎并与真实轮胎区分；法语理解和产品是否适合仍需能力匹配的审核者复核。'),
('helpsteer3:preference/train:37179:choose:produce','plausible_narrow','还有其他的翻译吗','Baseness serves as the passport','提供另一种英译并保留两组对照意象；文学译法存在多个可接受答案。'),
('helpsteer3:feedback/train:37807:judge_response2','partly_supported','por favor tente localizar','how to locate a specific form','待评回答使用英语并要求更多上下文；反馈称其提供如何寻找具体表格的信息，但原答并未给出具体检索方法。葡萄牙语语义待复核。'),
('helpsteer3:feedback/train:34230:judge_response2','unresolved','河南明阳新能源有限公司','not products','待评回答有可见异常字符且使用可能等不确定措辞；反馈声称企业业务不包括产品，但题目没有资料证明，需企业信息源和时间。'),
('helpsteer3:preference/train:37778:choose','partly_supported','[[1](https://news.nate.com/view/20230314n10494?mid=n0201)]','better sticks to the instructions','第一回答使用要求的双层引用形式，参考却未明确指出具体差别；韩语内容和新闻事实需语言及来源复核。'),
('helpsteer3:preference/train:31130:choose','plausible_narrow','和很久沒見面的同學','more informative and specific','第二答确实给出了多个可直接使用的对话例句；偏好更详细是可争论的标准。'),
('helpsteer3:edit/train:12133:change','partly_supported','Davin.C Go!','可能是一个应用程序或网站','目标改用中文并对含义提出可能猜测，但材料不足以确认指代；应以问题澄清，不能把猜测当事实。'),
('helpsteer3:edit/train:10197:change','unresolved','убери информацию о неприятных запахах','гарантирует полную безопасность','用户要求去除异味相关内容；目标新增“完全安全”保证是否可靠没有证据，俄语含义及需求还需语言审核者复核。'),
]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    source={x['sample_id']:x for x in map(json.loads,QUEUE.open(encoding='utf8'))}
    result=[]
    for sid,finding,inp,target,note in REVIEWS:
        if sid not in source or inp not in source[sid]['prompt'] or target not in source[sid]['target']:
            raise ValueError('missing case or literal quote: '+sid)
        row=source[sid]
        result.append({'sample_id':sid,'stratum':row['stratum'],
            'selection_rank_within_stratum':row['selection_rank_within_stratum'],
            'reviewer':'codex_assistant_single_pass','review_status':'assistant_observation_independent_human_pending',
            'finding_within_visible_scope':finding,'input_quote':inp,'target_quote':target,
            'observation':note,'external_fact_check':'not_done'})
    expected={(o,d,n) for o in ('produce','judge','choose','change')
              for d in ('general','multilingual') for n in (9,10)}
    actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in result}
    if len({r['sample_id'] for r in result})!=16 or actual!=expected:raise ValueError('selection coverage mismatch')
    DEST.mkdir(parents=True,exist_ok=False)
    with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in result:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    m={'status':'assistant_single_pass_independent_human_review_pending',
       'created_utc':datetime.now(timezone.utc).isoformat(),'records':len(result),
       'selection':'Ranks 9–10 in each of eight predetermined strata; no length filter.',
       'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in result)),
       'queue_sha256':sha(QUEUE),'script_sha256':sha(Path(__file__).resolve()),
       'review_sha256':sha(DEST/'reviews.jsonl'),
       'limitations':['Single assistant; no independent human/expert verification.',
                      'Equal strata are not population-proportionate.','External facts not verified.']}
    with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(result),flush=True)

if __name__=='__main__':main()

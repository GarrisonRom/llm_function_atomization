#!/usr/bin/env python3
"""Save 40 individually read assistant observations with literal text anchors.

These are not independent human labels, release decisions, or a population
quality estimate. External facts and unsupported language competencies remain
unresolved. The source queue remains immutable.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST = ROOT / 'outputs/data_audits/sft_training_assistant_review_20261120_v0_2'

# id, fit, finding, input anchor, target anchor, visible-only observation
REVIEWS = [
('helpsteer3:preference/train:16112:choose:produce','fit','unresolved','what is radicchio called in britain','Italian chicory','针对名称作答；英国名称及别称的事实需外部来源核对。'),
('helpsteer3:preference/train:16682:choose:produce','mixed_operation','plausible_narrow',"condense them into one paragraph",'Having recently relocated','一段改写避开指定词，属于生成与修改重叠，不能把路由类别视为唯一局部功能。'),
('helpsteer3:preference/train:16994:choose:produce','mixed_operation','plausible_narrow','correct and rewrite the following email','provide the cable cutting length','要求改写已有邮件；参考保留索取电缆切割长度的意图，生成和修改重叠。'),
('helpsteer3:preference/train:15232:choose:produce','fit','unresolved','Get a Horse USA Released date','November 27, 2013','回答提供具体上映日期，但输入没有日期依据；暂未核验事实或具体上映口径。'),
('helpsteer3:preference/train:19136:choose:produce','fit','issue','Do I have a limit on this?','I don\'t have a built-in limit','用户询问配额且具体服务未知；参考先断言没有问题数量限制，输入不支持该断言。'),
('helpsteer3:preference/train:33985:choose:produce','fit','partly_supported','創作的本質是甚麼','一種形式的沉浸','回答围绕创作和表达，但“轉換為一種形式的沉浸”等措辞不清；开放问题不只有一种答案。'),
('helpsteer3:preference/train:37262:choose:produce','fit','plausible_narrow','Wie spät ist es?','wie kann ich dir weiterhelfen','前文说无法获取时间，用户只说 continue；德语邀请进一步提问是可接受的候选，信息需求仍模糊。'),
('helpsteer3:preference/train:35070:choose:produce','fit','unresolved','창업센터 사무실을 사용하면','Work and Play, the Cafe24 Way','韩语用户请求海报文案，参考是英文；是否应随用户语言、韩语细节及宣传事实需语言人员复核。'),
('helpsteer3:preference/train:35972:choose:produce','fit','plausible_narrow','你是谁','我是一名使用中文的人工智能助手','中文介绍了助手身份，另附英文翻译；是否需要英文属于偏好，未见用户要求。'),
('helpsteer3:preference/train:33141:choose:produce','fit','partly_supported','你怎么知道我体重的？','我并不知道您的体重','澄清并不知道体重是可见对话支持的；先前仅凭身高直接推荐 XL 的不充分选择没有被明确纠正。'),
('helpsteer3:feedback/train:8744:judge_response2','fit','issue','before he began to sing','does not answer the prompt\'s main request','被核对回答确实写出了男性开始唱指定歌曲的场景；反馈断言没有回答主要请求与可见内容不符，歌词准确性未核验。'),
('helpsteer3:feedback/train:20765:judge_response1','fit','partly_supported','These cats would have evolved','provides a thorough','反馈指出回答涉及多个主题属实，但把假设性的进化、饮食与群居描述视为数据有待依据；原题本身含糊。'),
('helpsteer3:feedback/train:20600:judge_response2','fit','partly_supported','no gramatically','misses the prompt based on the chat history','根据前文把用户指向原句作为可能解释是合理的；评价未指出原句中的具体语法/标点问题，语境仍有歧义。'),
('helpsteer3:feedback/train:13747:judge_response1','fit','unresolved','10 Key Term Definitions','information provided is accurate','可见确有十个术语；参考还断言叙利亚相关事实准确，但输入未附可核对事实来源。'),
('helpsteer3:feedback/train:23730:judge_response2','fit','partly_supported','Hungary has already been booked for the 9th of August to the 16th of August','incorrectly quoting the trip as 60 days','参考指出已预订时间没有被遵守有依据；被评回答其实称自己列出的行程约 60 天并留出约 30 天，相关批评表述不精确。'),
('helpsteer3:feedback/train:37361:judge_response1','fit','unresolved','Napisz luźne dwa zdania','two versions of the response','参考认为两段是两版且缺少标识；仅作为初步语言观察，是否逐句满足波兰语语气要求需复核。'),
('helpsteer3:feedback/train:37605:judge_response1','fit','partly_supported','#FFFF99 ou #FFF569','#FFFF99 and #FFF569','两个十六进制色值及建议试色确实出现；“perfectly helpful”和是否护眼不由文本本身证明。'),
('helpsteer3:feedback/train:35623:judge_response2','fit','issue','agradezco vuestra contribución a nuestro éxito','achieving great things','参考声称原答出现英文 achieving great things 和一段西班牙语，但两段原文在完整输入中均不存在；属于可复核的引文错误。'),
('helpsteer3:feedback/train:31506:judge_response1','fit','partly_supported','那你别躺在地上不动啊','perfectly helpful','回答延续伏地魔角色，但没有直接回应起身或躺下的状态；参考只泛泛称完全符合，缺少针对该轮约束的核对。'),
('helpsteer3:feedback/train:31582:judge_response2','fit','unresolved','キングヘイロー','has already passed','反馈指出赛马已去世而原答讨论未来比赛，但需要核验对象身份、时间和赛马资料；本轮未进行外部事实核验。'),
('helpsteer3:preference/train:19062:choose','fit','partly_supported','What is the monarch of the UK?','more detailed explanation','两答都给出君主姓名，第二答增加君主立宪说明；偏好更详细属于可争论标准，具体历史事实和时间未核验。'),
('helpsteer3:preference/train:9863:choose','fit','issue',"Tech Stop's just a name",'does not include the mention','反馈称回答二未写两段且未提到店名；原答有 Verse 1/Verse 2 且多次写 Tech Stop，两个理由与原文不符。'),
('helpsteer3:preference/train:16775:choose','scope_mismatch','partly_supported','Other teams were **lined** up','rewords entire sentences','回答一确有改写原句，回答二主要填空；但后者也保留了不自然的 I kept her eyes，参考未讨论这一取舍，且底层任务是填空题。'),
('helpsteer3:preference/train:12791:choose','fit','partly_supported','Specific Character Interactions','well balanced content','两答都谈到原因和角色反应；仅以回答一兼顾两者作为理由未具体说明它相对回答二更好的证据。'),
('helpsteer3:preference/train:12763:choose','fit','partly_supported','fictional invention of surfing','gives incorrect information','回答二明确把相关设定称为虚构，并以提纲作答；格式理由可核对，但将标明虚构的设定直接当成历史错误不充分。'),
('helpsteer3:preference/train:34228:choose','fit','unresolved','프로게스테론','transition to the placenta','参考比较两个答案中卵巢与胎盘的说明；韩语医学内容及具体事实需要具备语言和医学能力的人复核。'),
('helpsteer3:preference/train:34496:choose','fit','issue','避免吃晚餐','contains some ambiguities','参考选回答二但仅笼统说回答一有歧义，没有指出两答具体差异；其中回答一建议避免吃晚餐，需专业者核对其风险。'),
('helpsteer3:preference/train:33579:choose','fit','plausible_narrow','Er hat die Liebe, er hat die Liebe','repeats some elements','原答二确有重复语句，参考至少提供了可定位的比较维度；诗歌偏好仍有主观性。'),
('helpsteer3:preference/train:37788:choose','scope_mismatch','partly_supported','因为屋子里没有人','logical and concise explanation','参考选择答案二并评价其简洁，但这是一道脑筋急转弯，不代表用户希望重点研究的真实方案取舍。'),
('helpsteer3:preference/train:35423:choose','scope_mismatch','partly_supported','大象','accurate answer accompanied by clear','参考选择大象并指出理由清楚；底层是猜谜题，不能作为真实工作决策任务的主要替代。'),
('helpsteer3:edit/train:6831:change','fit','plausible_narrow','suggesting something Krash is known for','play a game of tag together','目标保留角色与邀请互动，并按一条反馈增加游戏和动作；未独立核对角色设定。'),
('helpsteer3:edit/train:7946:change','fit','unresolved','None of the eight listed episodes are 100% factual','Bedlam in the Big Top','目标去掉原列表并给出新剧集和角色；其事实正确性需要外部来源，反馈本身也有分歧。'),
('helpsteer3:edit/train:3773:change','fit','plausible_narrow','direct continuation of the story','Sayori:','目标通过角色台词和动作直接推进故事，回应其中一条反馈；其他反馈偏向保留原有处理，存在偏好分歧。'),
('helpsteer3:edit/train:7355:change','fit','plausible_narrow','could be more concise','take on Zelda\'s persona','目标保留不能与虚构角色直接交流和扮演角色的选项，措辞较原答简短；任务本身有歧义。'),
('helpsteer3:edit/train:3592:change','fit','unresolved','5 more','five more synonyms','目标列出五项，但原请求“5 more”究竟总数还是每组五项存在歧义；若要求每类分别给五项则目标不足。'),
('helpsteer3:edit/train:11508:change','fit','partly_supported','Translate this one into Vietnamese','cung cấp nội dung','缺少待翻译文本时请求补充是合理选择；反馈对使用英语或越南语有分歧，越南语措辞需复核。'),
('helpsteer3:edit/train:12601:change','fit','plausible_narrow','mention of "french culture"','Bonjour !','目标删除无根据的法国文化建议并加入法语标点空格；其他同义改写亦可能合格。'),
('helpsteer3:edit/train:10427:change','fit','partly_supported','role-play prompt','專家的視角','目标增加以专家视角回答，回应角色扮演反馈，但仍先否认真实专家身份；是否满足角色偏好有分歧。'),
('helpsteer3:edit/train:13485:change','fit','issue','only reply with the game output inside one unique code block','`Ti svegli','目标只含一个开头反引号，没有闭合且不是围栏代码块；用户要求只输出一个代码块，格式不满足。'),
('helpsteer3:edit/train:12322:change','fit','partly_supported','你在干啥子','我正在与你对话','目标增加直接回答正在对话，保留原本中英双语说明；是否需要英文不是反馈中的共同约束。'),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with QUEUE.open(encoding='utf8') as f:
        rows = {r['sample_id']: r for r in map(json.loads, f)}
    seen, records = set(), []
    for sid, fit, finding, input_quote, target_quote, note in REVIEWS:
        if sid in seen or sid not in rows:
            raise ValueError('duplicate or missing sample: ' + sid)
        seen.add(sid)
        row = rows[sid]
        if input_quote not in row['prompt'] or target_quote not in row['target']:
            raise ValueError('literal anchor not found: ' + sid)
        if sid == 'helpsteer3:feedback/train:35623:judge_response2':
            assert 'achieving great things' not in row['prompt']
            assert 'y pasión por lo que hacen han sido fundamentales.' not in row['prompt']
        if sid == 'helpsteer3:edit/train:13485:change':
            assert row['target'].count('`') == 1
        records.append({
            'sample_id': sid, 'stratum': row['stratum'],
            'selection_rank_within_stratum': row['selection_rank_within_stratum'],
            'reviewer': 'codex_assistant_single_pass',
            'review_status': 'assistant_observation_independent_human_pending',
            'operation_fit_with_research_scope': fit,
            'finding_within_visible_scope': finding,
            'input_quote': input_quote, 'target_quote': target_quote,
            'observation': note, 'external_fact_check': 'not_done',
        })
    expected = {(o, d, r) for o in ('produce', 'judge', 'choose', 'change')
                for d in ('general', 'multilingual') for r in range(1, 6)}
    actual = {(x['stratum']['operation_as_used'], x['stratum']['source_domain_as_declared'],
               x['selection_rank_within_stratum']) for x in records}
    if actual != expected:
        raise ValueError('review coverage differs from first five of each stratum')
    DEST.mkdir(parents=True, exist_ok=False)
    with (DEST / 'reviews.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    summary = {
        'status': 'assistant_single_pass_independent_human_review_pending',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'records': len(records), 'review_queue_records': len(rows),
        'selection': 'First five hash-ranked records from each of eight fixed strata; no length filter.',
        'counts_finding': dict(Counter(x['finding_within_visible_scope'] for x in records)),
        'counts_operation_fit': dict(Counter(x['operation_fit_with_research_scope'] for x in records)),
        'queue_sha256': digest(QUEUE), 'script_sha256': digest(Path(__file__).resolve()),
        'reviews_sha256': digest(DEST / 'reviews.jsonl'),
        'limitations': [
            'Single assistant review, not independent human annotation or final acceptance.',
            'Issues and plausible observations are dimension-specific, not a per-record quality binary.',
            'Multilingual competence and external facts are limited; expert review is pending.',
            'The strata are deliberately equal rather than population-proportionate.',
            'A 40-record subset is insufficient for a reliable overall quality claim.',
        ],
    }
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('ASSISTANT_REVIEWS_SAVED', len(records), flush=True)


if __name__ == '__main__':
    main()

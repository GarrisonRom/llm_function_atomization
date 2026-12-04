#!/usr/bin/env python3
"""Record single-assistant observations for predetermined SFT queue ranks 11–12."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / 'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST = ROOT / 'outputs/data_audits/sft_training_assistant_review_20261120_v0_6_followup'
# sample ID, scoped finding, literal input anchor, literal target anchor, observation
REVIEWS = [
('helpsteer3:preference/train:24899:choose:produce','unresolved','How many chapters are there','consists of 10 chapters','参考提供章节数、卷数和作者等额外细节，但题目没有证据核实这些事实；tank 后出现替代字符，需核查源编码。'),
('helpsteer3:preference/train:14435:choose:produce','partly_supported','What is Cubism? Be concise.','Cubism is an avant-garde art movement','参考解释了立体主义并介绍人物和特征，但简洁程度可讨论；人物与艺术史事实未查证。'),
('helpsteer3:feedback/train:9912:judge_response1','partly_supported','contractions?!','narrates in the second person perspective','待评文本使用第二人称并续写角色，但参考仅据此称完全合格；把紧张直接导致分娩当作确定事实的表述是否妥当及叙事一致性仍需检查。'),
('helpsteer3:feedback/train:13445:judge_response1','unresolved','Grey Anatomy vol.2 Soundtrack CD Tracklist','accurately lists every song','参考断言曲目和版本全部准确，用户材料没有曲目依据；需要可靠唱片资料及版本核验。'),
('helpsteer3:preference/train:25841:choose','partly_supported','Year of association with the bank','omission of data is a significant error','参考选择第二答但未指出第一答具体遗漏什么；两答均把累计百分比视作各自 50%，表格含义和累计项本身需要澄清。'),
('helpsteer3:preference/train:19322:choose','partly_supported','this store has now closed','correctly states permanent closure','第二答明确称门店已关闭，第一答却说暂时装修；第二答同时给出用户未提供的两处具体地址和邮编，参考没有讨论这些新增信息。'),
('helpsteer3:edit/train:7247:change','unresolved','the mayor has the tonsure haircut','similar to a tonsure haircut','参考把断定改为相似并描述外观；涉及动画角色外观与发型定义，需查证资料，且用户原本想问教授的发型。'),
('helpsteer3:edit/train:6227:change','partly_supported','1 sentence evalutating','Managers consider factors','参考保留一句话并补充现金流、控制权和市场条件，回应部分反馈；主要仍是列举，是否构成对各因素的评价可以讨论。'),
('helpsteer3:preference/train:32894:choose:produce','plausible_narrow','can i ask you things in spanish?','Please feel free to ask your questions in Spanish','参考允许用户用西语提问，并提供一条西语短句；来源标记为西语但可见问题以英语提出。'),
('helpsteer3:preference/train:36853:choose:produce','unresolved','credit swiss','listed on the Swiss Market Index','输入只有名称，意图不明确；参考给出上市状态等时效性事实但未说明时间，需按当时及评价时点核查。'),
('helpsteer3:feedback/train:34307:judge_response1','partly_supported','DNS Query','It is not the \'user\' who performs the conversion','待评回答把域名转换描述为用户尝试访问时发生，并未清楚断言用户本人完成转换；DNS 解析链路是否准确需技术和韩语复核。'),
('helpsteer3:feedback/train:33286:judge_response2','partly_supported','游戏要训练辅导孩子的父母','parenting style has been effectively trained','被评回答确有对话选项和目标说明；仅凭这份文本不能证明家长风格已经得到有效训练，交互机制与减压训练是否充分也需检查。'),
('helpsteer3:preference/train:36225:choose','partly_supported','Carta de 3 párrafos cortos','3-paragraph letter including a famous quoute','第二答可见三段正文、引述、表情与指定署名；引述归属未核验，段落计数是否包括称呼和署名需约定。'),
('helpsteer3:preference/train:34066:choose','unresolved','Korean woman with brown hair','even though both responses do not provide the requested information correctly','末轮仅给出人物描述，任务意图不够明确；参考选择第二答但未指出哪一条信息不正确，第二答又添加镜框颜色等材料未给出的细节。'),
('helpsteer3:edit/train:13000:change','issue','三井不動産が持つさまざまなリソース','三井不動産株式会社ベンチャー共創事業部','题目提及可提供三井不动产资源，但目标额外声称某公司具体部门任职；该细节未在所给材料中找到，是否真实仍需核验。日语理解需独立复核。'),
('helpsteer3:edit/train:11414:change','partly_supported','Ainsi redige, le','Thus drafted, on (date) in (city)','参考将法语日期与地点空格解释为 date 和 city；译文保留了不自然的引号标点，具体法律语境及法语细节仍需语言人员复核。'),
]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    with QUEUE.open(encoding='utf8') as f:
        source = {x['sample_id']:x for x in map(json.loads, f)}
    result = []
    for sid, finding, inp, target, note in REVIEWS:
        if sid not in source or inp not in source[sid]['prompt'] or target not in source[sid]['target']:
            raise ValueError('missing case or literal quote: ' + sid)
        row = source[sid]
        result.append({'sample_id':sid, 'stratum':row['stratum'],
          'selection_rank_within_stratum':row['selection_rank_within_stratum'],
          'reviewer':'codex_assistant_single_pass',
          'review_status':'assistant_observation_independent_human_pending',
          'finding_within_visible_scope':finding, 'input_quote':inp, 'target_quote':target,
          'observation':note, 'external_fact_check':'not_done'})
    expected = {(o,d,n) for o in ('produce','judge','choose','change')
        for d in ('general','multilingual') for n in (11,12)}
    actual = {(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],
               r['selection_rank_within_stratum']) for r in result}
    if len({r['sample_id'] for r in result}) != 16 or actual != expected:
        raise ValueError('selection coverage mismatch')
    DEST.mkdir(parents=True, exist_ok=False)
    with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in result:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest = {'status':'assistant_single_pass_independent_human_review_pending',
      'created_utc':datetime.now(timezone.utc).isoformat(), 'records':len(result),
      'selection':'Ranks 11–12 in each of eight predetermined strata; no length filter.',
      'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in result)),
      'queue_sha256':sha(QUEUE), 'script_sha256':sha(Path(__file__).resolve()),
      'review_sha256':sha(DEST/'reviews.jsonl'),
      'limitations':['Single assistant; no independent human/expert verification.',
        'Equal strata are not population-proportionate.', 'External facts not verified.']}
    with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True)
        f.write('\n')
    print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(result),flush=True)

if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Persist this assistant's direct review; do not alter or approve source data."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT = ROOT / 'outputs/data_audits/ai_semantic_review_round2_remaining_20261122_v0_1'

# Each finding was made after reading the item and its full reference. Anchors
# identify evidence; their presence is not a substitute for semantic review.
SUMMARIES = [
    (382, 'issue', 'finance ministers recommended Saturday', 'The measures include banning flights', '文章的核心事件是财长建议制裁、外长翌日考虑是否采纳；参考只列措施和其他动态，没有交代谁提出制裁及其仍是建议。'),
    (391, 'conditional_consistent', 'honoring Bruce Springsteen', "Bruce Springsteen was named MusiCares' Person of the Year", '参考保留了受奖人、慈善演出及拍卖内容；文中列出的音乐人可以支持对应概述。'),
    (392, 'issue', '16 hard-boiled egg whites', '16 eggs', '原文是16个水煮蛋的蛋白，参考写成16个蛋，会让人理解为吃完整鸡蛋，改变饮食细节。'),
    (393, 'conditional_consistent', 'flexible analytical thinking and strategizing', 'flexible thinking, computers, entrepreneurship', '参考将就业、自动化和教育建议归于作者，并概括了灵活思考、计算机与创业教育。'),
    (394, 'hold', 'My overall big seduction tip', 'Relying on physical seduction often leads to heartbreak', '文章是作者的恋爱建议；该句未明确归因，可能把价值判断写成普遍事实。是否将单句缺少归因记作错误，需先统一评分合同。'),
    (395, 'issue', "Click here to access the transcript", 'reading comprehension and vocabulary', '材料提供节目文字稿及课程入口；参考增加“用文字稿帮助阅读理解和词汇”的用途，提供的材料没有明确给出该用途。'),
    (396, 'conditional_consistent', 'demolished many of the community\'s houses', 'Many people have been left displaced', '参考概括拆屋、居民流离失所及城市改善基础设施，均可在材料找到；未覆盖所有立场不等于逐词错误。'),
    (397, 'conditional_consistent', 'health risks and structural instability', 'Authorities fear health and safety hazards', '商场水中养鱼、照片传播和当局担忧健康及建筑安全均有依据；clogged 是修辞，不能据此认定鱼量。'),
    (398, 'issue', 'shot and killed four people', 'The couple\'s teenage children', '参考列出四名被枪击者及未受伤的孩子，但没有交代四人死亡和嫌疑人被捕，遗漏了报道的核心结果。'),
    (399, 'conditional_consistent', 'not the goal', 'Luxury train travel is about enjoying the ride', '参考把旅游重心概括为途中体验，并举西班牙及跨西伯利亚路线；示例并未声称覆盖全部线路。'),
    (400, 'conditional_consistent', 'charged Friday with third-degree felonies', 'face felony charges of criminal mischief', '参考保留面临指控、推倒岩石、当事人声称的危险以及外界批评；指控不等于定罪。'),
    (401, 'conditional_consistent', 'announced his bid for a second term', "running for re-election to the Senate", '参考保留参议院连任、预期总统竞选及肯塔基州选票限制；总统竞选是预期而非已宣布。'),
    (402, 'conditional_consistent', 'operates at just 50% of its 100 million ton annual handling capacity', 'currently operates at half capacity', '参考保留港口的发展目标和一半处理能力的现状；人物油轮船长经历也有材料支持。'),
    (404, 'issue', 'have freed a German man', 'I did not know whether I would survive', '核心事件是被 Boko Haram 扣押的德国人获救，参考只保留获救者感言及组织曾称扣押德国人，遗漏获救这一结果。'),
]

MATH = [
    (374, 'conditional_consistent', 'his older brother and his wife and their 4 kids', '#### 5', '按 Matt 1人、父母2人、兄嫂及孩子6人、叔叔一家5人共14人；屋内4人，剩10人两人一帐篷为5顶。此题是算术解题，不代表四功能的真实工作任务。'),
    (375, 'hold', 'ate half of them and used 1/7 of them', '#### 10', '若两次比例均以买入的28个为基数，剩10个；若1/7指吃后剩余14个，则剩12个。代词基数可有不同理解，需明确题意或接受合理解释。'),
]

QUOTES = {
    339: '原文有 Chicago house sound 的完整指定短语；参考字符区间 [480,512) 对应该短语。',
    355: '原文有 Biosciences，题目给 Bioscaences；按逐字符合同确为 absent。',
    370: '原文是 443,2m，题目给 443,0m；按逐字符合同确为 absent。',
    361: '原文是 Afeni Shakur，与 B 相同；A 的 Afena 拼写不同。',
    365: 'B 与原文逐字符一致；A 额外添加了圆点，按题目合同不匹配。',
    366: '材料邮编为 518263，与 A 相同；B 的数字不同。',
    373: 'B 与原文逐字符一致；A 在名字后增加圆点。',
}

YEAR_NOTES = {
    249: '只把列格尼卡战役一处 1241 改为 1242；练习不建立历史事实。',
    250: '只把代表团一处 1925 改为 1926；其余历史叙述按练习保留。',
    251: '只把荣誉表中的 2007 改为 2008；正文已有的另一处 2008 不应被再次改动。',
    252: '只把字段中的 1955 改为 1956；这是针对原有文本的字符串编辑练习。',
    253: '只把命名年份 1943 改为 1944；其他命名信息保持原样。',
    254: '只把筹备事项的 1948 改为 1949；后文既有的 1949 保留。反事实文本可能产生时间线不协调，不能当历史事实。',
    255: '只把会议年份的 2005 改为 2006；不能把修改后的会议年份当事实。',
    256: '只把年份区间的 1939 改为 1940；语言名称和字母列表须保持原样。',
}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if BASE['digest'](BASE['SAMPLE']) != BASE['SAMPLE_SHA']:
        raise ValueError('frozen sample hash mismatch')
    samples = {r['review_item']: r for r in map(json.loads, BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
    previous_dirs = (
        'random_master_round2_direct_review_20261121_v0_1',
        'ai_semantic_review_round2_20261122_v0_1',
        'ai_semantic_review_vitaminc_20261122_v0_1',
        'ai_semantic_review_code_20261122_v0_1',
        'ai_semantic_review_produce_20261122_v0_1',
        'ai_semantic_review_squad_20261122_v0_1',
        'ai_semantic_review_choice_20261122_v0_1',
        'ai_semantic_review_multilingual_choice_20261122_v0_1',
    )
    prior = {r['round2_review_item'] for name in previous_dirs for r in map(json.loads, (ROOT / 'outputs/data_audits' / name / 'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    rows, holds = [], []

    def add(item, status, scope, finding, anchors, task_limit):
        if item in prior or any(r['round2_review_item'] == item for r in rows):
            raise ValueError(f'already reviewed or duplicate: {item}')
        r = samples[item]
        z = r['record']
        identity = {'round2_review_item': item, 'pool': r['pool'], 'source_path': r['source_path'],
                    'source_sha256': r['source_sha256'], 'source_line_1based': r['source_line_one_based'],
                    'sample_id': r['sample_id'], 'operation': z['operation'],
                    'source_dataset_id': z['source']['dataset_id']}
        row = {**identity, 'review': {'status': status, 'review_scope': scope, 'finding': finding,
               'anchors': anchors, 'task_limit': task_limit},
               'reviewer': 'current_assistant_single_ai_reviewer',
               'rights_status': 'not_decided_by_this_review',
               'split_isolation_status': 'not_decided_by_this_review',
               'approval_for_training_or_test': False}
        rows.append(row)
        if status != 'conditional_consistent':
            holds.append({k: identity[k] for k in ('source_path', 'source_sha256', 'source_line_1based', 'sample_id', 'round2_review_item')} | {'reason': finding, 'review_status': status, 'action': 'hold_pending_resolution'})

    for item, status, evidence, ref_quote, finding in SUMMARIES:
        z = samples[item]['record']
        assert z['function_id'] == 'summarization_given_material'
        assert evidence in z['input']['material'] and ref_quote in z['reference']['output_text'], item
        add(item, status, '材料事实、关键事件及归因', finding,
            [{'pointer': '/input/material', 'quote': evidence}, {'pointer': '/reference/output_text', 'quote': ref_quote}],
            '只检查给定材料与具体参考；核心信息权重依赖待确认的摘要评分合同。')

    for item, status, evidence, ref_quote, finding in MATH:
        z = samples[item]['record']
        assert z['function_id'] == 'math_word_problem'
        assert evidence in z['input']['question'] and ref_quote in z['reference']['output_text'], item
        add(item, status, '题意、数量及可接受解', finding,
            [{'pointer': '/input/question', 'quote': evidence}, {'pointer': '/reference/output_text', 'quote': ref_quote}],
            '算术题不等于真实 Judge、Choose、Change 工作过程。')

    for item, finding in QUOTES.items():
        z = samples[item]['record']
        x, ref, passage = z['input'], z['reference'], z['input']['passage']
        if z['function_id'] == 'exact_quote_in_passage':
            selected = x['quote']
            assert (selected in passage) == (ref['label'] == 'present'), item
            anchor = {'pointer': '/input/quote', 'quote': selected}
            ref_anchor = {'pointer': '/reference/label', 'quote': ref['label']}
        elif z['function_id'] == 'choose_exact_quote_in_passage':
            matches = [c for c in x['candidates'] if c['text'] in passage]
            assert len(matches) == 1 and matches[0]['id'] == ref['answer_id'], item
            selected = matches[0]['text']
            idx = next(i for i, c in enumerate(x['candidates']) if c['id'] == ref['answer_id'])
            anchor = {'pointer': f'/input/candidates/{idx}/text', 'quote': selected}
            ref_anchor = {'pointer': '/reference/answer_id', 'quote': ref['answer_id']}
        else:
            raise ValueError('unexpected exact quote task')
        for span in ref['evidence_spans']:
            assert passage[span['start_char']:span['end_char']] == selected, item
        add(item, 'conditional_consistent', '逐字符合同和参考区间', finding, [anchor, ref_anchor],
            '这是字符串匹配任务，不能据此认定能够处理真实语义判断或方案取舍。')

    for item, finding in YEAR_NOTES.items():
        z = samples[item]['record']
        x, ref = z['input'], z['reference']
        old, new, original = x['requested_old'], x['requested_new'], x['original_text']
        assert z['function_id'] == 'counterfactual_exact_year_edit'
        assert original.count(old) == 1 and ref['edited_text'] == original.replace(old, new, 1), item
        add(item, 'conditional_consistent', '指定年份替换和全文保留', finding,
            [{'pointer': '/input/requested_old', 'quote': old}, {'pointer': '/input/requested_new', 'quote': new}],
            '只适用于明确标注的反事实局部编辑；不能证明一般语义编辑能力或修改后陈述为事实。')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.remaining_review_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        BASE['write_jsonl'](stage / 'reviews.jsonl', rows)
        BASE['write_jsonl'](stage / 'semantic_hold_keys.jsonl', holds)
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                    'status': 'direct_ai_review_not_independent_not_training_approval',
                    'sample_sha256': BASE['digest'](BASE['SAMPLE']),
                    'script_sha256': BASE['digest'](Path(__file__)),
                    'review_count': len(rows), 'hold_count': len(holds),
                    'counts_by_status': dict(Counter(x['review']['status'] for x in rows)),
                    'counts_by_operation_status': {'/'.join(k): v for k, v in Counter((x['operation'], x['review']['status']) for x in rows).items()},
                    'outputs': {x: BASE['digest'](stage / x) for x in ('reviews.jsonl', 'semantic_hold_keys.jsonl')},
                    'limits': ['Single AI reviewer; no independent adjudication.',
                               'Exact-string checks cover narrow contracts, not general task quality.',
                               'Rights, privacy, train/test isolation, and scoring-contract finalization are unresolved.',
                               'This is a selected subset of a stratified random sample, not a population estimate.']}
        (stage / 'review_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'reviews': len(rows), 'holds': len(holds), 'counts_by_status': manifest['counts_by_status'], 'operations': manifest['counts_by_operation_status']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

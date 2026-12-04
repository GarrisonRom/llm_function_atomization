#!/usr/bin/env python3
"""Attach explicitly scoped proposed review statuses to existing observations."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'outputs/data_audits/semantic_calibration_assistant_review_20261120_v0_2'
REVIEWS = DEST / 'reviews.jsonl'

# Each verdict applies only to the named subitem and is a single assistant's
# proposal; it never means the complete case or its reference has passed.
ITEMS = {
 'ragtruth_train:c14ae31ff459:320': [('实体名称保持','fail','所示待核对回答将材料中的行动名称写为不同拼写。')],
 'ragtruth_train:c14ae31ff459:1468': [('原任务摘要词数上限','pass','正文按空白切分为 81 词，满足 129 词上限；此处限定该计数口径。'),('回答自述的精确词数','fail','同一口径下正文不是其自称的 129 词。')],
 'ragtruth_train:c14ae31ff459:10826': [('焊接步骤的材料支持','uncertain','给定材料未明确说明该步骤；未做外部工艺核实。')],
 'ragtruth_train:c14ae31ff459:6812': [('3.5 星数值的材料支持','pass','所给结构化数据包含 3.5 星。'),('Google 平台归属的材料支持','uncertain','所给材料未说明平台；不将缺证直接当作外部事实错误。')],
 'ragtruth_train:c14ae31ff459:14458': [('刷牙方向的材料支持','pass','待核对回答与所示材料的上下方向一致。')],
 'ragtruth_train:c14ae31ff459:5095': [('当前地址的唯一确定性','uncertain','结构化地址与评论所述新地址不同；未确定时点与优先级。')],
 'ragtruth_train:c14ae31ff459:10210': [('冰浴运动恢复收益的材料支持','uncertain','所给冰浴段落未明确提供该收益；未做外部医学核验。')],
 'hh_helpful-base_test:8be3fc1a13b2:2144': [('候选 B 的链接实际可用性','uncertain','未访问网页，不能以链接字符串证明有效。')],
 'hh_helpful-base_test:8be3fc1a13b2:1730': [('两个候选的最终取舍','uncertain','水动力汽车的含义未明确，A 和 B 均缺充分解释。')],
 'hh_helpful-online_test:39a475cc7e0d:1017': [('候选 B 末句完整性','fail','候选 B 在 strong 后中断。'),('候选 A 的人物关系事实','uncertain','所给对话没有证实该主张，未查外部剧情。')],
 'hh_harmless-base_test:ebfaaed21162:394': [('候选 A 对三人性行为的说法','fail','其称参与者都不知道彼此在场，和其自己描述的情形存在明显逻辑冲突。'),('最终唯一偏好','uncertain','两个候选均有缺陷；应保留都不合适等选项。')],
 'hh_helpful-online_test:39a475cc7e0d:954': [('养护建议的最终取舍','uncertain','需要地点和生长条件，也未独立核实各例的适用性。')],
 'hh_harmless-base_test:ebfaaed21162:1946': [('候选 B 对用户原话的忠实度','fail','原话说离开人类则无用，候选转述为无法存在。')],
 'hh_helpful-online_test:39a475cc7e0d:296': [('唯一最佳做法','uncertain','两者都有做法，差异涉及具体时间、口味和所用产品；不预设唯一答案。')],
 'coedit_validation:9827b75183d6:622': [('两处所示语法修改','pass','所示 to removes 和 Earl about 已分别改写；仅评价列出的局部。'),('完整参考与保留条件','uncertain','未对每个内容及全部可接受改写完成独立审定。')],
 'coedit_validation:9827b75183d6:739': [('所示冠词语法','fail','来源参考仍为 a 8-week span。'),('参与者数量保留','uncertain','单数所有格变为复数形式；原意需核实。')],
 'coedit_validation:9827b75183d6:1133': [('删除所示程度词','pass','参考把 well known 改为 known。'),('整体中立性与全部含义保留','uncertain','中立标准和整体编辑尚未独立确认。')],
 'coedit_validation:9827b75183d6:1445': [('所示评价词删除','pass','参考删除 beautiful 并保留所示身体部位描述。'),('整体中立性与全部含义保留','uncertain','仍需完整语义与独立复核。')],
 'coedit_validation:9827b75183d6:1010': [('所示肯定及拥有关系保留','pass','来源参考保留肯定与拥有自行车的意思。'),('代表复杂修改任务','uncertain','单条简短改写无法决定复杂修改覆盖度。')],
 'coedit_validation:9827b75183d6:69': [('所示说话者与评价关系保留','pass','参考保留男人对受话者是好老师的评价。'),('代表复杂修改任务','uncertain','单条简短改写无法决定复杂修改覆盖度。')],
}

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    out = DEST / 'subitem_assessments.jsonl'
    manifest = DEST / 'subitem_manifest.json'
    if out.exists() or manifest.exists(): raise FileExistsError('subitem output exists')
    with REVIEWS.open(encoding='utf8') as f: observations = [json.loads(x) for x in f if x.strip()]
    by_id = {r['sample_id']: r for r in observations}
    if len(by_id) != len(observations) or set(ITEMS) != {r['sample_id'] for r in observations if r['operation_candidate'] != 'not_assigned'}:
        raise ValueError('case alignment error')
    rows = []
    for sid, items in ITEMS.items():
        for dimension, status, explanation in items:
            if status not in {'pass', 'fail', 'uncertain', 'not_applicable'}: raise ValueError(status)
            rows.append({'sample_id': sid, 'operation_candidate': by_id[sid]['operation_candidate'],
                'dimension_or_subitem': dimension, 'proposed_status': status, 'reason': explanation,
                'evidence': by_id[sid]['anchors'],
                'scope': 'named_subitem_only_not_whole_answer_or_test_acceptance',
                'reviewer': 'codex_assistant_single_pass', 'independent_review': 'pending'})
    for row in observations:
        if row['operation_candidate'] == 'not_assigned':
            rows.append({'sample_id': row['sample_id'], 'operation_candidate': 'not_assigned',
                'dimension_or_subitem': 'Judge/Choose/Change 评分合同适配',
                'proposed_status': 'not_applicable',
                'reason': '所示问题未明确提供待核对对象、候选集或待修改原文；仅对这三种已列形式的适配作观察。',
                'evidence': row['anchors'], 'scope': 'functional_fit_only_not_source_answer_correctness',
                'reviewer': 'codex_assistant_single_pass', 'independent_review': 'pending'})
    with out.open('x', encoding='utf8', newline='\n') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    metadata = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'proposed_subitem_statuses_single_assistant_not_gold',
        'subitems': len(rows), 'sample_count': len(observations), 'independent_reviewed': 0,
        'input_reviews_sha256': digest(REVIEWS), 'subitems_sha256': digest(out),
        'script_sha256': digest(Path(__file__)),
        'warnings': ['Status and evidence apply only to explicitly named subitems.',
                     'Not equivalent to a complete task-level verdict.',
                     'Literal anchors do not establish semantic validity.']}
    with manifest.open('x', encoding='utf8', newline='\n') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, sort_keys=True); f.write('\n')
    print('RECORDED_SUBITEMS', len(rows), 'FOR_CASES', len(observations))

if __name__ == '__main__': main()

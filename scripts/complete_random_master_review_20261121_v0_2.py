#!/usr/bin/env python3
"""Continue, without overwriting, the fixed training-side random review."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
from audit_train_passage_span_offsets_20261121_v0_1 import check_span

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'outputs/data_audits/random_master_quality_review_20261121_v0_1'
OUT = ROOT / 'outputs/data_audits/random_master_quality_review_20261121_v0_2'
EXPECTED = 'bcd326bda3f0b767f30aad9e45ee65306dcfcbf14a74cded04ec13d637cdb76d'


def r(status, scope, finding, anchors, action):
    return {'status': status, 'review_scope': scope, 'finding': finding,
            'anchors': [{'pointer': a, 'quote': b} for a, b in anchors], 'recommended_action': action}


NEW = {
1: r('conditional','合成表逐项核对','以表格为唯一材料时，C 的速度为 55 而非 54；所列四项的字段、标签及解释与该表相容。',[('/input/candidate_response/0/text','equal to 54'),('/reference/items/0/explanation','as 55')],'作为合成规则控制，不代表真实复杂审核。'),
2: r('conditional','合成表逐项核对','F 的座位数为 12 而非 13；该回答的四项字段、标签及解释与表格相容。',[('/input/candidate_response/0/text','equal to 13'),('/reference/items/0/explanation','as 12')],'作为合成规则控制；不当作真实车辆建议。'),
3: r('conditional','合成表逐项核对','C 的周转时间为 41 而非 44；该回答的四项字段、标签及解释与表格相容。',[('/input/candidate_response/1/text','equal to 44'),('/reference/items/1/explanation','as 41')],'作为合成规则控制。'),
4: r('conditional','合成表逐项核对','四项数值与表格关系相容，但 s1 和 s3 重复检查相同字段，信息覆盖较窄。',[('/input/candidate_response/0/text','Candidate A has memory_gb equal to 33'),('/input/candidate_response/2/text','Candidate A has memory_gb equal to 33')],'去除无必要重复或作为重复鲁棒性控制。'),
5: r('conditional','合成多约束与弃答','F 的成本未知、其他两项不失败，按题目明确规则应弃答；参考给 insufficient_data。',[('/input/instruction','If any candidate with no failed limit has a missing value, abstain'),('/reference/reason','insufficient_data')],'合成控制；不代表复杂现实取舍。'),
6: r('conditional','合成表逐项核对','C 的成本为 159 而非 158；所列四项字段、标签及解释与该表相容。',[('/input/candidate_response/0/text','equal to 158'),('/reference/items/0/explanation','as 159')],'作为合成规则控制。'),
7: r('conditional','合成多约束与弃答','B 的费用未知而座位和油耗满足给定限值，按明确规则应弃答。',[('/input/instruction','If any candidate with no failed limit has a missing value, abstain'),('/reference/reason','insufficient_data')],'合成控制；不代表复杂现实取舍。'),
8: r('conditional','合成多约束与弃答','五个候选各至少有一个条件不满足，因此按题目规则无合格候选并弃答。',[('/input/instruction','If none is eligible, abstain'),('/reference/reason','no_eligible_candidate')],'合成控制；保留逐项核对。'),
9: r('conditional','合成多约束与弃答','A、C、D、E 超出价格上限，B 低于最低速度；参考弃答符合题目规则。',[('/input/instruction','If none is eligible, abstain'),('/reference/reason','no_eligible_candidate')],'合成控制；保留逐项核对。'),
10: r('conditional','合成多约束与选择','B 满足三项限制；A、C、D 各有一项失败，故 B 是唯一合格项。',[('/input/instruction','select the eligible candidate with the lowest cost'),('/reference/decision','B')],'合成控制，不能说明多个合理方案的真实权衡能力。'),
11: r('conditional','合成多约束与选择','D 满足三项限制，A、B、C 均至少一项失败，参考选择 D 合乎规则。',[('/input/instruction','select the eligible candidate with the lowest cost'),('/reference/decision','D')],'合成控制。'),
43: r('defer','选择题的条件','冷却岩浆可形成矿物，但河流沉积、风化及土壤中的矿物也需界定；题干没给形成过程或环境概率。',[('/input/question','most likely to form'),('/input/candidates/0/text','cooled magma')],'补充地质条件与可靠来源，再确定单一选项。'),
86: r('defer','多语答案与坐标','全文字节坐标经段落起点换算后可对回目标文本；泰卢固语问题及回答的语义尚需可靠复核。',[('/reference/output_text','409'),('/input/passage','409')],'保留原始全文坐标及转换结果；不把位置匹配当语义通过。'),
87: r('defer','多语答案与坐标','全文字节坐标换算后可对回 1871년；问题中“开始”的指代范围及韩文语义仍需独立复核。',[('/reference/output_text','1871년'),('/input/passage','1871년')],'保留原始全文坐标及转换结果；不把位置匹配当语义通过。'),
88: r('defer','多语答案与坐标','全文字节坐标换算后可对回阿拉伯文目标；此处尚未完成阿拉伯文语义独立复核。',[('/reference/output_text','مدينة بنما'),('/input/passage','مدينة بنما')],'保留原始全文坐标及转换结果；不把位置匹配当语义通过。'),
89: r('issue','题意歧义','参考把 3 times bigger 和 5 times bigger 分别解释为 3 倍和 5 倍；这些措辞也可能被理解为增加 3 倍和 5 倍。',[('/input/question','5 times bigger'),('/reference/output_text','x + 3x + 5x')],'明确使用 times as large 等措辞；不把唯一数字当无歧义标准。'),
90: r('conditional','摘要事实与归因','材料说明桥接微软两个园区、总成本及微软出资，并分别引述市长支持与监督组织反对。',[('/input/material','contributing $17.5 million'),('/reference/output_text','about half of the $36 million')],'限定为文章中的各方观点和当时项目成本。'),
91: r('defer','摘要归因与推断','作者呼吁国会改变日期，也希望候选人承诺改变；摘要写下届总统与国会合作是综合表达而非原文直接陈述。',[('/input/material','time Congress changed'),('/reference/output_text','Next president should work with Congress')],'标明是综合推断或改为分别归因于国会与候选人。'),
92: r('defer','摘要范围与归因','材料就克钦邦说停火不足以带来持久和平，还需政治解决；摘要压缩为停火和政治和解。',[('/input/material','A cease-fire is not enough'),('/reference/output_text','cease-fire and political reconciliation')],'区分地区及“停火不足，还需政治解决”的限定。'),
93: r('issue','文本编码','文章包含明显乱码“militaryâ€”a”，虽不妨碍主要摘要内容对应，但会污染训练文本。',[('/input/material','militaryâ€”a'),('/reference/output_text','voluntary national service')],'仅在保留原文和能确认编码转换时修复；否则隔离受损材料。'),
94: r('conditional','摘要事实与归因','材料记载教授在课堂哺乳、校报询问以及围绕托育的讨论；摘要与材料主要陈述相符。',[('/input/material','began nursing'),('/reference/output_text','emergency child care')],'保留作者观点和报道时点；此处未外查。'),
95: r('conditional','摘要事实与归因','材料将改革、停火与会晤分别归于总统的表述，参考也使用 says。',[('/input/material','submitting in six years a bid'),('/reference/output_text','2020 EU membership bid')],'不把总统声明当独立核实的停火事实。'),
97: r('conditional','摘要事实与归因','材料说法院受理亲子诉讼研究，女子指称存在关系；摘要保留 alleges。',[('/input/material','accepted the case for study'),('/reference/output_text','alleges')],'受理不等于亲子关系已证。'),
98: r('conditional','摘要事实与归因','材料记 Fenninger 冠军、Vonn 第三、Woods 观赛及 Miller 预计复出。',[('/input/material','finish third'),('/reference/output_text','Lindsey Vonn third')],'预计参加不等于比赛已经发生。'),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(record, pointer):
    value = record
    for part in pointer.lstrip('/').split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    sample = OLD / 'sampled_records.jsonl'
    if digest(sample) != EXPECTED:
        raise ValueError('sample snapshot changed')
    old_manifest = json.loads((OLD / 'review_manifest.json').read_text(encoding='utf-8'))
    old_file = OLD / 'reviews.jsonl'
    if digest(old_file) != old_manifest['outputs']['reviews.jsonl']:
        raise ValueError('old review snapshot changed')
    sampled = {x['review_item']: x for x in map(json.loads, sample.read_text(encoding='utf-8').splitlines())}
    reviews = [json.loads(x) for x in old_file.read_text(encoding='utf-8').splitlines()]
    for n in (13, 14, 15, 16, 17):
        rec = sampled[n]['record']; inp = rec['input']; ref = rec['reference']
        old, new, original = inp['old_text'], inp['replacement'], inp['original_text']
        span = ref['original_span']; a, b = span['start_char'], span['end_char']
        if original.count(old) != 1 or original[a:b] != old or ref['output_text'] != original[:a] + new + original[b:]:
            raise ValueError(f'redaction check failed: {n}')
        NEW[n] = r('conditional','精确遮盖与保留','目标文本唯一出现，参考只在该半开区间替换为标记；该检查不核实原文事实或语言深层语义。',
                   [('/input/old_text', old), ('/reference/output_text', new)],'作为字符串修改辅助任务，不能代表一般跨语言语义修改。')
        NEW[n]['mechanical_checks'] = {'unique_occurrence': True, 'original_span_matches': True,
                                       'exact_single_replacement_and_other_characters_preserved': True}
    for n in (39, 40, 41, 42):
        rec = sampled[n]['record']; inp = rec['input']; ref = rec['reference']
        original, old, new = inp['original_text'], inp['requested_old'], inp['requested_new']
        if old not in original or ref['edited_text'] != original.replace(old, new):
            raise ValueError(f'counterfactual replacement check failed: {n}')
        note = '逐字替换与练习合同一致；输出是反事实文本，不能当现实事实。'
        action = '标明反事实与精确替换任务性质，不充当一般语义修改。'
        if n == 42:
            note += '修改后 2022 年 10 月至 2022 年 6 月的时间顺序倒置。'
            action += ' 如用作一般文本需隔离时间矛盾。'
        NEW[n] = r('conditional','反事实逐字替换',note,[('/input/original_text', old),('/reference/edited_text',new)],action)
        NEW[n]['mechanical_checks'] = {'old_occurrences': original.count(old), 'exact_global_replacement': True}
    for n in (86, 87, 88):
        rec = sampled[n]['record']
        status, details = check_span(rec, rec['reference']['acceptable_source_spans'][0])
        if status != 'verified_document_byte_offset':
            raise ValueError(f'document offset check failed: {n} {status}')
        NEW[n]['mechanical_checks'] = {'status': status, **details}
    counts = defaultdict(Counter); holds = []; anchor_count = 0
    for row in reviews:
        n = row['review_item']
        if n in NEW:
            if row['review']['status'] != 'pending':
                raise ValueError(f'would overwrite a prior direct review: {n}')
            for anchor in NEW[n]['anchors']:
                val = resolve(sampled[n]['record'], anchor['pointer'])
                if not isinstance(val, str) or anchor['quote'] not in val:
                    raise ValueError(f'bad anchor {n}: {anchor}')
                anchor_count += 1
            row['review'] = NEW[n]
            row['review_version'] = 'v0.2'
        else:
            row['review_version'] = 'v0.1'
        counts[row['pool'] + '/' + str(row['operation'])][row['review']['status']] += 1
        if row['review']['status'] in ('issue', 'defer'):
            holds.append({k: row[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','review_item')} |
                         {'review_status': row['review']['status'], 'reason': row['review']['finding'], 'action': 'hold_pending_resolution'})
    OUT.mkdir(parents=True)
    dest, hold = OUT / 'reviews.jsonl', OUT / 'semantic_hold_keys.jsonl'
    dest.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in reviews), encoding='utf-8')
    hold.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in holds), encoding='utf-8')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'sample_sha256': EXPECTED,
                'prior_review_manifest_sha256': digest(OLD / 'review_manifest.json'), 'script_sha256': digest(Path(__file__)),
                'new_review_count': len(NEW), 'new_anchored_quotes_checked': anchor_count,
                'counts_by_stratum': {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
                'hold_key_count': len(holds), 'outputs': {p.name: digest(p) for p in (dest, hold)},
                'limits': ['One AI reviewer and a fixed random training-side sample; no independent reviewer.',
                           'Conditional means consistency within a limited stated scope, not final training approval.',
                           'Issue and defer are conservative holds, not a population error rate.',
                           'Source rights, privacy and train/test isolation are not decided by this review.',
                           'Existing training scripts do not automatically apply hold keys.',
                           'New round must use previously unseen samples and frozen candidate rules.']}
    (OUT/'review_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'counts_by_stratum': manifest['counts_by_stratum'], 'hold_count':len(holds),
                      'new_review_count':len(NEW)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

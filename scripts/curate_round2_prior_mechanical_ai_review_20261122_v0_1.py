#!/usr/bin/env python3
"""Upgrade 14 previously mechanical-only records with direct AI inspection."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT = ROOT / 'outputs/data_audits/ai_semantic_review_prior_mechanical_20261122_v0_1'

# claim id, candidate, field, claimed value, table value, result
JUDGE = {
 16: [('s1','C','memory_gb',65,65,'supported'),('s2','F','monthly_cost',65,62,'contradicted'),('s3','E','latency_ms',41,41,'supported'),('s4','C','monthly_cost',63,64,'contradicted')],
 31: [('s1','F','capacity_units',39,39,'supported'),('s2','E','capacity_units',50,49,'contradicted'),('s3','E','daily_cost',157,157,'supported'),('s4','E','daily_cost',158,157,'contradicted')],
 37: [('s1','E','turnaround_hours',19,18,'contradicted'),('s2','C','turnaround_hours',36,36,'supported'),('s3','D','turnaround_hours',22,23,'contradicted'),('s4','D','capacity_units',63,63,'supported')],
 54: [('s1','A','seat_count',33,33,'supported'),('s2','C','fuel_liters',106,107,'contradicted'),('s3','B','rental_cost',91,91,'supported'),('s4','B','seat_count',52,55,'contradicted')],
 57: [('s1','E','seat_count',23,23,'supported'),('s2','B','fuel_liters',55,52,'contradicted'),('s3','B','fuel_liters',52,52,'supported'),('s4','B','seat_count',36,39,'contradicted')],
 81: [('s1','E','latency_ms',62,62,'supported'),('s2','B','monthly_cost',250,247,'contradicted'),('s3','F','latency_ms',96,96,'supported'),('s4','A','memory_gb',58,59,'contradicted')],
 88: [('s1','F','turnaround_hours',42,39,'contradicted'),('s2','B','turnaround_hours',42,42,'supported'),('s3','C','turnaround_hours',35,36,'contradicted'),('s4','F','daily_cost',249,249,'supported')],
}

# candidate id to status, decision, reason and a direct explanation
CHOOSE = {
 28: ({'A':'ineligible','B':'ineligible','C':'eligible','D':'ineligible','E':'eligible'},'C','lowest_cost_eligible_then_id','A 超预算，B 和 D 容量不足；C、E 合格，C 的成本180低于 E 的183。'),
 30: ({'A':'eligible','B':'ineligible','C':'eligible','D':'ineligible'},'A','lowest_cost_eligible_then_id','B、D 延迟超47；A、C 合格，A 的成本208低于 C 的253。'),
 36: ({'A':'ineligible','B':'ineligible','C':'ineligible','D':'ineligible','E':'ineligible','F':'ineligible'},None,'no_eligible_candidate','A、E 油耗超40，B、C 成本超211，D、F 座位少于61；全部不合格，应弃答。'),
 66: ({'A':'eligible','B':'ineligible','C':'ineligible'},'A','lowest_cost_eligible_then_id','A 三项合格；B、C 的周转时间分别为101、106，高于96。'),
 68: ({'A':'ineligible','B':'ineligible','C':'ineligible','D':'ineligible','E':'unknown'},None,'insufficient_data','A、C、D 交付超48，B 速度低于17；E 速度缺失且其他条件合格，按题目规则弃答。'),
 110: ({'A':'unknown','B':'eligible','C':'ineligible'},None,'insufficient_data','A 成本缺失且其他条件合格，B 合格，C 周转60超过47；依明示规则仍须弃答。'),
 111: ({'A':'ineligible','B':'eligible','C':'ineligible','D':'ineligible','E':'ineligible','F':'eligible'},'B','lowest_cost_eligible_then_id','A、E 超预算，C 座位不足，D 油耗超限；B、F 合格，B 的184低于 F 的190。'),
}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if BASE['digest'](BASE['SAMPLE']) != BASE['SAMPLE_SHA']:
        raise ValueError('frozen sample hash mismatch')
    samples = {r['review_item']: r for r in map(json.loads, BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
    prior_file = ROOT / 'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1/reviews.jsonl'
    prior = {r['round2_review_item']: r for r in map(json.loads, prior_file.read_text(encoding='utf-8').splitlines())}
    rows = []

    def append(item, finding, details, scope):
        r = samples[item]
        assert prior[item]['review']['status'] == 'mechanical_match_only', item
        rows.append({'round2_review_item': item, 'pool': r['pool'], 'source_path': r['source_path'],
                     'source_sha256': r['source_sha256'], 'source_line_1based': r['source_line_one_based'],
                     'sample_id': r['sample_id'], 'operation': r['record']['operation'],
                     'source_dataset_id': r['record']['source']['dataset_id'],
                     'review': {'status': 'conditional_consistent', 'review_scope': scope, 'finding': finding,
                                'itemized_evidence': details,
                                'task_limit': '合成表格和明确数值规则；不代表真实复杂判断或权衡质量。'},
                     'reviewer': 'current_assistant_single_ai_reviewer',
                     'rights_status': 'not_decided_by_this_review', 'split_isolation_status': 'not_decided_by_this_review',
                     'approval_for_training_or_test': False})

    for item, claims in JUDGE.items():
        z = samples[item]['record']; x = z['input']; ref = z['reference']
        candidates = {v['id']: v for v in x['case']['candidates']}
        texts = {v['item_id']: v['text'] for v in x['candidate_response']}
        answers = {v['item_id']: v for v in ref['items']}
        details = []
        for claim_id, candidate, field, stated, observed, label in claims:
            expected_text = f'Candidate {candidate} has {field} equal to {stated}.'
            answer = answers[claim_id]
            assert texts[claim_id] == expected_text and candidates[candidate][field] == observed, item
            assert answer['label'] == label and answer['evidence'] == {'candidate_id': candidate, 'field': field, 'observed': observed}, item
            assert str(observed) in answer['explanation'] and str(stated) in answer['explanation'], item
            details.append({'claim_id': claim_id, 'candidate_id': candidate, 'field': field,
                            'claim_value': stated, 'table_value': observed, 'label': label,
                            'basis': '表中值与主张相同' if stated == observed else '表中值与主张不同'})
        append(item, '逐项查看四个值、引用对象及参考结论，所检查范围内与表一致。', details, '逐项主张、证据和理由')

    for item, (manual_status, decision, reason, finding) in CHOOSE.items():
        z = samples[item]['record']; case = z['input']['case']; ref = z['reference']
        fields, limits = case['fields'], case['limits']
        assignments = [(fields['cost'], '<=', limits['maximum_cost']),
                       (fields['minimum'], '>=', limits['minimum_requirement']),
                       (fields['maximum'], '<=', limits['maximum_requirement'])]
        refs = {v['candidate_id']: v for v in ref['candidate_assessments']}
        details = []
        for candidate in case['candidates']:
            cid = candidate['id']; checks = []
            for field, op, bound in assignments:
                observed = candidate[field]
                passes = None if observed is None else (observed <= bound if op == '<=' else observed >= bound)
                checks.append({'field': field, 'observed': observed, 'operator': op, 'limit': bound, 'passes': passes})
            expected = 'ineligible' if False in [v['passes'] for v in checks] else ('unknown' if None in [v['passes'] for v in checks] else 'eligible')
            assert manual_status[cid] == expected and refs[cid]['status'] == expected and refs[cid]['checks'] == checks, item
            details.append({'candidate_id': cid, 'status': expected, 'checks': checks})
        assert ref['decision'] == decision and ref['reason'] == reason and ref['abstain'] == (decision is None), item
        append(item, finding, details, '候选逐项约束、相对成本与弃答')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prior_mechanical_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        BASE['write_jsonl'](stage / 'reviews.jsonl', rows)
        result = {'created_utc': datetime.now(timezone.utc).isoformat(),
                  'status': 'direct_ai_review_upgrades_mechanical_not_training_approval',
                  'sample_sha256': BASE['digest'](BASE['SAMPLE']), 'prior_file_sha256': BASE['digest'](prior_file),
                  'script_sha256': BASE['digest'](Path(__file__)), 'review_count': len(rows),
                  'counts_by_operation': dict(Counter(r['operation'] for r in rows)),
                  'reviews_sha256': BASE['digest'](stage / 'reviews.jsonl'),
                  'limits': ['Single AI reviewer; no independent adjudication.',
                             'Synthetic table tasks are structurally narrow.',
                             'Rights, privacy, and split isolation not resolved.']}
        (stage / 'review_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'reviewed': len(rows), 'operations': result['counts_by_operation']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

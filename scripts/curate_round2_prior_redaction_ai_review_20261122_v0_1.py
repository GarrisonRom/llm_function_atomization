#!/usr/bin/env python3
"""Record direct review of five previously mechanical-only exact edits."""
from datetime import datetime, timezone
from pathlib import Path
import json
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT = ROOT / 'outputs/data_audits/ai_semantic_review_prior_redaction_20261122_v0_1'
NOTES = {
    144: '孟加拉语原文指定书名被单次替换，周围引号和其他字符保留；这只是字面替换。',
    146: '只遮盖指定的 July 3, 1969；前文单独出现的 1969 保留符合只修改指定片段的指令。',
    155: '指定句子本身被替换，目标片段外的句号保留，符合逐字符保留要求。',
    158: '目标片段包括两侧引号和末尾句点，参考一并替换；这是指定字符串的精确编辑而非隐私或内容匿名化。',
    175: '只遮盖俄语地点 Кубе，人物名和日期仍在；可满足字面编辑要求，但不能认为已匿名。',
}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if BASE['digest'](BASE['SAMPLE']) != BASE['SAMPLE_SHA']:
        raise ValueError('frozen sample hash mismatch')
    samples = {r['review_item']: r for r in map(json.loads, BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
    prior_path = ROOT / 'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1/reviews.jsonl'
    prior = {r['round2_review_item']: r for r in map(json.loads, prior_path.read_text(encoding='utf-8').splitlines())}
    rows = []
    for item, finding in NOTES.items():
        r = samples[item]; z = r['record']; x = z['input']; ref = z['reference']
        assert prior[item]['review']['status'] == 'mechanical_match_only'
        assert z['function_id'] == 'multilingual_exact_span_redaction'
        original, old = x['original_text'], x['old_text']
        assert original.count(old) == 1 and ref['output_text'] == original.replace(old, x['replacement'], 1)
        span = ref['original_span']
        assert original[span['start_char']:span['end_char']] == old == span['text']
        rows.append({'round2_review_item': item, 'pool': r['pool'], 'source_path': r['source_path'],
                     'source_sha256': r['source_sha256'], 'source_line_1based': r['source_line_one_based'],
                     'sample_id': r['sample_id'], 'operation': z['operation'], 'source_dataset_id': z['source']['dataset_id'],
                     'review': {'status': 'conditional_consistent', 'review_scope': '指定字符串替换、边界与外部字符保留',
                                'finding': finding, 'anchors': [{'pointer':'/input/old_text','quote':old},
                                                                {'pointer':'/input/replacement','quote':x['replacement']}],
                                'task_limit':'逐字符编辑不证明语义修改、一般隐私去标识或来源内容的真实性。'},
                     'reviewer':'current_assistant_single_ai_reviewer', 'rights_status':'not_decided_by_this_review',
                     'split_isolation_status':'not_decided_by_this_review', 'approval_for_training_or_test':False})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prior_redaction_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        BASE['write_jsonl'](stage/'reviews.jsonl', rows)
        manifest = {'created_utc':datetime.now(timezone.utc).isoformat(),
                    'status':'direct_ai_review_upgrades_mechanical_not_training_approval',
                    'sample_sha256':BASE['digest'](BASE['SAMPLE']), 'prior_file_sha256':BASE['digest'](prior_path),
                    'script_sha256':BASE['digest'](Path(__file__)), 'review_count':len(rows),
                    'reviews_sha256':BASE['digest'](stage/'reviews.jsonl'),
                    'limits':['Single AI reviewer; no independent adjudication.',
                              'Checks a narrow exact edit contract, not anonymization.',
                              'Rights, privacy and split isolation remain unresolved.']}
        (stage/'review_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'reviewed':len(rows)}))


if __name__ == '__main__':
    main()

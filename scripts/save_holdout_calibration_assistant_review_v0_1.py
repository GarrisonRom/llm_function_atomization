#!/usr/bin/env python3
"""Save individually read calibration examples; no protected responses used."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'outputs/data_audits/natural_holdout_20261120/calibration_assistant_review_v0_1'
QUEUE = DIR / 'selected_queue.jsonl'
DEST = DIR / 'assistant_observations.jsonl'
SUMMARY = DIR / 'assistant_observations_manifest.json'

# sample, task-type observation, reference observation, task anchor, response anchor, note
REVIEWS = [
('ultrachat:test_sft:c18fd6e77395:20153','code_generation','issue','write a program','for I in 2 to n * 2 by 2 loop','这是新建 VHDL 程序而非修改现有代码；目标循环使用 by 2，但未做编译，需 VHDL 工具链和专家检查语法。'),
('ultrachat:test_sft:c18fd6e77395:22041','grounded_explanation','partly_supported','How does the article suggest','creating sensational headlines','题目是根据文章解释媒体失职，而非更改文章；回答提到的 sensational 动机比材料直接表述更强，需区分推断与文本依据。'),
('ultrachat:test_sft:c18fd6e77395:14538','explanation','unresolved','Explain the key steps','DNA polymerase III','要求解释 DNA 复制而非修改现有状态；参考涉及具体酶和机制，跨生物类型的适用性需要专业复核。'),
('ultrachat:test_sft:c18fd6e77395:11881','code_generation','unresolved','Write a PHP script','checkdnsrr($domain, \'MX\')','要求新写验证脚本而非编辑；仅检查 MX 的含义、格式覆盖、输入边界和安全性需代码及邮件标准复核，未执行。'),
('ultrachat:test_sft:c18fd6e77395:8798','analytic_synthesis','issue','Use relevant studies and research','A study conducted by the National Institute','要求研究支持的分析；回答泛称机构和研究并给比例，但未提供可识别的研究题名、作者或链接，无法据此复核所引研究。'),
('ultrachat:test_sft:c18fd6e77395:20229','comparison_or_synthesis','partly_supported','Distinguish and evaluate','Video Editing Software','要求比较并评价软件类型；回答罗列功能和实例，但缺少可核对的效果评价标准或类型间明确取舍。'),
('ultrachat:test_sft:c18fd6e77395:21950','grounded_explanation','plausible_narrow','How can psychologists and teachers help','a 15-minute block of time','问题要求按文章解释建议；回答提及元认知、停止切换及十五分钟加一分钟休息，与材料相应段落对齐。'),
('ultrachat:test_sft:c18fd6e77395:53','analytic_synthesis','partly_supported','Evaluate the potential impact','This leads to increased customer retention','要求评估潜在影响及风险；回答提出办法和部分风险，但把提升留存、频次与收入写成确定结果，没有提供实证依据。'),
('ultrachat:test_sft:c18fd6e77395:6655','grounded_recommendations','partly_supported','How can SME hotels or guesthouses compete','personalized customer service and local experiences','回答给建议并沿用客户旅程思路；个性化服务及当地体验属于补充建议，不能当成提供材料已明确陈述的证据。'),
('ultrachat:test_sft:c18fd6e77395:9272','list_recommendations','unresolved','recommend some historical sites','The Appian Way','这是列举景点推荐，未给个人标准或方案取舍；具体地点与历史描述需要独立资料核验。'),
('ultrachat:test_sft:c18fd6e77395:20788','list_recommendations','partly_supported','healthy and easy-to-prepare meals','Lentil soup','参考提供多种餐食和简要做法，但没有根据限制、时间或偏好比较并选择；健康与易做程度因人和条件而异。'),
('ultrachat:test_sft:c18fd6e77395:9951','recipe_generation','partly_supported','step-by-step instructions','Tips and substitutions','任务是生成食谱；参考有食材、顺序和替代建议，但没有明确陈述所需的成品质地，多种合格方案均可能存在。'),
('ultrachat:test_sft:c18fd6e77395:8097','creative_generation','issue','a descriptive paragraph','As a gentle breeze passes','回答包含两个以空白行分隔的段落，而用户要求一个段落；以空白分词计 285 词，达到 150 词下限。'),
('ultrachat:test_sft:c18fd6e77395:17798','creative_generation','issue','a minimum of 1000 words','As I stepped out of the spacecraft','按空白分词目标回答为 637 词，未达到 1,000 词下限；写出了返地球结局，其他文学质量可有不同判断。'),
('ultrachat:test_sft:c18fd6e77395:6059','creative_generation','partly_supported','red herrings, and character development','As they searched for the killer','参考提到怀疑和线索，但多数线索与误导没有具体展示、人物内心也很少展开；文学质量需要依据明确合同共同评判。'),
('ultrachat:test_sft:c18fd6e77395:1567','technical_generation','partly_supported','code snippets and examples to help developers implement each feature','AVAudioRecorder','回答给了录放音片段，但个性化部分只有数据类型清单而无实现示例；代码能否编译和运行尚未验证。'),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rows = {r['sample_id']: r for r in map(json.loads, QUEUE.open(encoding='utf8'))}
    out, seen = [], set()
    for sid, observed, finding, task_quote, target_quote, note in REVIEWS:
        if sid in seen or sid not in rows:
            raise ValueError('missing or duplicate case: ' + sid)
        seen.add(sid)
        row = rows[sid]
        if task_quote not in row['task'] or target_quote not in row['source_response']:
            raise ValueError('missing literal anchor: ' + sid)
        if sid.endswith(':17798') and len(row['source_response'].split()) != 637:
            raise ValueError('word count changed')
        if sid.endswith(':8097'):
            if len(row['source_response'].split()) != 285 or len(re.split(r'\n\s*\n', row['source_response'].strip())) != 2:
                raise ValueError('paragraph/word count changed')
        out.append({'sample_id': sid, 'assignment_cue_only': row['assignment_cue_only'],
                    'observed_task_type_not_final_label': observed, 'finding_within_visible_scope': finding,
                    'input_quote': task_quote, 'reference_quote': target_quote, 'observation': note,
                    'reviewer': 'codex_assistant_single_pass',
                    'review_status': 'calibration_assistant_observation_human_review_pending',
                    'external_fact_or_execution_check': 'not_done'})
    if set(rows) != seen:
        raise ValueError('not all selected calibration examples reviewed')
    with DEST.open('x', encoding='utf8', newline='\n') as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    result = {'status': 'assistant_single_pass_calibration_only_not_test_acceptance',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(out),
              'counts_by_assigned_cue': dict(Counter(x['assignment_cue_only'] for x in out)),
              'findings': dict(Counter(x['finding_within_visible_scope'] for x in out)),
              'queue_sha256': sha(QUEUE), 'script_sha256': sha(Path(__file__).resolve()),
              'observations_sha256': sha(DEST),
              'limitations': ['Length-filtered, small calibration examples; no population error estimate.',
                  'Cue and task-type observations are not final functional labels.',
                  'Assistant pass is not independent human or expert verification.',
                  'No protected-candidate reference is part of this review.']}
    with SUMMARY.open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('CALIBRATION_OBSERVATIONS_SAVED', len(out), flush=True)


if __name__ == '__main__':
    main()

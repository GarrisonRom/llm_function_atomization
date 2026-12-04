#!/usr/bin/env python3
"""Make frozen anonymous representatives readable with their original prompts."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/unlabeled_span_mil_v0_1/unlabeled_structure_refined'
DATA = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
SOURCE = BASE / 'decoded_representatives_v0_1.jsonl'
SUMMARY = BASE / 'decoded_representatives_v0_1_summary.json'
DEST = ROOT / 'docs/research/anonymous_span_representatives_20261120.md'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def quote(value):
    return '\n'.join('> ' + line for line in value.strip().splitlines())


def main():
    if DEST.exists():
        raise FileExistsError('refusing to overwrite ' + str(DEST))
    summary = json.loads(SUMMARY.read_text(encoding='utf8'))
    if summary['status'] != 'complete' or summary['output_sha256'] != sha(SOURCE):
        raise ValueError('decoded representatives or provenance changed')
    representatives = [json.loads(line) for line in SOURCE.read_text(encoding='utf8').splitlines()]
    wanted = {r['sample_id'] for r in representatives}
    if len(representatives) != 64:
        raise ValueError('unexpected representative count')
    found = {}
    for name in ('candidate_train.jsonl.gz', 'candidate_validation.jsonl.gz'):
        with gzip.open(DATA / name, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['sample_id'] not in wanted:
                    continue
                if row['sample_id'] in found:
                    raise ValueError('duplicate source sample across dataset partitions')
                found[row['sample_id']] = row
    if set(found) != wanted:
        raise ValueError('could not recover every original prompt')
    text = ['# 匿名梯度簇的代表片段：原始问题、span 和完整参考回答', '',
            '日期：2026-11-20。下列片段选自已冻结的无监督梯度簇；每簇 8 个，合计 64 个。', '',
            '对每个 span，先对其内部逐 token SFT 梯度求和，再在 512 维近似空间中按余弦相似度发现簇；',
            '这里按接近簇中心选择展示片段，同一簇内最多展示同一回答一次。',
            '功能是事后附上的**整条回答的标签**，不等于片段自身的人工标注。',
            '原始答案为上游训练参考，并未逐条审核；不应将内容视为事实真值。',
            '5～15 个 token 可能从单词或句子中间开始或结束。', '',
            '数据来源：NVIDIA HelpSteer3，经本项目候选数据处理。每段保留样本编号以便溯源。', '']
    last = None
    counts = Counter()
    for rep in representatives:
        cluster = rep['anonymous_cluster']
        if cluster != last:
            text.extend(['## 匿名簇 C' + str(cluster), ''])
            last = cluster
        counts[cluster] += 1
        row = found[rep['sample_id']]
        if row['operation'] != rep['answer_function_weak_label_posthoc']:
            raise ValueError('operation mismatch')
        tokenized = row['tokenized']
        tokens = tokenized['input_ids'][tokenized['prompt_length']:]
        if tokens[rep['start']:rep['end']] != rep['span_token_ids']:
            raise ValueError('reference target token coordinates mismatch')
        text.extend(['### 片段 ' + str(counts[cluster]), '',
            '- 回答级标签：' + rep['answer_function_weak_label_posthoc'] +
            '；原 SFT 第 ' + str(rep['step']) + ' 步；token 区间 `[' + str(rep['start']) + ', ' + str(rep['end']) + ')`。',
            '- 近似空间到簇中心的余弦：' + format(rep['core_cosine_in_sketch'], '.3f') + '。',
            '- 样本：`' + rep['sample_id'] + '`。', '', '**选中的 span**', '', quote(rep['span_text']), '',
            '**原始输入**', '', quote(row['prompt']), '', '**完整参考回答**', '',
            quote(rep['complete_reference_answer']), ''])
    if set(counts) != set(range(8)) or any(n != 8 for n in counts.values()):
        raise ValueError('representative cluster counts differ')
    with DEST.open('x', encoding='utf8', newline='\n') as stream:
        stream.write('\n'.join(text) + '\n')
    print('ANONYMOUS_SPAN_REVIEW_COMPLETE', str(DEST), 'sha256', sha(DEST), flush=True)


if __name__ == '__main__':
    main()

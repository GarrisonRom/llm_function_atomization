#!/usr/bin/env python3
"""Audit a post-hoc instruction-template signal inside one controlled stratum."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    assignment_path = ROOT / cfg['cluster_directory'] / 'assignments_k4.jsonl'
    assignments = {}
    with assignment_path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['operation'] == 'choose':
                assignments[row['sample_id']] = row
    templates = defaultdict(set)
    results = defaultdict(lambda: defaultdict(lambda: {'instruction_variant': Counter(), 'choice': Counter()}))
    samples = {'candidate_train': [], 'candidate_validation': []}
    sources = [('candidate_train', data / 'train_choose.jsonl.gz'),
               ('candidate_validation', data / 'development_both_views.jsonl.gz')]
    for split, path in sources:
        with gzip.open(path, 'rt', encoding='utf8') as stream:
            for line in stream:
                row = json.loads(line)
                sample = row['sample_id']
                if (sample not in assignments or assignments[sample]['split'] != split
                        or row['task_family'] != 'chinese_counterfactual_edit'
                        or row['source_dataset'] != 'wikipedia_zh_20231101' or row['language'] != 'zh'):
                    continue
                n = len(row['tokenized']['input_ids']) - row['tokenized']['prompt_length']
                if not 9 <= n <= 32:
                    continue
                spans = [s for s in row['input_spans'] if s['role'] == 'task_instruction']
                if len(spans) != 1 or spans[0]['field'] != 'prompt':
                    raise ValueError('unexpected instruction span')
                span = spans[0]
                text = row['prompt'][span['start']:span['end']]
                variant = str(row['instruction_variant'])
                templates[variant].add(text)
                cluster = assignments[sample]['cluster']
                target = json.loads(row['target'])
                results[split][cluster]['instruction_variant'][variant] += 1
                results[split][cluster]['choice'][str(target.get('choice'))] += 1
                samples[split].append(sample)
    if len(samples['candidate_train']) != 500 or len(samples['candidate_validation']) != 100:
        raise ValueError('unexpected stratum sample count')
    if set(templates) != {'0', '1'} or any(len(text) != 1 for text in templates.values()):
        raise ValueError('instruction templates are not unique')
    mapping = {cluster: min(group['instruction_variant'], key=lambda v: (-group['instruction_variant'][v], v))
               for cluster, group in results['candidate_train'].items()}
    correct = sum(group['instruction_variant'].get(mapping.get(cluster), 0)
                  for cluster, group in results['candidate_validation'].items())
    dest = run / 'instruction_cluster_audit'
    partial = dest.with_name(dest.name + '.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    partial.mkdir(parents=True)
    report = {'status': 'complete_exploratory_posthoc', 'stratum': {'operation': 'choose',
              'task_family': 'chinese_counterfactual_edit', 'source_dataset': 'wikipedia_zh_20231101',
              'language': 'zh', 'target_tokens_including_eos': '09-32'},
              'samples_by_split': {split: len(v) for split, v in samples.items()},
              'counts': {split: {str(cluster): {key: dict(value) for key, value in group.items()}
                                  for cluster, group in sorted(clusters.items())}
                         for split, clusters in results.items()},
              'train_cluster_to_majority_variant': mapping,
              'development_correct_from_cluster': correct,
              'development_accuracy_from_cluster': correct / len(samples['candidate_validation']),
              'instruction_templates': {key: next(iter(values)) for key, values in templates.items()},
              'development_sample_ids': sorted(samples['candidate_validation']),
              'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
              'assignments_sha256': sha(assignment_path),
              'source_sha256': {split: sha(path) for split, path in sources},
              'limitations': ['The subgroup was selected after inspecting existing development results.',
                  'The variants are associated with clusters; observational co-occurrence does not identify cause.',
                  'The 100 development views share a familiar task family and two templates with training.',
                  'Choice label counts and other metadata are post-cluster audits, not training features.']}
    (partial / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(partial, dest)
    print('INSTRUCTION_CLUSTER_AUDIT_COMPLETE', 'development', correct, '/', len(samples['candidate_validation']), flush=True)


if __name__ == '__main__':
    main()

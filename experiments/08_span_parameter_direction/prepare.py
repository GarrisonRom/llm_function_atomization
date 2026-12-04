#!/usr/bin/env python3
"""Create a fixed, source-disjoint directional-intervention experiment plan."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rank(seed, partition, family, pair):
    return sha256(f'{seed}|{partition}|{family}|{pair}'.encode()).hexdigest()


def read_rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def groups(rows, ops, split):
    result = defaultdict(dict)
    for row in rows:
        if row['split'] != split or row['operation'] not in ops:
            raise ValueError('unexpected data split or operation')
        pair, op = row['pair_id'], row['operation']
        if op in result[pair]:
            raise ValueError(f'duplicate pair and operation {pair} {op}')
        enc = row['tokenized']
        if not (0 < enc['prompt_length'] < len(enc['input_ids'])):
            raise ValueError('invalid prompt/target token boundary')
        if len(enc['target_roles']) != len(enc['input_ids']) - enc['prompt_length']:
            raise ValueError('role alignment mismatch')
        result[pair][op] = row
    for pair, group in result.items():
        if set(group) != set(ops):
            raise ValueError(f'incomplete paired views: {pair}')
        values = list(group.values())
        for row in values[1:]:
            for key in ('task_family', 'material_sha256', 'group_keys'):
                if row[key] != values[0][key]:
                    raise ValueError(f'paired metadata differs: {pair} {key}')
    return dict(result)


def source_set(pair_rows):
    return {json.dumps(k, ensure_ascii=False, sort_keys=True)
            for group in pair_rows.values() for k in next(iter(group.values()))['group_keys']}


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    data = ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    if manifest.get('status') != 'complete_candidate_labels_unreviewed':
        raise ValueError('unexpected data status')
    paths = [data / f'train_{op}.jsonl.gz' for op in cfg['operations']] + [data / 'development_both_views.jsonl.gz']
    for path in paths:
        if sha(path) != manifest['files'][path.name]['sha256']:
            raise ValueError('source hash mismatch: ' + str(path))
    training = []
    for path in paths[:-1]:
        training.extend(read_rows(path))
    development = [row for row in read_rows(paths[-1]) if 'original_sample_id' not in row]
    train = groups(training, cfg['operations'], 'candidate_train')
    dev = groups(development, cfg['operations'], 'candidate_validation')
    if len(train) != 2500 or len(dev) != 500:
        raise ValueError('unexpected matched population')
    if source_set(train) & source_set(dev):
        raise ValueError('train and development source-group overlap')
    selected = {'discovery': {}, 'tuning': {}, 'evaluation': {}}
    excluded = Counter()
    for family in cfg['families']:
        pool = []
        for pair, item in train.items():
            if item['change']['task_family'] != family:
                continue
            if any(cfg['primary_role'][op] not in item[op]['tokenized']['target_roles'] for op in cfg['operations']):
                excluded[family] += 1
                continue
            pool.append(pair)
        pool.sort(key=lambda p: rank(cfg['seed'], 'discovery', family, p))
        n = cfg['discovery_pairs_per_family']
        if len(pool) < n:
            raise ValueError('insufficient eligible discovery pairs')
        selected['discovery'][family] = pool[:n]
        pool = [pair for pair, item in dev.items() if item['change']['task_family'] == family]
        pool.sort(key=lambda p: rank(cfg['seed'], 'development', family, p))
        n, m = cfg['tuning_pairs_per_family'], cfg['evaluation_pairs_per_family']
        if len(pool) != n + m:
            raise ValueError('unexpected development family size')
        selected['tuning'][family], selected['evaluation'][family] = pool[:n], pool[n:n+m]
    sets = {name: {pair for pairs in families.values() for pair in pairs} for name, families in selected.items()}
    if any(sets[a] & sets[b] for a, b in [('discovery', 'tuning'), ('discovery', 'evaluation'), ('tuning', 'evaluation')]):
        raise ValueError('material overlap')
    selected_groups = {name: {p: (train if name == 'discovery' else dev)[p] for p in pairs}
                       for name, pairs in sets.items()}
    for a, b in [('discovery', 'tuning'), ('discovery', 'evaluation'), ('tuning', 'evaluation')]:
        if source_set(selected_groups[a]) & source_set(selected_groups[b]):
            raise ValueError(f'source group overlap {a} {b}')
    counts = {}
    for op in cfg['operations']:
        counts[op] = {}
        for role in [cfg['primary_role'][op]] + cfg['extra_roles'][op]:
            counts[op][role] = sum(role in train[p][op]['tokenized']['target_roles'] for p in sets['discovery'])
    out = ROOT / cfg['run_directory']
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    plan = {'status': 'complete', 'config_sha256': sha(CONFIG), 'data_manifest_sha256': sha(data / 'manifest.json'),
            'source_sha256': {p.name: sha(p) for p in paths},
            'initial_adapter_sha256': sha(ROOT / cfg['initial_adapter'] / 'adapter_model.safetensors'),
            'pairs': selected, 'counts': {name: len(s) for name, s in sets.items()},
            'primary_and_extra_role_coverage': counts, 'excluded_train_pairs_by_family': dict(excluded),
            'limitations': ['Source group disjointness only covers recorded group keys.',
                            'All labels and references are candidate annotations.',
                            'The selected development families retain known task templates.']}
    temporary = out / 'plan.json.partial'
    with temporary.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    os.replace(temporary, out / 'plan.json')
    print('PLAN_COMPLETE', json.dumps({'counts': plan['counts'], 'role_coverage': counts,
                                        'excluded': dict(excluded)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

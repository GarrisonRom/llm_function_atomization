#!/usr/bin/env python3
"""Capture all Q/V LoRA token gradients on a balanced template-control run.

Each scheduling bundle contains unrelated context groups, one per operation.
The fixed per-step partitions apply to core discovery only; all rows are SFT data.
"""
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_sft_scaled_v0_2.json'
NATURAL = ROOT / 'experiments/10_online_sft_token_gradients/train_natural_sft_capture_v0_1.py'
CORE = ROOT / 'experiments/10_online_sft_token_gradients/train_and_capture_scaled_v0_2.py'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def select_bundles(cfg):
    natural = module('natural_capture_loader', NATURAL)
    all_bundles, provenance = natural.load_unmatched_bundles(cfg)
    per_step = cfg['groups_per_batch']
    per_op = cfg['samples_per_operation']
    general = cfg['general_per_step_per_operation']
    multi = cfg['multilingual_per_step_per_operation']
    if (per_step, general, multi) != (8, 6, 2) or per_op != 64 or per_op % per_step:
        raise ValueError('invalid balanced scaled-run contract')
    pools = defaultdict(list)
    for _, _, rows in all_bundles:
        for row in rows:
            domain = row['source_domain']
            if domain not in ('general', 'multilingual'):
                raise ValueError('unknown source domain')
            pools[(row['operation'], domain)].append(row)
    for (op, domain), rows in pools.items():
        rows.sort(key=lambda r: natural.stable(cfg['selection_seed'], op, domain, r['sample_id']))
    steps = per_op // per_step
    for op in cfg['operations']:
        if len(pools[(op, 'general')]) < general * steps or len(pools[(op, 'multilingual')]) < multi * steps:
            raise ValueError('insufficient source-domain candidates for ' + op)
    next_index = Counter()
    selected = []
    for step in range(steps):
        # Across two steps, 3/4 of holdout examples are general and 1/4 multilingual.
        holdout_offsets = {0, 1} if step % 2 == 0 else {0, 6}
        for offset in range(per_step):
            domain = 'general' if offset < general else 'multilingual'
            views = []
            for op in cfg['operations']:
                key = (op, domain)
                row = pools[key][next_index[key]]
                next_index[key] += 1
                row['analysis_partition'] = 'holdout' if offset in holdout_offsets else 'discovery'
                views.append(row)
            selected.append(('source_domain_' + domain, f'step_{step+1:04d}_bundle_{offset:02d}', views))
    flattened = [r for _, _, rows in selected for r in rows]
    if len({r['context_group'] for r in flattened}) != len(flattened):
        raise ValueError('duplicate selected context group')
    if Counter(r['operation'] for r in flattened) != Counter({op: per_op for op in cfg['operations']}):
        raise ValueError('unbalanced functions')
    provenance.update({
        'selection_wrapper_sha256': natural.sha_file(Path(__file__)),
        'selection': 'sha256-ranked within operation and source domain; full reference, no added truncation',
        'selected_samples': len(flattened),
        'selected_context_groups': len({r['context_group'] for r in flattened}),
        'selected_source_domains': dict(Counter(r['source_domain'] for r in flattened)),
        'selected_source_language_fields_unverified': dict(Counter(r['source_language_field'] for r in flattened)),
        'core_partitions': dict(Counter(r['analysis_partition'] for r in flattened)),
        'holdout_semantics': 'held out from core fitting only; all samples are included in SFT',
        'bundle_semantics': 'scheduling only; four unrelated context groups, not matched material',
    })
    return selected, provenance


def main():
    core = module('scaled_capture_core', CORE)
    core.CONFIG = CONFIG
    core.load_groups = select_bundles
    core.main()


if __name__ == '__main__':
    main()

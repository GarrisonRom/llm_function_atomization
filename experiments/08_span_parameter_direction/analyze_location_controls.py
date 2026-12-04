#!/usr/bin/env python3
"""Compare LoRA B output-row energy concentration with matched random controls."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['run_directory']
    dest = run / 'direction_location_controls_v0_1'
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    results = {}
    for op in cfg['operations']:
        folder = run / 'discovery' / op
        meta = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        if (meta['directions_sha256'] != sha(folder / 'directions.npz')
                or meta['coordinates_sha256'] != sha(folder / 'coordinates.json')):
            raise ValueError('coordinate or direction provenance mismatch')
        coords = json.loads((folder / 'coordinates.json').read_text(encoding='utf8'))
        with np.load(folder / 'directions.npz') as source:
            vector = source[cfg['primary_role'][op]].copy()
            random = source['random'].copy()
        def concentration(vec):
            rows = [np.sum(vec[c['start']:c['end']].reshape(c['shape']).astype(np.float64)**2, axis=1) for c in coords]
            energy = np.sort(np.concatenate(rows))[::-1]
            return float(energy[:int(np.ceil(len(energy)*.1))].sum()/energy.sum())
        matched = []
        for seed in (11, 12, 13):
            rng = np.random.default_rng(seed)
            control = np.empty_like(vector)
            for c in coords:
                original = vector[c['start']:c['end']]
                block = rng.standard_normal(len(original)).astype(np.float32)
                if np.linalg.norm(original) > 0:
                    block *= np.linalg.norm(original) / np.linalg.norm(block)
                else:
                    block.fill(0)
                control[c['start']:c['end']] = block
            matched.append(concentration(control))
        results[op] = {'primary_direction': concentration(vector), 'global_random': concentration(random),
                       'random_with_each_lora_b_tensor_norm_matched': matched}
    report = {'status':'complete_exploratory', 'definition':'fraction of direction squared L2 energy in the top 10% LoRA B output rows',
              'random_controls_seeds':[11, 12, 13], 'results':results,
              'limitations':['Rows are Q/V LoRA B projection output coordinates, not demonstrated functional neurons.',
                             'Matching each tensor norm controls block energy, not every correlation structure.',
                             'These are random null draws, not independent model-training seeds.']}
    with (dest / 'summary.json').open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print('LOCATION_CONTROLS_COMPLETE', json.dumps(results), flush=True)


if __name__ == '__main__':
    main()

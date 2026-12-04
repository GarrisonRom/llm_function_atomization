#!/usr/bin/env python3
"""Audit saved figure artifacts and, where available, source gradient shards.

Use --require-shards on the observation host. This reads data only and writes
an audit report in a new directory, never modifying the figures or the sources.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from pypdf import PdfReader
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
FIGURES = ROOT / 'outputs/figures/matched_gradient_observation_v1_1_rev1'
BASE = ROOT / 'outputs/experiments/research_reset_v0_1/matched_gradient_observation_v1_1'
OPS = ('produce', 'judge', 'choose', 'change')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def projections(path):
    rows = {}
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['sample_id'] in rows:
                raise ValueError('duplicate projected sample ID')
            if not np.isfinite([row['pca1'], row['pca2']]).all():
                raise ValueError('non-finite projected coordinates')
            rows[row['sample_id']] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, help='New report file; no overwrite')
    parser.add_argument('--require-shards', action='store_true')
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((FIGURES / 'manifest.json').read_text(encoding='utf8'))
    analysis_path = BASE / 'analysis/summary.json'
    analysis = json.loads(analysis_path.read_text(encoding='utf8'))
    if digest(analysis_path) != manifest['analysis_sha256']:
        raise ValueError('analysis file hash mismatch')
    artifact_info = {}
    for name, expected in manifest['files'].items():
        path = FIGURES / name
        if not path.is_file() or path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError('artifact hash or size mismatch: ' + name)
        info = {'bytes': path.stat().st_size, 'sha256': expected['sha256']}
        if path.suffix == '.png':
            with Image.open(path) as im:
                dpi = im.info.get('dpi')
                if dpi is None or min(dpi) < 299.9:
                    raise ValueError('PNG DPI below 300: ' + name)
                info.update({'pixels': list(im.size), 'dpi': list(dpi)})
        elif path.suffix == '.svg':
            xml = ET.parse(path).getroot()
            counts = Counter(node.tag.rsplit('}', 1)[-1] for node in xml.iter())
            if counts['path'] + counts['text'] + counts['use'] < 5:
                raise ValueError('SVG lacks expected vector graphics: ' + name)
            info['svg_elements'] = {k: counts[k] for k in ('path', 'text', 'use', 'image')}
            info['note'] = 'contains raster layers' if counts['image'] else 'no embedded raster image'
        elif path.suffix == '.pdf':
            pdf = PdfReader(str(path))
            if len(pdf.pages) != 1:
                raise ValueError('unexpected PDF page count: ' + name)
            info['pages'] = len(pdf.pages)
        artifact_info[name] = info
    train = projections(FIGURES / 'training_projection.jsonl')
    dev = projections(FIGURES / 'development_projection.jsonl')
    if len(train) != manifest['train_samples'] or len(dev) != manifest['dev_samples'] or set(train) & set(dev):
        raise ValueError('projection sample counts or splits mismatch')
    with np.load(FIGURES / 'train_pca_basis.npz', allow_pickle=False) as arr:
        mean, components = arr['mean'], arr['components']
        ratio = arr['explained_variance_ratio']
    if not np.allclose(ratio, manifest['pca_explained_variance_ratio'], rtol=0, atol=1e-10):
        raise ValueError('PCA variance ratios mismatch')
    xlim, ylim = manifest['coordinate_bounds']['x'], manifest['coordinate_bounds']['y']
    xedges, yedges = np.linspace(*xlim, 61), np.linspace(*ylim, 61)
    density_max, density_mass = {}, {}
    for op in OPS:
        coords = [(r['pca1'], r['pca2']) for r in train.values() if r['operation'] == op]
        if len(coords) != 2500:
            raise ValueError('unexpected density sample count')
        arr = np.asarray(coords)
        hist, _, _ = np.histogram2d(arr[:, 0], arr[:, 1], bins=(xedges, yedges))
        if hist.sum() != len(coords):
            raise ValueError('density coordinates outside displayed bins')
        smoothed = gaussian_filter(hist / len(coords), sigma=1.0, mode='reflect')
        smoothed /= smoothed.sum()
        density_max[op], density_mass[op] = float(smoothed.max()), float(smoothed.sum())
    if not np.isclose(max(density_max.values()), manifest['density']['shared_color_vmax'], atol=1e-12):
        raise ValueError('density color maximum disagrees with projection')
    # Fig. 3 uses SVG text for each annotated heatmap cell; verify all 80
    # expected cell labels appear in the displayed sequence, by family.
    svg = ET.parse(FIGURES / 'fig03_same_material_cosine.svg').getroot()
    texts = [''.join(node.itertext()) for node in svg.iter() if node.tag.endswith('}text')]
    expected_values = Counter()
    for row in analysis['same_material_cosines_by_split_family_and_operation']:
        if row['keys'][0] == 'candidate_validation':
            expected_values[f"{row['mean']:.2f}"] += 1
    actual_values = Counter(t for t in texts if t in expected_values)
    missing_values = expected_values - actual_values
    if missing_values:
        raise ValueError('SVG does not contain all expected matrix annotations: ' + str(missing_values))

    shard_folder = BASE / 'gradients/groups'
    source_check = {'status': 'not_available_locally'}
    if shard_folder.is_dir():
        all_rows = {**train, **dev}
        max_coord_error, seen, cosines = 0.0, set(), defaultdict(list)
        shards = sorted(shard_folder.glob('*.npz'))
        for path in shards:
            with np.load(path, allow_pickle=False) as ar:
                meta = json.loads(ar['metadata'].tobytes())
                rows, vecs = meta['records'], ar['full_sketches']
                if len(rows) != 4 or vecs.shape != (4, 4096):
                    raise ValueError('invalid shard')
                vectors = []
                for row, vector in zip(rows, vecs, strict=True):
                    sid = row['sample_id']
                    if sid in seen or sid not in all_rows:
                        raise ValueError('gradient and projection IDs differ')
                    seen.add(sid)
                    vector = vector.astype(np.float32) / float(np.linalg.norm(vector))
                    vectors.append(vector)
                    xy = (vector - mean) @ components.T
                    saved = all_rows[sid]
                    max_coord_error = max(max_coord_error, float(np.max(np.abs(xy - [saved['pca1'], saved['pca2']]))))
                if rows[0]['split'] == 'candidate_validation':
                    for i, a in enumerate(OPS):
                        for j, b in enumerate(OPS):
                            cosines[(rows[0]['task_family'], a, b)].append(float(np.dot(vectors[i], vectors[j])))
        if len(seen) != len(all_rows) or max_coord_error > 1e-5:
            raise ValueError('source-to-projection check failed')
        lookup = {tuple(row['keys']): row for row in analysis['same_material_cosines_by_split_family_and_operation']}
        max_cos_error = 0.0
        for (family, a, b), vals in cosines.items():
            expected = lookup[('candidate_validation', family, a, b)]
            if len(vals) != expected['n']:
                raise ValueError('matrix n mismatch')
            max_cos_error = max(max_cos_error, abs(float(np.mean(vals)) - expected['mean']))
        if len(cosines) != 80 or max_cos_error > 1e-5:
            raise ValueError('source-to-matrix check failed')
        source_check = {'status': 'passed', 'shards': len(shards), 'samples': len(seen),
                        'max_abs_pca_coordinate_error': max_coord_error,
                        'max_abs_development_matrix_mean_error': max_cos_error}
    elif args.require_shards:
        raise FileNotFoundError(shard_folder)
    report = {'status': 'passed', 'figure_manifest_sha256': digest(FIGURES / 'manifest.json'),
              'audit_script_sha256': digest(Path(__file__)), 'artifacts': artifact_info,
              'projection_counts': {'train': len(train), 'development': len(dev)},
              'pca_explained_variance_ratio': ratio.tolist(), 'density_max_by_operation': density_max,
              'density_mass_by_operation': density_mass,
              'matrix_annotations_expected': sum(expected_values.values()),
              'source_gradient_check': source_check,
              'limitations': ['PNG visual inspection is separate.',
                              'SVG heatmap layers may be raster images; inspect SVG element notes.',
                              'CountSketch and fixed-checkpoint limitations remain unchanged.']}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'source_gradient_check': source_check,
                      'matrix_annotations': report['matrix_annotations_expected'], 'output': str(out)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

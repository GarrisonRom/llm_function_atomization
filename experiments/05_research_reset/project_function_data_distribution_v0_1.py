#!/usr/bin/env python3
"""Calculate a reproducible t-SNE and descriptive statistics from frozen PCA data."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL_DEPS = ROOT/'tmp/function_distribution_local_deps_v0_1'
if LOCAL_DEPS.exists():
    sys.path.insert(0,str(LOCAL_DEPS))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')

import numpy as np
import scipy
import sklearn
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

BASE = ROOT/'outputs/figures/function_data_distribution_v0_1'
EXTRACTION = BASE/'extraction'
COUNTS = (ROOT/'data/processed/functional_atoms/v0.9.1/review/counts.json',
          ROOT/'data/processed/functional_atoms/v0.10.1/review/counts.json')
OPS = ('produce','judge','choose','change')
SEED = 20261118


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def neighbor_metrics(reduced, records):
    n=len(records)
    indices=NearestNeighbors(n_neighbors=12,metric='euclidean',n_jobs=4).fit(reduced).kneighbors(reduced,return_distance=False)
    fields=('operation','task_kind','source_dataset','language')
    matched=collections.Counter(); denominator=0
    by_operation={op:collections.Counter() for op in OPS}
    for i,near in enumerate(indices):
        near=[int(j) for j in near if int(j)!=i][:10]
        if len(near)!=10:raise ValueError('insufficient nonself neighbors')
        for j in near:
            denominator+=1
            op=records[i]['operation'];by_operation[op]['n']+=1
            for field in fields:
                hit=records[i][field]==records[j][field]
                matched[field]+=int(hit);by_operation[op][field]+=int(hit)
            matched['shared_group_key']+=int(bool(set(records[i]['group_keys']) & set(records[j]['group_keys'])))
    result={'k':10,'directed_neighbor_pairs':denominator,
            'note':'Descriptive overlap in the 50D PCA space before t-SNE; not a statistical test.'}
    for field in fields:
        counts=collections.Counter(row[field] for row in records)
        result[field]={'same_neighbor_rate':matched[field]/denominator,
                       'uniform_random_other_expected_rate':sum(v*(v-1) for v in counts.values())/(n*(n-1)),
                       'class_count':len(counts),
                       'by_operation':{op:by_operation[op][field]/by_operation[op]['n'] for op in OPS}}
    result['shared_group_key']={'same_neighbor_rate':matched['shared_group_key']/denominator,
                                'note':'Known group keys only; duplicate detection may be incomplete.'}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    dest=Path(args.output)
    if not dest.is_absolute():dest=ROOT/dest
    partial=dest.with_name(dest.name+'.partial')
    if dest.exists() or partial.exists():raise FileExistsError(dest)
    manifest=json.loads((EXTRACTION/'summary.json').read_text(encoding='utf8'))
    if (manifest['status']!='complete' or manifest['n']!=4096
            or sha(EXTRACTION/'metadata.jsonl')!=manifest['metadata_sha256']
            or sha(EXTRACTION/'pca_50_float32.npy')!=manifest['pca_sha256']):
        raise ValueError('extraction artifact checksum mismatch')
    with (EXTRACTION/'metadata.jsonl').open(encoding='utf8') as f:records=[json.loads(x) for x in f]
    reduced=np.load(EXTRACTION/'pca_50_float32.npy',allow_pickle=False)
    if len(records)!=4096 or reduced.shape!=(4096,50) or not np.isfinite(reduced).all():
        raise ValueError('invalid PCA shape or metadata')
    if len({r['sample_id'] for r in records})!=4096 or any(r['operation'] not in OPS for r in records):
        raise ValueError('invalid sample IDs or function labels')
    actual_counts=collections.Counter(r['operation'] for r in records)
    if any(actual_counts[op]!=1024 for op in OPS):raise ValueError('unexpected operation counts')
    candidate_counts=collections.Counter()
    for path in COUNTS:
        source=json.loads(path.read_text(encoding='utf8'))
        for op in OPS:candidate_counts[op]+=int(source['by_split_operation'].get('candidate_train/'+op,0))
    if sum(candidate_counts.values())!=1202852:
        raise ValueError('candidate component count differs from documented total')
    partial.mkdir(parents=True)
    started=time.perf_counter()
    with threadpool_limits(limits=4):
        knn=neighbor_metrics(reduced,records)
        print('DISTRIBUTION_NEIGHBORS_COMPLETE',round(time.perf_counter()-started,1),flush=True)
        tsne=TSNE(n_components=2,perplexity=30.0,early_exaggeration=12.0,learning_rate='auto',max_iter=1000,
                  init='pca',method='barnes_hut',angle=0.5,random_state=SEED,n_jobs=4,verbose=1)
        points=tsne.fit_transform(reduced)
    if points.shape!=(4096,2) or not np.isfinite(points).all():raise ValueError('invalid t-SNE coordinates')
    with (partial/'points.jsonl').open('x',encoding='utf8',newline='\n') as out:
        for row,pt in zip(records,points,strict=True):
            out.write(json.dumps({**row,'tsne_x':float(pt[0]),'tsne_y':float(pt[1])},ensure_ascii=False)+'\n')
    distribution={}
    for op in OPS:
        group=[r for r in records if r['operation']==op]
        stats={}
        for field in ('input_tokens','target_tokens_with_eos'):
            values=np.array([r[field] for r in group],dtype=np.float64)
            stats[field]={'min':int(values.min()),'q25':float(np.quantile(values,.25)),
                          'median':float(np.median(values)),'q75':float(np.quantile(values,.75)),
                          'q95':float(np.quantile(values,.95)),'max':int(values.max())}
        distribution[op]={'n':len(group), 'tasks':dict(collections.Counter(r['task_kind'] for r in group)),
                          'languages':dict(collections.Counter(r['language'] for r in group)),
                          'sources':dict(collections.Counter(r['source_dataset'] for r in group)),
                          'truncated':sum(r['truncated'] for r in group),**stats}
    report={'status':'complete','n':len(records),'seed':SEED,
            'extraction_summary_sha256':sha(EXTRACTION/'summary.json'),
            'pca_sha256':sha(EXTRACTION/'pca_50_float32.npy'),'script_sha256':sha(Path(__file__)),
            'candidate_counts_sources':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in COUNTS},
            'candidate_train_counts':{op:candidate_counts[op] for op in OPS},'candidate_train_total':sum(candidate_counts.values()),
            'training_view':distribution,'knn_pca_50':knn,
            'tsne':{'components':2,'perplexity':30,'init':'pca','learning_rate':'auto','max_iter':1000,
                    'early_exaggeration':12,'angle':0.5,'method':'barnes_hut','seed':SEED,
                    'kl_divergence':float(tsne.kl_divergence_)},
            'points_sha256':sha(partial/'points.jsonl'),'seconds':time.perf_counter()-started,
            'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                        'scikit_learn':sklearn.__version__},
            'limitations':['Candidate totals use previously saved aggregate counts, not newly scanned full files.',
                'PCA representations include input instruction and task-format cues; output/reference not embedded.',
                't-SNE preserves local structure imperfectly; axes, sizes and cluster distances are not ability scales.',
                'Known sources, languages, templates and derived examples may cause observed neighborhood structure.',
                'Same candidate group keys do not guarantee all shared source overlaps are identified.',
                'No final-test examples and no generated-answer or gradient embedding included.']}
    (partial/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if dest.exists():raise FileExistsError(dest)
    os.replace(partial,dest)
    print('DISTRIBUTION_PROJECTION_COMPLETE',dest,sha(dest/'summary.json'),flush=True)


if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Embed the frozen four-operation training view and calculate PCA coordinates."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

CONFIG = ROOT/'configs/training/scm_method_factorial_v0_1.json'
TRAIN_DIRECTORY = ROOT/'outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/data'
TRAIN = TRAIN_DIRECTORY/'mixed_candidate_train.jsonl'
PROTOCOL = ROOT/'docs/research/function_data_visualization_protocol_v0_1.md'
OPS = ('produce', 'judge', 'choose', 'change')
SEED = 20261118
BATCH = 16


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    dest = Path(args.output)
    if not dest.is_absolute():
        dest = ROOT/dest
    partial = dest.with_name(dest.name+'.partial')
    if dest.exists() or partial.exists():
        raise FileExistsError(dest)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    manifest = json.loads((TRAIN_DIRECTORY/'manifest.json').read_text(encoding='utf8'))
    train_digest = sha(TRAIN)
    if manifest['status'] != 'frozen' or manifest['sample_sha256'] != train_digest or manifest['files'][TRAIN.name]['sha256'] != train_digest:
        raise ValueError('training file and frozen manifest do not match')
    model_path = ROOT/cfg['model']
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True, padding_side='right')
    if not tokenizer.is_fast or tokenizer.eos_token_id is None:
        raise ValueError('a fast tokenizer and EOS are required')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    raw = []
    seen = set()
    with TRAIN.open(encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            if (not isinstance(row.get('sample_id'), str) or row['sample_id'] in seen
                    or row.get('operation') not in OPS or not isinstance(row.get('instruction'), str)
                    or not row['instruction'].strip() or not isinstance(row.get('target'), str)
                    or not row['target'].strip() or not isinstance(row.get('task_kind'), str)
                    or not isinstance(row.get('source'), dict) or not isinstance(row.get('group_keys'), list)):
                raise ValueError('missing or invalid training record')
            seen.add(row['sample_id'])
            raw.append(row)
    totals = collections.Counter(row['operation'] for row in raw)
    if len(raw) != 4096 or any(totals[op] != 1024 for op in OPS):
        raise ValueError(f'unexpected sample counts: {totals}')
    seed = SEED
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    started = time.perf_counter()
    max_tokens = int(cfg['limits']['max_prompt_tokens'])
    items = []
    for row in raw:
        input_ids = tokenizer.encode(row['instruction'], add_special_tokens=False)
        target_ids = tokenizer.encode(row['target'], add_special_tokens=False)
        if not input_ids or not target_ids:
            raise ValueError('empty tokenized input or target')
        data_source = row['source'].get('dataset_id')
        if not isinstance(data_source, str) or not data_source:
            raise ValueError('missing source dataset')
        items.append({'sample_id': row['sample_id'], 'operation': row['operation'], 'task_kind': row['task_kind'],
                      'language': row.get('language') or 'unknown', 'source_dataset': data_source,
                      'group_keys': row['group_keys'], 'input_tokens': len(input_ids),
                      'embedded_tokens': min(len(input_ids), max_tokens), 'truncated': len(input_ids) > max_tokens,
                      'target_tokens_with_eos': len(target_ids)+1, 'ids': input_ids[:max_tokens]})
    partial.mkdir(parents=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.bfloat16,
                                      attn_implementation='sdpa').to('cuda').eval()
    model.config.use_cache = False
    hidden_size = model.config.hidden_size
    vectors = np.empty((len(items), hidden_size), dtype=np.float32)
    ordered = sorted(range(len(items)), key=lambda i: len(items[i]['ids']))
    with torch.inference_mode():
        for start in range(0, len(ordered), BATCH):
            indices = ordered[start:start+BATCH]
            encoded = tokenizer.pad([{'input_ids': items[i]['ids']} for i in indices],
                                    padding=True, return_tensors='pt').to('cuda')
            output = model(**encoded, use_cache=False).last_hidden_state
            mask = encoded['attention_mask'].unsqueeze(-1)
            pooled = (output.float()*mask).sum(dim=1)/mask.sum(dim=1)
            if not bool(torch.isfinite(pooled).all()):
                raise ValueError('nonfinite model embedding')
            vectors[indices] = pooled.cpu().numpy()
            if (start//BATCH+1) % 16 == 0 or start+BATCH >= len(ordered):
                print('DISTRIBUTION_EMBEDDINGS', min(start+BATCH,len(ordered)), '/', len(ordered),
                      'seconds', round(time.perf_counter()-started,1), flush=True)
    if np.any(np.linalg.norm(vectors,axis=1) <= 1e-20):
        raise ValueError('zero embedding')
    np.save(partial/'embeddings_mean_last_hidden_float32.npy', vectors, allow_pickle=False)
    normalized = torch.nn.functional.normalize(torch.from_numpy(vectors).to('cuda'), p=2, dim=1)
    _, singular_values, basis = torch.pca_lowrank(normalized, q=64, center=True, niter=3)
    centered = normalized - normalized.mean(dim=0, keepdim=True)
    reduced = (centered @ basis[:, :50]).cpu().numpy().astype(np.float32)
    if not np.isfinite(reduced).all():
        raise ValueError('nonfinite PCA coordinates')
    pca_fraction = float((singular_values[:50].square().sum() / centered.square().sum()).cpu())
    metadata = [{k:v for k,v in item.items() if k != 'ids'} for item in items]
    np.save(partial/'pca_50_float32.npy', reduced, allow_pickle=False)
    print('DISTRIBUTION_PCA_COMPLETE', 'explained', pca_fraction,
          'seconds', round(time.perf_counter()-started,1), flush=True)
    with (partial/'metadata.jsonl').open('x',encoding='utf8',newline='\n') as out:
        for item in metadata:
            out.write(json.dumps(item,ensure_ascii=False)+'\n')
    report = {'status':'complete','n':len(items),'function_counts':dict(totals),'seed':seed,
              'source_training_sha256':train_digest,'source_manifest_sha256':sha(TRAIN_DIRECTORY/'manifest.json'),
              'protocol_sha256':sha(PROTOCOL),'script_sha256':sha(Path(__file__)),
              'model':cfg['model'],'model_config_sha256':sha(model_path/'config.json'),
              'model_source_sha256':sha(model_path/'SOURCE.json') if (model_path/'SOURCE.json').exists() else None,
              'tokenizer_json_sha256':sha(model_path/'tokenizer.json'),
              'embed_dtype':'bfloat16 model, float32 masked token mean, raw instruction only',
              'adapter':'none; frozen pretrained/instruction base', 'hidden_size':hidden_size,
              'embedding_max_tokens':max_tokens,'truncation_side':'right',
              'truncated_count':sum(item['truncated'] for item in items),
              'truncated_by_operation':dict(collections.Counter(item['operation'] for item in items if item['truncated'])),
              'pca':{'input':'L2 normalized embedding','components':50,'solver':'torch.pca_lowrank',
                     'q':64,'niter':3,'seed':seed,'explained_variance_ratio_sum':pca_fraction},
              'metadata_sha256':sha(partial/'metadata.jsonl'),'pca_sha256':sha(partial/'pca_50_float32.npy'),
              'embeddings_sha256':sha(partial/'embeddings_mean_last_hidden_float32.npy'),
              'versions':{'python':platform.python_version(),'torch':torch.__version__,
                          'transformers':transformers.__version__,'numpy':np.__version__},
              'gpu':torch.cuda.get_device_name(0),'seconds':time.perf_counter()-started,
              'limitations':['Input instructions contain task and formatting cues; task IDs are not appended.',
                'Last-token-state mean is not a purpose-trained embedding and is model dependent.',
                'PCA and t-SNE are model-dependent exploratory projections, not ability scales.',
                'Four operation categories are balanced by training selection, not full candidate pool proportions.',
                'Subtasks, source templates and languages differ; known group keys may not capture all duplicates.',
                'Only training data used; no independent test records or labels.']}
    (partial/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if dest.exists():
        raise FileExistsError(dest)
    os.replace(partial,dest)
    print('DISTRIBUTION_EXTRACTION_COMPLETE',dest,sha(dest/'summary.json'),flush=True)


if __name__ == '__main__':
    main()

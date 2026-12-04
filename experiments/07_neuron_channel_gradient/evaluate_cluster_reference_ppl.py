#!/usr/bin/env python3
"""Score candidate references for one condition; PPL is not correctness."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import math
import time
import traceback

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/cluster_guided_sft_v0_1.json'


def sha(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', required=True)
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    condition = args.condition
    if condition not in cfg['conditions']:
        raise ValueError('unknown condition')
    run, data = ROOT / cfg['run_directory'], ROOT / cfg['data_directory']
    manifest = json.loads((data / 'manifest.json').read_text(encoding='utf8'))
    source = data / 'development_both_views.jsonl.gz'
    if manifest['status'] != cfg['data_manifest_status'] or sha(source) != manifest['files'][source.name]['sha256']:
        raise ValueError('development provenance mismatch')
    with gzip.open(source, 'rt', encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 2600 or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('unexpected candidate development set')
    if any(r['split'] != 'candidate_validation' or r['operation'] not in cfg['operations'] for r in rows):
        raise ValueError('unexpected split or operation')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient GPU memory')
    if cfg['gpu_max_memory_fraction'] > .45:
        raise ValueError('GPU memory limit exceeds authorization')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    adapters = {}
    for op in cfg['operations']:
        folder = run / 'training' / condition / op
        result = json.loads((folder / 'result.json').read_text(encoding='utf8'))
        path = folder / 'adapter/adapter_model.safetensors'
        if result.get('status') != 'complete' or result['config_sha256'] != sha(CONFIG) or result['adapter_sha256'] != sha(path):
            raise ValueError('training provenance mismatch: ' + op)
        adapters[op] = folder / 'adapter'
    dest = run / 'reference_ppl' / condition
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        limit = int(model.config.max_position_embeddings)
        groups = defaultdict(lambda: {'samples': 0, 'scored': 0, 'target_tokens': 0, 'nll_sum': 0., 'unavailable': 0})
        count = 0
        torch.cuda.reset_peak_memory_stats()
        with (dest / 'per_sample.jsonl').open('x', encoding='utf8', newline='\n') as out:
            for op in cfg['operations']:
                model = PeftModel.from_pretrained(model, adapters[op], is_trainable=False).eval()
                for row in (r for r in rows if r['operation'] == op):
                    enc = row['tokenized']
                    prefix_len = enc['prompt_length']
                    prefix = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                                    tokenize=True, add_generation_prompt=True, enable_thinking=False)
                    target = tokenizer.encode(row['target'], add_special_tokens=False)
                    if (list(prefix) != enc['input_ids'][:prefix_len]
                            or enc['input_ids'][prefix_len:] != target + [tokenizer.eos_token_id]):
                        raise ValueError('tokenization mismatch: ' + row['sample_id'])
                    status = 'ok' if target and len(prefix) + len(target) <= limit else 'empty_or_overflow'
                    nll_sum = None
                    if status == 'ok':
                        inputs = torch.tensor([list(prefix) + target], dtype=torch.long, device='cuda')
                        labels = torch.tensor(target, dtype=torch.long, device='cuda')
                        with torch.inference_mode():
                            logits = model(input_ids=inputs, use_cache=False).logits
                            selected = logits[0, len(prefix)-1:len(prefix)-1+len(target), :].float()
                            nll_sum = float(F.cross_entropy(selected, labels, reduction='sum'))
                        if not math.isfinite(nll_sum):
                            raise ValueError('nonfinite NLL')
                        del inputs, labels, logits, selected
                    record = {'sample_id': row['sample_id'], 'pair_id': row['pair_id'], 'operation': op,
                              'task_family': row['task_family'], 'language': row['language'], 'status': status,
                              'target_tokens': len(target), 'nll_sum': nll_sum,
                              'mean_nll': nll_sum / len(target) if nll_sum is not None else None}
                    out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
                    for key in ((op,), (op, row['task_family']), (op, row['language'])):
                        group = groups[key]
                        group['samples'] += 1
                        if nll_sum is None:
                            group['unavailable'] += 1
                        else:
                            group['scored'] += 1; group['target_tokens'] += len(target); group['nll_sum'] += nll_sum
                    count += 1
                    if count % 200 == 0:
                        out.flush()
                        print('CLUSTER_REFERENCE_PPL_PROGRESS', condition, op, count, '/', len(rows), flush=True)
                model = model.unload().eval()
        if count != len(rows):
            raise ValueError('incomplete reference evaluation')
        aggregate = []
        for key, group in sorted(groups.items()):
            mean = group['nll_sum'] / group['target_tokens'] if group['target_tokens'] else None
            aggregate.append({'keys': list(key), **group, 'token_mean_nll': mean,
                              'reference_ppl': math.exp(mean) if mean is not None and mean < 700 else None})
        report = {'status': 'complete', 'condition': condition, 'samples': count, 'groups': aggregate,
                  'target_scope': 'reference text only, excluding EOS', 'config_sha256': sha(CONFIG),
                  'source_sha256': sha(source), 'script_sha256': sha(Path(__file__)),
                  'per_sample_sha256': sha(dest / 'per_sample.jsonl'),
                  'adapter_sha256_by_operation': {op: sha(path / 'adapter_model.safetensors') for op, path in adapters.items()},
                  'elapsed_seconds': round(time.monotonic() - started, 2),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                  'limitations': cfg['limitations'] + ['Reference PPL is reference-token predictability, not correctness or human likeness.']}
        (dest / 'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print('CLUSTER_REFERENCE_PPL_COMPLETE', condition, count, flush=True)
    except BaseException as exc:
        (dest / 'failure.json').write_text(json.dumps({'status': 'failed_or_interrupted',
            'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()},
            ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        raise


if __name__ == '__main__':
    main()

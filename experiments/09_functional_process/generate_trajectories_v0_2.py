#!/usr/bin/env python3
"""Generate actual four-function trajectories with explicit completion flags."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import importlib.util
import json
import sys
import time
import traceback

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, logging

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/07_neuron_channel_gradient'))
from observe import load_data, sha, write_json

CONFIG = ROOT / 'configs/training/functional_trajectory_v0_2.json'


def load_evaluator():
    path = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
    spec = importlib.util.spec_from_file_location('trajectory_contract_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    src_path = ROOT / cfg['source_config']
    src = json.loads(src_path.read_text(encoding='utf8'))
    checkpoint = next(c for c in src['checkpoints'] if c['name'] == cfg['checkpoint'])
    if not torch.cuda.is_available() or cfg['gpu_max_memory_fraction'] > .4:
        raise RuntimeError('GPU unavailable or allocation exceeds limit')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    logging.set_verbosity_error()
    out = ROOT / cfg['output_directory'] / 'generation'
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    started = time.monotonic()
    try:
        ordered, _, _ = load_data(src)
        by_family = {}
        for family in cfg['families']:
            found = [group for group in ordered if group[1] == 'candidate_train' and group[2] == family]
            if len(found) < cfg['groups_per_family']:
                raise ValueError('insufficient candidate train groups')
            by_family[family] = found[:cfg['groups_per_family']]
        selected = [by_family[f][i] for i in range(cfg['groups_per_family']) for f in cfg['families']]
        tokenizer = AutoTokenizer.from_pretrained(ROOT / src['model'], local_files_only=True, use_fast=True)
        evaluator, evaluator_path = load_evaluator()
        model = AutoModelForCausalLM.from_pretrained(ROOT / src['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model = PeftModel.from_pretrained(model, ROOT / checkpoint['adapter'], is_trainable=False).eval()
        counts, index = Counter(), []
        with torch.inference_mode():
            for _, split, family, pair_id, rows in selected:
                for row in rows:
                    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt']}],
                              tokenize=True, add_generation_prompt=True, enable_thinking=True)
                    inputs = torch.tensor([prompt], dtype=torch.long, device='cuda')
                    output = model.generate(input_ids=inputs, do_sample=False, max_new_tokens=cfg['max_new_tokens'],
                                             use_cache=True, pad_token_id=tokenizer.eos_token_id)
                    generated = output[0, len(prompt):].tolist()
                    if not generated:
                        raise ValueError('empty model generation')
                    text = tokenizer.decode(generated, skip_special_tokens=False)
                    eos = generated[-1] == tokenizer.eos_token_id
                    closed = '</think>' in text
                    answer = text.split('</think>', 1)[1] if closed else None
                    if answer is not None:
                        if tokenizer.eos_token and answer.endswith(tokenizer.eos_token):
                            answer = answer[:-len(tokenizer.eos_token)]
                        answer = answer.strip()
                    result = evaluator.evaluate(row, answer)['metrics'] if eos and closed and answer is not None else None
                    item = {'sample_id': row['sample_id'], 'pair_id': pair_id, 'split': split,
                            'operation': row['operation'], 'task_family': family, 'language': row['language'],
                            'source_dataset': row['source_dataset'], 'group_keys': row['group_keys'],
                            'material_sha256': row['material_sha256'], 'prompt_ids': prompt,
                            'generated_ids': generated, 'raw_generated_text': text, 'final_text': answer,
                            'eos_reached': eos, 'reasoning_close_tag_present': closed,
                            'reached_max_new_tokens': len(generated) >= cfg['max_new_tokens'] and not eos,
                            'generated_tokens': len(generated), 'reference_target': row['target'],
                            'final_contract_metrics': result}
                    filename = f"view_{len(index):04d}.json"
                    write_json(out / filename, item)
                    index.append({'path': filename, 'sample_id': row['sample_id'], 'pair_id': pair_id,
                                  'task_family': family, 'operation': row['operation'], 'eos_reached': eos,
                                  'reasoning_close_tag_present': closed,
                                  'reached_max_new_tokens': item['reached_max_new_tokens']})
                    op = row['operation']
                    counts[(op, 'views')] += 1
                    counts[(op, 'eos_reached')] += int(eos)
                    counts[(op, 'reasoning_close_tag_present')] += int(closed)
                    counts[(op, 'max_new_tokens_reached')] += int(item['reached_max_new_tokens'])
                    state = {'status': 'running', 'completed_views': len(index), 'total_views': len(selected)*4,
                             'counts': {'/'.join(k): v for k, v in counts.items()},
                             'latest_family': family, 'latest_operation': op,
                             'elapsed_seconds': round(time.monotonic()-started, 1),
                             'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                             'updated_utc': datetime.now(timezone.utc).isoformat()}
                    write_json(out / 'status.json', state)
                    print('TRAJECTORY_GENERATION_PROGRESS', json.dumps(state), flush=True)
                    del inputs, output
        report = {'status': 'complete_generation', 'groups': len(selected), 'views': len(index),
                  'counts': {'/'.join(k): v for k, v in counts.items()}, 'index': index,
                  'max_new_tokens': cfg['max_new_tokens'], 'checkpoint': cfg['checkpoint'],
                  'adapter_sha256': sha(ROOT / checkpoint['adapter'] / 'adapter_model.safetensors'),
                  'source_manifest_sha256': sha(ROOT / src['data_directory'] / 'manifest.json'),
                  'config_sha256': sha(CONFIG), 'script_sha256': sha(Path(__file__)),
                  'evaluator_sha256': sha(evaluator_path), 'elapsed_seconds': round(time.monotonic()-started, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'limitations': ['A completed thinking text may be wrong or unfaithful to internal computation.',
                    'Final contract metrics are narrow rule checks and do not validate the generated reasoning.',
                    'A max-token-truncated trajectory is an incomplete prefix.',
                    'Small exploratory training sample; no new model parameters are trained.']}
        write_json(out / 'manifest.json', report)
        write_json(out / 'status.json', report)
        print('TRAJECTORY_GENERATION_COMPLETE', json.dumps({'views': len(index),
              'elapsed_seconds': report['elapsed_seconds']}), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        write_json(out / 'failure.json', failure)
        write_json(out / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()

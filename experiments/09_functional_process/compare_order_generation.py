#!/usr/bin/env python3
"""Compare actual Judge generations for identical pairs under two input orders."""
from collections import Counter, defaultdict
from pathlib import Path
import importlib.util
import json
import time
import traceback

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
import paired_activation_patch as trace
import reordered_candidate_patch as reorder

ROOT = Path(__file__).resolve().parents[2]
MAX_NEW_TOKENS = 192


def load_evaluator():
    path = ROOT / 'experiments/05_research_reset/matched_gradient_observation_v1_1/evaluate_candidate_responses.py'
    spec = importlib.util.spec_from_file_location('candidate_evaluation_for_order', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def main():
    cfg = json.loads(trace.CONFIG.read_text(encoding='utf8'))
    run = ROOT / cfg['output_directory']
    destination = run / 'order_generation_v0_1'
    if destination.exists():
        raise FileExistsError(destination)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, _ = torch.cuda.mem_get_info()
    if free < cfg['gpu_min_free_gib'] * 1024**3:
        raise RuntimeError('insufficient GPU memory')
    torch.cuda.set_per_process_memory_fraction(cfg['gpu_max_memory_fraction'])
    torch.set_num_threads(2)
    logging.set_verbosity_error()
    destination.mkdir()
    started = time.monotonic()
    try:
        pairs, source_data = trace.load_pairs(cfg)
        evaluator, evaluator_path = load_evaluator()
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model'], local_files_only=True, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg['model'], local_files_only=True,
                torch_dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda')
        model = PeftModel.from_pretrained(model, ROOT / cfg['adapter'], is_trainable=False).eval()
        counts = defaultdict(Counter)
        with (destination / 'generations.jsonl').open('x', encoding='utf8') as stream, torch.inference_mode():
            for index, pair in enumerate(pairs, 1):
                result = {'pair_id': pair['pair_id'], 'family': pair['family'],
                          'partition': pair['partition'], 'conditions': {}}
                for order in ('original', 'candidate_first'):
                    for side in ('source', 'target'):
                        row = pair[side] if order == 'original' else reorder.reorder(pair[side], tokenizer)
                        enc = row['tokenized']
                        prompt = enc['input_ids'][:enc['prompt_length']]
                        ids = torch.tensor([prompt], device='cuda', dtype=torch.long)
                        output = model.generate(input_ids=ids, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                                    use_cache=True, pad_token_id=tokenizer.eos_token_id)
                        generated = output[0, len(prompt):].tolist()
                        text = tokenizer.decode(generated, skip_special_tokens=True)
                        assessment = evaluator.evaluate(row, text)['metrics']
                        result['conditions'][f'{order}/{side}'] = {'sample_id': row['sample_id'],
                            'response': text, 'generated_tokens': len(generated),
                            'hit_token_limit': len(generated) >= MAX_NEW_TOKENS, 'metrics': assessment}
                        counter = counts[(pair['family'], order)]
                        counter['rows'] += 1
                        counter['format_valid'] += assessment.get('format_valid') is True
                        counter['verdict_matches'] += assessment.get('conclusion_reference_match') is True
                        counter['verdict_unavailable'] += assessment.get('conclusion_reference_match') is None
                        counter['evidence_matches'] += assessment.get('evidence_reference_match') is True
                        counter['evidence_unavailable'] += assessment.get('evidence_reference_match') is None
                        counter['hit_token_limit'] += len(generated) >= MAX_NEW_TOKENS
                    two = [result['conditions'][f'{order}/{side}']['metrics'] for side in ('source', 'target')]
                    counts[(pair['family'], order)]['pairs'] += 1
                    counts[(pair['family'], order)]['both_verdicts_match'] += all(
                        x.get('conclusion_reference_match') is True for x in two)
                stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                stream.flush()
                if index % 10 == 0 or index == len(pairs):
                    state = {'status': 'generating', 'completed_groups': index, 'total_groups': len(pairs),
                             'elapsed_seconds': round(time.monotonic()-started, 1),
                             'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3)}
                    trace.write_json(destination / 'status.json', state)
                    print('ORDER_GENERATION_PROGRESS', json.dumps(state), flush=True)
        report = {'status': 'complete_exploratory', 'groups': len(pairs), 'outputs': len(pairs)*4,
                  'counts': {'/'.join(k): dict(v) for k, v in counts.items()},
                  'max_new_tokens': MAX_NEW_TOKENS, 'elapsed_seconds': round(time.monotonic()-started, 1),
                  'gpu_peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'data_sha256': trace.digest(source_data), 'config_sha256': trace.digest(trace.CONFIG),
                  'script_sha256': trace.digest(Path(__file__)), 'reorder_script_sha256': trace.digest(Path(reorder.__file__)),
                  'evaluator_sha256': trace.digest(evaluator_path),
                  'adapter_sha256': trace.digest(ROOT / cfg['adapter'] / 'adapter_model.safetensors'),
                  'limitations': ['These are reused exploratory development groups; not a final held-out benchmark.',
                    'Strict JSON reference matching is a narrow behavioral check, not semantic evidence evaluation.',
                    'Reordering the input can change pragmatics and difficulty even when the pieces stay identical.',
                    'No activation replacement or weight update is performed during these generations.']}
        trace.write_json(destination / 'summary.json', report)
        trace.write_json(destination / 'status.json', report)
        print('ORDER_GENERATION_COMPLETE', len(pairs), flush=True)
    except BaseException as exc:
        failure = {'status': 'failed_or_interrupted', 'type': type(exc).__name__, 'message': str(exc),
                   'traceback': traceback.format_exc(), 'elapsed_seconds': round(time.monotonic()-started, 1)}
        trace.write_json(destination / 'failure.json', failure)
        trace.write_json(destination / 'status.json', failure)
        raise


if __name__ == '__main__':
    main()

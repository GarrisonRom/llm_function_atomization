#!/usr/bin/env python3
"""Train an ordinary Q+V LoRA baseline on the same 40 discovery examples."""
from pathlib import Path
import argparse
import importlib.util
import json
import math
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/span_parameter_direction_v0_1.json'
spec = importlib.util.spec_from_file_location('direction_discovery', Path(__file__).with_name('discover.py'))
discovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(discovery)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--operation', required=True)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    op = args.operation
    if op not in cfg['operations']:
        raise ValueError('unknown operation')
    run = ROOT / cfg['run_directory']
    plan = json.loads((run / 'plan.json').read_text(encoding='utf8'))
    if plan['config_sha256'] != discovery.sha(CONFIG):
        raise ValueError('plan config changed')
    if discovery.sha(ROOT / cfg['initial_adapter'] / 'adapter_model.safetensors') != plan['initial_adapter_sha256']:
        raise ValueError('initial adapter changed')
    rows = discovery.load_rows(cfg, plan, op, 'discovery')
    dest = run / 'fewshot_sft' / op
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    started = time.monotonic()
    try:
        model, _, _, _ = discovery.make_model(cfg)
        for name, p in model.named_parameters():
            if '.lora_A.' in name or '.lora_B.' in name:
                p.requires_grad_(True)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg['sft_learning_rate'], weight_decay=cfg['sft_weight_decay'])
        torch.manual_seed(cfg['seed'])
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.cuda.reset_peak_memory_stats()
        steps, log = 0, []
        for epoch in range(cfg['sft_epochs']):
            generator = torch.Generator().manual_seed(cfg['seed'] + epoch)
            order = torch.randperm(len(rows), generator=generator).tolist()
            for offset in range(0, len(order), cfg['sft_batch_size']):
                batch = order[offset:offset + cfg['sft_batch_size']]
                opt.zero_grad(set_to_none=True)
                value = 0.0
                for index in batch:
                    loss = discovery.losses(model, rows[index], ['whole'])['whole']
                    if not bool(torch.isfinite(loss)):
                        raise ValueError('non-finite SFT loss')
                    value += float(loss.detach()) / len(batch)
                    (loss / len(batch)).backward()
                norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
                steps += 1
                log.append({'step': steps, 'epoch': epoch, 'loss': value, 'preclip_l2': norm})
                print('FEWSHOT_SFT_PROGRESS', op, steps, 'loss', round(value, 5), flush=True)
        model.save_pretrained(dest / 'adapter', safe_serialization=True)
        report = {'status': 'complete', 'operation': op, 'examples': len(rows), 'epochs': cfg['sft_epochs'],
                  'optimizer_steps': steps, 'backward_calls': len(rows) * cfg['sft_epochs'],
                  'elapsed_seconds': round(time.monotonic() - started, 2),
                  'peak_allocated_gib': round(torch.cuda.max_memory_allocated()/1024**3, 3),
                  'training_log': log, 'adapter_sha256': discovery.sha(dest / 'adapter/adapter_model.safetensors'),
                  'plan_sha256': discovery.sha(run / 'plan.json'), 'config_sha256': discovery.sha(CONFIG),
                  'limitation': 'Few-shot SFT updates LoRA A and B in 10 optimizer steps; directions update B once.'}
        discovery.write_json(dest / 'result.json', report)
        print('FEWSHOT_SFT_COMPLETE', op, steps, report['elapsed_seconds'], flush=True)
    except BaseException as exc:
        discovery.write_json(dest / 'failure.json', {'status': 'failed_or_interrupted', 'type': type(exc).__name__,
                                                     'message': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()

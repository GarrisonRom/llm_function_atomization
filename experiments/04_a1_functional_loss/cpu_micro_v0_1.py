#!/usr/bin/env python3
"""Tiny matched CPU training run while the shared GPU queue is occupied."""
from __future__ import annotations

import gc
import hashlib
import json
import random
import time
import sys
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from diagnose_cpu_v0_1 import choose_rows
from evaluate_v0_1 import assess
from train_v0_1 import (ADDENDUM, CONFIG, encode_pair, epoch_order, gradient_diagnostic,
                        load_pairs, losses, sequence_log_probability)

METHODS = ("F0", "A1", "A1G")
TRAIN_PAIRS_PER_OPERATION = 4
DEV_PAIRS_PER_OPERATION = 1
EPOCHS = 2
ACCUMULATE = 4
MAX_NEW_TOKENS = 128


def initial_adapter_hash(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if param.requires_grad:
            digest.update(name.encode())
            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def cpu_generate(model, tokenizer, instructions):
    results = []
    for instruction in instructions:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = tokenizer(chat, add_special_tokens=False, return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
        new = output[0, inputs["input_ids"].shape[1]:].tolist()
        length = new.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in new else len(new)
        results.append({"text": tokenizer.decode(new[:length], skip_special_tokens=True).strip(),
            "output_tokens": length, "hit_generation_limit": tokenizer.eos_token_id not in new})
    return results


def evaluate_pairs(model, tokenizer, cfg, dev_rows, label):
    model.eval()
    results = []
    for op in cfg["operations"]:
        row = dev_rows[op][0]
        example = encode_pair(tokenizer, row, cfg)
        p, y = example["prompts"], example["targets"]
        with torch.inference_mode():
            scores = [float(sequence_log_probability(model, p[i], y[j])) for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
        outputs = cpu_generate(model, tokenizer, [v["instruction"] for v in row["views"]])
        assessments = [assess(row, i, outputs[i]["text"]) for i in (0, 1)]
        results.append({"operation": op, "pair_id": row["pair_id"], "scores": scores,
            "both_candidate_rankings_correct": scores[0] > scores[1] and scores[3] > scores[2],
            "outputs": outputs, "assessments": assessments,
            "both_free_generation_correct": all(a["answer_correct"] for a in assessments)})
        print("A1_CPU_MICRO_EVAL", label, op, json.dumps({"both_candidate_rankings_correct": results[-1]["both_candidate_rankings_correct"],
            "both_free_generation_correct": results[-1]["both_free_generation_correct"]}), flush=True)
    return results


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    addendum = json.loads(ADDENDUM.read_text(encoding="utf8"))
    if (addendum["base_config_sha256"] != sha(CONFIG) or addendum["data_manifest_sha256"] !=
            sha(ROOT / cfg["output_dir"] / "data/manifest.json")):
        raise ValueError("Configuration or data mismatch")
    all_train = load_pairs(cfg, "candidate_train")
    all_dev = load_pairs(cfg, "candidate_validation")
    dest = ROOT / cfg["output_dir"] / "cpu_micro_v0_1"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite: {dest}")
    dest.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows = {op: choose_rows(all_train[op], TRAIN_PAIRS_PER_OPERATION, cfg["seed"]) for op in cfg["operations"]}
    dev_rows = {}
    for op in cfg["operations"]:
        pool = all_dev[op]
        if op == "change":
            pool = [row for row in pool if row["variant"] == "python_affine_spec_flip"]
        dev_rows[op] = choose_rows(pool, DEV_PAIRS_PER_OPERATION, cfg["seed"])
    encoded = {op: [encode_pair(tokenizer, row, cfg) for row in rows] for op, rows in train_rows.items()}
    (dest / "protocol.json").write_text(json.dumps({"methods": METHODS, "baseline": "BASE: initial zero-effect LoRA on the same model",
        "train_pairs_per_operation": TRAIN_PAIRS_PER_OPERATION,
        "dev_pairs_per_operation": DEV_PAIRS_PER_OPERATION, "epochs": EPOCHS, "accumulate_pairs": ACCUMULATE,
        "max_new_tokens": MAX_NEW_TOKENS, "seed": cfg["seed"],
        "gradient_diagnostics": "For each auxiliary method, once per operation before the first optimizer update; LoRA parameters only.",
        "train_pair_ids": {op: [x["pair_id"] for x in rows] for op, rows in train_rows.items()},
        "dev_pair_ids": {op: [x["pair_id"] for x in rows] for op, rows in dev_rows.items()},
        "config_sha256": sha(CONFIG), "loss_addendum_sha256": sha(ADDENDUM),
        "data_manifest_sha256": sha(ROOT / cfg["output_dir"] / "data/manifest.json"),
        "training_implementation_sha256": sha(ROOT / "experiments/04_a1_functional_loss/train_v0_1.py"),
        "evaluation_implementation_sha256": sha(ROOT / "experiments/04_a1_functional_loss/evaluate_v0_1.py"),
        "selector_implementation_sha256": sha(ROOT / "experiments/04_a1_functional_loss/diagnose_cpu_v0_1.py"),
        "script_sha256": sha(Path(__file__)), "limits": ["Single seed and extremely small sample.",
            "The four development pairs were already inspected during diagnosis, so this is not independent evaluation.",
            "Candidate comparisons use reference answers; free generation does not.",
            "Development Change is synthetic affine code; no general multilingual editing conclusion."]}, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    start = time.perf_counter()
    for method in METHODS:
        method_dir = dest / method
        method_dir.mkdir()
        random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cpu")
        model.config.use_cache = False
        model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"], bias="none", task_type=TaskType.CAUSAL_LM))
        initial_hash = initial_adapter_hash(model)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"])
        if method == "F0":
            lora_b = [p for name, p in model.named_parameters() if "lora_B" in name]
            if not lora_b or any(torch.count_nonzero(p.detach()).item() for p in lora_b):
                raise ValueError("Initial LoRA is not a zero-effect base-model baseline")
            baseline_start = time.perf_counter()
            baseline_pairs = evaluate_pairs(model, tokenizer, cfg, dev_rows, "BASE")
            baseline = {"status": "complete", "method": "BASE", "init_adapter_sha256": initial_hash,
                "note": "The initial LoRA has zero output effect; no optimizer update has occurred.",
                "dev_pairs": len(baseline_pairs),
                "both_candidate_rankings_correct": sum(x["both_candidate_rankings_correct"] for x in baseline_pairs),
                "both_free_generation_correct": sum(x["both_free_generation_correct"] for x in baseline_pairs),
                "evaluation_seconds": time.perf_counter() - baseline_start, "per_pair": baseline_pairs}
            (dest / "base_result.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        model.train()
        updates = exposures = 0
        gradient_operations = set()
        method_start = time.perf_counter()
        with (method_dir / "train_log.jsonl").open("x", encoding="utf8", newline="\n") as log:
            for epoch in range(EPOCHS):
                order = epoch_order(encoded, cfg["seed"], epoch, cfg["operations"])
                if len(order) % ACCUMULATE:
                    raise ValueError("Epoch length must be divisible by the accumulation count")
                optimizer.zero_grad(set_to_none=True)
                accumulated = []
                for index, example in enumerate(order):
                    total, sft, aux, scores = losses(model, example, method, cfg["auxiliary_weight"],
                        temperature=addendum["temperature"], local_weight=addendum["local_weight"], joint_weight=addendum["joint_weight"])
                    if not torch.isfinite(total):
                        raise ValueError(f"Non-finite loss for {method}/{example['pair_id']}")
                    diagnostic = None
                    if aux is not None and updates == 0 and example["operation"] not in gradient_operations:
                        diagnostic = gradient_diagnostic(sft, aux, params, cfg["auxiliary_weight"])
                        gradient_operations.add(example["operation"])
                    (total / ACCUMULATE).backward()
                    exposures += 1
                    accumulated.append({"pair_id": example["pair_id"], "operation": example["operation"],
                        "loss": float(total.detach()), "sft": float(sft.detach()),
                        "aux": None if aux is None else float(aux.detach()),
                        "scores": {key: float(value.cpu()) for key, value in scores.items()},
                        "gradient_diagnostic": diagnostic})
                    if (index + 1) % ACCUMULATE == 0:
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]).cpu())
                        if not torch.isfinite(torch.tensor(grad_norm)):
                            raise ValueError("Non-finite gradient")
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        updates += 1
                        record = {"method": method, "epoch": epoch+1, "step": updates, "pairs_seen": exposures,
                            "mean_loss": sum(item["loss"] for item in accumulated) / len(accumulated),
                            "mean_sft": sum(item["sft"] for item in accumulated) / len(accumulated),
                            "gradient_norm_before_clip": grad_norm, "examples": accumulated,
                            "elapsed_seconds": round(time.perf_counter()-method_start, 2)}
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                        print("A1_CPU_MICRO_STEP", json.dumps({key: record[key] for key in
                            ("method", "epoch", "step", "pairs_seen", "mean_loss", "mean_sft",
                             "gradient_norm_before_clip", "elapsed_seconds")}), flush=True)
                        accumulated = []
        if method != "F0" and gradient_operations != set(cfg["operations"]):
            raise ValueError("Missing initial per-operation gradient diagnostic")
        results = evaluate_pairs(model, tokenizer, cfg, dev_rows, method)
        model.save_pretrained(method_dir / "adapter", safe_serialization=True)
        result = {"status": "complete", "method": method, "init_adapter_sha256": initial_hash,
            "updates": updates, "pair_exposures": exposures, "training_and_eval_seconds": time.perf_counter()-method_start,
            "dev_pairs": len(results), "both_candidate_rankings_correct": sum(x["both_candidate_rankings_correct"] for x in results),
            "both_free_generation_correct": sum(x["both_free_generation_correct"] for x in results),
            "per_pair": results, "limitations": ["Four dev pairs in total; already inspected during diagnostics.",
                "One seed, two epochs, only four training pairs per operation; not evidence of general benefit."]}
        (method_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
        print("A1_CPU_MICRO_COMPLETE", method, json.dumps({"steps": updates,
            "rankings": result["both_candidate_rankings_correct"], "generation": result["both_free_generation_correct"]}), flush=True)
        del model, optimizer, params
        gc.collect()
    method_results = {method: json.loads((dest / method / "result.json").read_text(encoding="utf8")) for method in METHODS}
    if len({result["init_adapter_sha256"] for result in method_results.values()}) != 1:
        raise ValueError("Matched training starts had unequal initial adapter parameters")
    summary = {"status": "complete", "total_seconds": time.perf_counter()-start,
        "common_init_adapter_sha256": next(iter(method_results.values()))["init_adapter_sha256"],
        "baseline": {k: baseline[k] for k in ("dev_pairs", "both_candidate_rankings_correct",
                    "both_free_generation_correct", "evaluation_seconds")},
        "methods": {method: {k: value[k] for k in ("updates", "pair_exposures", "dev_pairs",
                    "both_candidate_rankings_correct", "both_free_generation_correct", "training_and_eval_seconds")}
                    for method, value in method_results.items()},
        "limitations": ["Only four observed development pairs; one training seed.",
            "Probe labels have been inspected; results must not be treated as independent test evidence.",
            "Free generation is capped at 128 tokens; explanations require independent semantic review."]}
    (dest / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_CPU_MICRO_ALL_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

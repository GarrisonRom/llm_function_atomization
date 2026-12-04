#!/usr/bin/env python3
"""Characterize initial A1 score saturation and a few actual LoRA gradients on CPU."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import random
import resource
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from train_v0_1 import CONFIG, encode_pair, load_pairs, sequence_log_probability


def stable_softplus(value):
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def negative_sigmoid(value):
    if value >= 0:
        z = math.exp(-value)
        return z / (1.0 + z)
    z = math.exp(value)
    return 1.0 / (1.0 + z)


def choose_rows(rows, count, seed):
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row["variant"]].append(row)
    for variant, values in grouped.items():
        values.sort(key=lambda r: hashlib.sha256(f"{seed}|{variant}|{r['pair_id']}".encode()).hexdigest())
    selected = []
    while len(selected) < count and any(grouped.values()):
        for variant in sorted(grouped):
            if grouped[variant] and len(selected) < count:
                selected.append(grouped[variant].pop())
    return selected


def gradient_stats(sft, alternatives, params, weight):
    reference = torch.autograd.grad(sft, params, retain_graph=True, allow_unused=True)
    a2 = sum(float(a.detach().double().square().sum()) for a in reference if a is not None)
    norm_sft = math.sqrt(a2)
    result = {"sft_norm": norm_sft}
    for name, loss in alternatives.items():
        candidate = torch.autograd.grad(weight * loss, params, retain_graph=True, allow_unused=True)
        b2 = sum(float(b.detach().double().square().sum()) for b in candidate if b is not None)
        product = sum(float((a.detach().double() * b.detach().double()).sum())
                      for a, b in zip(reference, candidate, strict=True) if a is not None and b is not None)
        norm = math.sqrt(b2)
        result[name] = {"weighted_aux_norm": norm,
            "weighted_aux_to_sft_norm": norm / norm_sft if norm_sft > 1e-12 else None,
            "cosine_to_sft": product / (norm_sft * norm) if norm_sft > 1e-12 and norm > 1e-30 else None}
    return result


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    groups = {split: load_pairs(cfg, split) for split in ("candidate_train", "candidate_validation")}
    dest = ROOT / cfg["output_dir"] / "diagnostic_cpu_v0_1"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite: {dest}")
    dest.mkdir(parents=True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cpu")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_targets"], bias="none", task_type=TaskType.CAUSAL_LM))
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    start = time.perf_counter()
    records = []
    with (dest / "per_pair.jsonl").open("x", encoding="utf8", newline="\n") as log:
        for split, count in (("candidate_train", 8), ("candidate_validation", 4)):
            for operation in cfg["operations"]:
                for index, row in enumerate(choose_rows(groups[split][operation], count, cfg["seed"])):
                    example = encode_pair(tokenizer, row, cfg)
                    p, y = example["prompts"], example["targets"]
                    with torch.inference_mode():
                        scores = [sequence_log_probability(model, p[0], y[0]), sequence_log_probability(model, p[0], y[1]),
                                  sequence_log_probability(model, p[1], y[0]), sequence_log_probability(model, p[1], y[1])]
                    s00, s01, s10, s11 = (float(v.cpu()) for v in scores)
                    m0, m1 = s00 - s01, s11 - s10
                    delta = m0 + m1
                    record = {"split": split, "operation": operation, "variant": row["variant"],
                        "language": row["language"], "pair_id": row["pair_id"],
                        "scores": {"s00": s00, "s01": s01, "s10": s10, "s11": s11},
                        "m0": m0, "m1": m1, "delta": delta,
                        "both_individual_rankings_correct": m0 > 0 and m1 > 0,
                        "high_joint_but_individual_error": delta > math.log(99) and (m0 <= 0 or m1 <= 0),
                        "joint_loss_tau1": stable_softplus(-delta),
                        "joint_delta_gradient_abs_tau1": negative_sigmoid(delta),
                        "joint_loss_tau10": stable_softplus(-delta / 10),
                        "joint_delta_gradient_abs_tau10": negative_sigmoid(delta / 10) / 10,
                        "separate_loss_tau1": (stable_softplus(-m0) + stable_softplus(-m1)) / 2}
                    if split == "candidate_train" and index == 0:
                        # Recompute only four representative pairs with gradients; model state is unchanged.
                        s00g = sequence_log_probability(model, p[0], y[0])
                        s01g = sequence_log_probability(model, p[0], y[1])
                        s10g = sequence_log_probability(model, p[1], y[0])
                        s11g = sequence_log_probability(model, p[1], y[1])
                        sft = -(s00g / len(y[0]) + s11g / len(y[1])) / 2
                        delta_g = s00g + s11g - s01g - s10g
                        local = (F.softplus(s01g - s00g) + F.softplus(s10g - s11g)) / 2
                        alternatives = {"joint_tau1": F.softplus(-delta_g),
                                        "joint_tau10": F.softplus(-delta_g / 10), "separate_tau1": local}
                        record["gradient"] = gradient_stats(sft, alternatives, params, cfg["auxiliary_weight"])
                    records.append(record)
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                print("A1_CPU_DIAGNOSTIC_GROUP", split, operation, count,
                      "elapsed_seconds", round(time.perf_counter()-start, 1), flush=True)
    summary = {}
    for split in ("candidate_train", "candidate_validation"):
        for operation in cfg["operations"]:
            subset = [r for r in records if r["split"] == split and r["operation"] == operation]
            summary[split + "/" + operation] = {"pairs": len(subset),
                "both_rankings_correct": sum(r["both_individual_rankings_correct"] for r in subset),
                "high_joint_but_individual_error": sum(r["high_joint_but_individual_error"] for r in subset),
                "joint_loss_tau1_lt_1e-6": sum(r["joint_loss_tau1"] < 1e-6 for r in subset),
                "joint_delta_gradient_tau1_median": statistics.median(r["joint_delta_gradient_abs_tau1"] for r in subset),
                "joint_delta_gradient_tau10_median": statistics.median(r["joint_delta_gradient_abs_tau10"] for r in subset),
                "delta_median": statistics.median(r["delta"] for r in subset)}
    result = {"status": "complete", "pairs": len(records), "summary": summary,
        "gradient_examples": [{"operation": r["operation"], "pair_id": r["pair_id"], "gradient": r["gradient"]}
                              for r in records if "gradient" in r],
        "seconds_excluding_model_loading": time.perf_counter() - start,
        "max_process_resident_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "config_sha256": sha(CONFIG), "data_manifest_sha256": sha(ROOT / cfg["output_dir"] / "data/manifest.json"),
        "train_script_sha256": sha(ROOT / "experiments/04_a1_functional_loss/train_v0_1.py"),
        "script_sha256": sha(Path(__file__)), "per_pair_sha256": sha(dest / "per_pair.jsonl"),
        "limitations": ["Fresh untrained LoRA at one seed; no parameter updates and no effect estimates.",
            "Eight training and four development pairs per operation; only one actual gradient example per operation.",
            "Matched scores use reference candidates, not free generated behavior.",
            "Temperature variants are diagnostics, not selected hyperparameters or evidence of improved task performance."]}
    (dest / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_CPU_DIAGNOSTIC_COMPLETE", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

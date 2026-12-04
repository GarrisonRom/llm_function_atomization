#!/usr/bin/env python3
"""Run FP32, fixed- and norm-matched local interventions on frozen sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from prepare_scm_local_v0_1 import config as parent_config
from run_scm_local_v0_1 import fingerprint, generate, measured_gradients, score_no_grad
from scaled_common_v0_1 import config as scaled_config, load_scaled
from scm_local_core_v0_1 import apply_clipped_sgd, norm, restore
from train_v0_1 import encode_pair

CONFIG = ROOT / "configs/training/a1_scm_local_intervention_v0_2.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("micro", "main"))
    args = parser.parse_args()
    v2 = json.loads(CONFIG.read_text(encoding="utf8"))
    parent_path = ROOT / v2["parent_config"]
    if (sha(parent_path) != v2["parent_config_sha256"] or v2["precision"] != "float32"
            or v2["branches"] != ["F0", "A1", "F1", "A1T", "F1N", "A1TN"]
            or v2["minimum_norm_for_matching"] <= 0 or v2["micro_generation_pairs_per_operation"] != 0):
        raise ValueError("Invalid precision experiment config or parent mismatch")
    cfg = parent_config()
    selection_path = ROOT / v2["selection_path"]
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    if selection["status"] != "complete" or selection["config_sha256"] != sha(parent_path):
        raise ValueError("Missing or stale frozen selection")
    scfg = scaled_config()
    train, _, train_meta = load_scaled(scfg, "candidate_train")
    probe, _, probe_meta = load_scaled(scfg, "candidate_validation")
    if (selection["train_data"] != train_meta or selection["probe_data"] != probe_meta
            or selection["scaled_config_sha256"] != sha(ROOT / cfg["scaled_experiment_config"])):
        raise ValueError("Data changed after frozen selection")
    checkpoint = ROOT / cfg["checkpoint_dir"]
    if (selection["checkpoint_result_sha256"] != sha(checkpoint / "result.json") or
            any(sha(checkpoint / "adapter" / name) != value for name, value in selection["checkpoint_adapter_sha256"].items())):
        raise ValueError("Common checkpoint changed")
    limit = cfg["micro_pairs_per_operation"] if args.mode == "micro" else cfg["pairs_per_operation"]
    jobs = [(op, item) for op in cfg["operations"] for item in selection["items"][op][:limit]]
    if len(jobs) != len(cfg["operations"]) * limit:
        raise ValueError("Frozen selection does not meet pair count")
    train_by_id = {row["pair_id"]: row for rows in train.values() for row in rows}
    probe_by_id = {row["pair_id"]: row for rows in probe.values() for row in rows}
    for operation, item in jobs:
        a, b = train_by_id[item["train_pair_id"]], probe_by_id[item["probe_pair_id"]]
        if a["operation"] != operation or b["operation"] != operation or set(a["source_group_keys"]) & set(b["source_group_keys"]):
            raise ValueError("Operation mismatch or known source overlap")
    destination = ROOT / v2["output_dir"] / args.mode
    if destination.exists():
        raise FileExistsError(f"Preserving existing results: {destination}")
    random.seed(cfg["selection_seed"])
    torch.manual_seed(cfg["selection_seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="sdpa").to("cpu")
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, checkpoint / "adapter", is_trainable=True).eval()
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not named or any("lora_" not in name or param.dtype != torch.float32 for name, param in named):
        raise ValueError("Unexpected trainable parameter type or scope")
    params = [param for _, param in named]
    original = [param.detach().clone() for param in params]
    initial_sha = fingerprint(named)
    destination.mkdir(parents=True)
    path = destination / "interventions.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for index, (operation, item) in enumerate(jobs):
            train_row, probe_row = train_by_id[item["train_pair_id"]], probe_by_id[item["probe_pair_id"]]
            encoded_train = encode_pair(tokenizer, train_row, cfg)
            encoded_probe = encode_pair(tokenizer, probe_row, cfg)
            if fingerprint(named) != initial_sha:
                raise RuntimeError("Common checkpoint was not restored")
            gradients, diagnostic, train_before = measured_gradients(model, encoded_train, params, cfg)
            target_norm = norm(gradients["F0"])
            matching = {}
            for new, source in (("F1N", "F1"), ("A1TN", "A1T")):
                source_norm = norm(gradients[source])
                if min(target_norm, source_norm) <= v2["minimum_norm_for_matching"]:
                    matching[new] = {"status": "unavailable", "reason": "gradient norm too small for stable matching"}
                else:
                    factor = target_norm / source_norm
                    if not math.isfinite(factor):
                        raise ValueError("Non-finite gradient matching factor")
                    gradients[new] = [gradient * factor for gradient in gradients[source]]
                    matching[new] = {"status": "available", "source": source, "gradient_scale": factor,
                                     "target_f0_gradient_norm": target_norm, "source_gradient_norm": source_norm}
            probe_before = score_no_grad(model, encoded_probe)
            generate_this = args.mode == "main" and item["generate_outputs"]
            no_update_generation = generate(model, tokenizer, probe_row, cfg) if generate_this else None
            order = list(v2["branches"])
            order_seed = int(hashlib.sha256(f"{cfg['selection_seed']}|branch-order-v2|{item['train_pair_id']}".encode()).hexdigest()[:16], 16)
            random.Random(order_seed).shuffle(order)
            branches = {}
            for method in order:
                if method not in gradients:
                    branches[method] = matching[method]
                    continue
                update = apply_clipped_sgd(params, original, gradients[method], cfg["learning_rate"], cfg["max_grad_norm"])
                branch = {"status": "complete", "update": update, "train_after": score_no_grad(model, encoded_train),
                          "probe_after": score_no_grad(model, encoded_probe)}
                if generate_this:
                    branch["generated"] = generate(model, tokenizer, probe_row, cfg)
                branches[method] = branch
                restore(params, original)
                if fingerprint(named) != initial_sha:
                    raise RuntimeError("Checkpoint restoration failed")
            record = {"index": index, "operation": operation, "selection": item,
                "train_language": train_row["language"], "probe_language": probe_row["language"],
                "train_variant": train_row["variant"], "probe_variant": probe_row["variant"],
                "train_before": train_before, "probe_before": probe_before, "gradient_diagnostic": diagnostic,
                "matching": matching, "branch_order": order, "branches": branches,
                "probe_views": probe_row["views"] if generate_this else None, "no_update_generated": no_update_generation,
                "elapsed_seconds": round(time.perf_counter() - start, 3)}
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            handle.flush()
            print("A1_SCM_V2_PAIR", args.mode, json.dumps({"done": index + 1, "total": len(jobs),
                "operation": operation, "elapsed_seconds": record["elapsed_seconds"], "generated": generate_this}), flush=True)
    dependencies = ("run_scm_local_v0_1.py", "scm_local_core_v0_1.py", "train_v0_1.py",
                    "prepare_scm_local_v0_1.py", "scaled_common_v0_1.py", "evaluate_v0_1.py")
    result = {"status": "complete", "mode": args.mode, "pairs": len(jobs), "pairs_per_operation": limit,
        "optimizer": "fresh one-step clipped SGD without momentum; pilot AdamW state unavailable",
        "checkpoint_param_sha256": initial_sha, "trainable_parameters": sum(p.numel() for p in params),
        "config_sha256": sha(CONFIG), "parent_config_sha256": sha(parent_path), "selection_sha256": sha(selection_path),
        "intervention_records_sha256": sha(path), "script_sha256": sha(Path(__file__)),
        "dependency_sha256": {name: sha(Path(__file__).parent / name) for name in dependencies},
        "cpu_threads": torch.get_num_threads(), "dtype": "float32 base and LoRA", "torch": torch.__version__,
        "elapsed_seconds_including_model_load": time.perf_counter() - start,
        "limitations": v2["limitations"] + (["Micro is a subset of main and cannot be counted as independent results."]
                                               if args.mode == "micro" else [])}
    with (destination / "result.json").open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("A1_SCM_V2_COMPLETE", json.dumps({"mode": args.mode, "pairs": len(jobs),
        "seconds": result["elapsed_seconds_including_model_load"]}), flush=True)


if __name__ == "__main__":
    main()

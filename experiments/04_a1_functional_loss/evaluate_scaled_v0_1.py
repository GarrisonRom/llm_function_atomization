#!/usr/bin/env python3
"""Free-generation evaluation with saved inputs, references and complete replies."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
sys.path.insert(0, str(ROOT / "experiments/03_scale_up"))
from build_data_v0_1 import sha
from evaluate_expanded_v0_1 import public_skill_row
from evaluate_v0_1 import PAIR_GUIDANCE, assess, candidate_diagnostic, generate, public_skill_check
from expanded_common_v0_1 import load_development, read_cfg
from scaled_common_v0_1 import CONFIG, config, load_scaled
import eval_scale_v0_1 as project_eval


def choose_diagnostics(rows, seed):
    return {r["pair_id"] for r in sorted(rows, key=lambda r: hashlib.sha256(
        f"{seed}|candidate-diagnostic|{r['pair_id']}".encode()).hexdigest())[:32]}


def write_metrics(path, obj):
    with path.open("x", encoding="utf8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", required=True, choices=("paired", "broad"))
    args = parser.parse_args()
    cfg = config()
    baseline = args.method in cfg["paired_baselines"]
    if (baseline and (args.seed is not None or args.set != "paired")) or (
            not baseline and (args.method not in cfg["methods"] or args.seed not in cfg["seeds"])):
        raise ValueError("Invalid method, seed or development-set combination")
    out = ROOT / cfg["output_dir"]
    preflight = json.loads((out / "preflight.json").read_text(encoding="utf8"))
    if preflight.get("status") != "complete" or preflight.get("config_sha256") != sha(CONFIG):
        raise ValueError("Missing or stale preflight")
    if args.set == "paired":
        rows, group_ids, metadata = load_scaled(cfg, "candidate_validation")
        if metadata != preflight["paired_development"]:
            raise ValueError("Paired development changed after preflight")
    else:
        rows, group_ids, metadata = load_development(read_cfg())
        if metadata != preflight["broad_development"]:
            raise ValueError("Broad development changed after preflight")
    label = args.method if baseline else f"{args.seed}/{args.method}"
    dest = out / "evaluation" / args.set / label
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    if not baseline:
        adapter = out / "adapters" / str(args.seed) / args.method
        training = json.loads((adapter / "result.json").read_text(encoding="utf8"))
        if (training.get("status") != "complete" or training.get("config_sha256") != sha(CONFIG)
                or training.get("method") != args.method or training.get("seed") != args.seed
                or training.get("data_manifest_sha256") != preflight["train"]["dataset_manifest_sha256"]):
            raise ValueError("Adapter training marker missing or mismatched")
        model = PeftModel.from_pretrained(model, adapter / "adapter", is_trainable=False).eval()
    dest.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    counts = collections.defaultdict(collections.Counter)
    cost = collections.Counter()
    predictions = dest / "predictions.jsonl"
    with predictions.open("x", encoding="utf8", newline="\n") as handle:
        for op in cfg["operations"]:
            selected = rows[op]
            if args.set == "paired":
                guided = args.method in ("BASE_GUIDED", "BASE_SKILL")
                instructions = [("Skill: " + PAIR_GUIDANCE[op] + "\n\n" if guided else "") + view["instruction"]
                                for pair in selected for view in pair["views"]]
                initial = generate(model, tokenizer, instructions, cfg)
                final = list(initial)
                retry_indices, retry_jobs = [], []
                if args.method == "BASE_SKILL":
                    for i, pair in enumerate(selected):
                        for j, view in enumerate(pair["views"]):
                            index = 2 * i + j
                            if not public_skill_check(op, view["instruction"], initial[index]["text"]):
                                retry_indices.append(index)
                                retry_jobs.append([{"role": "user", "content": instructions[index]},
                                    {"role": "assistant", "content": initial[index]["text"]},
                                    {"role": "user", "content": "The answer failed a format, supplied-input rule, or public-example check. Recheck the input and return the requested output."}])
                retries = generate(model, tokenizer, retry_jobs, cfg) if retry_jobs else []
                for index, retry in zip(retry_indices, retries, strict=True):
                    final[index] = retry
                selected_diagnostics = choose_diagnostics(selected, cfg["bootstrap_seed"])
                retry_set = set(retry_indices)
                for i, pair in enumerate(selected):
                    results = [assess(pair, j, final[2*i+j]["text"]) for j in (0, 1)]
                    diagnostic = None
                    if pair["pair_id"] in selected_diagnostics:
                        # Diagnostics are conditioned on the prompt seen during free generation.
                        working = dict(pair)
                        working["views"] = [dict(view, instruction=instructions[2*i+j])
                                            for j, view in enumerate(pair["views"])]
                        diagnostic = candidate_diagnostic(model, tokenizer, working, cfg)
                    record = {"sample_id": pair["pair_id"], "operation": op, "variant": pair["variant"],
                        "language": pair["language"], "source": pair["source"],
                        "source_group_component": group_ids[pair["pair_id"]], "views": pair["views"],
                        "initial_outputs": initial[2*i:2*i+2], "final_outputs": final[2*i:2*i+2],
                        "retry_used": [2*i+j in retry_set for j in (0, 1)], "assessments": results,
                        "proxy": {"proxy_success": all(x["answer_correct"] for x in results)},
                        "candidate_diagnostic": diagnostic}
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts["operation/" + op]["n"] += 1
                    counts["operation/" + op]["both_answer_proxy_correct"] += int(record["proxy"]["proxy_success"])
            else:
                instructions = [row["instruction"] for row in selected]
                initial = generate(model, tokenizer, instructions, cfg)
                retries = []
                for row, reply in zip(selected, initial, strict=True):
                    proxy = project_eval.score(row, reply["text"])
                    record = {"sample_id": op + "\u001f" + row["sample_id"], "source_sample_id": row["sample_id"],
                        "operation": op, "stratum": row["stratum"], "language": row["language"],
                        "source": row["source"], "task_kind": row["task_kind"],
                        "source_group_component": group_ids[(op, row["sample_id"])],
                        "instruction": row["instruction"], "reference": row["target"],
                        "initial_output": reply, "final_output": reply, "proxy": proxy}
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    counts["operation/" + op]["n"] += 1
                    counts["operation/" + op]["proxy_success"] += int(bool(proxy.get("proxy_success")))
                    counts["operation/" + op]["format_valid"] += int(bool(proxy.get("format_valid")))
            calls = initial + retries
            cost["model_generations"] += len(calls)
            cost["retries"] += len(retries)
            cost["input_tokens"] += sum(x["input_tokens"] for x in calls)
            cost["output_tokens"] += sum(x["output_tokens"] for x in calls)
            cost["generation_limit_count"] += sum(x["hit_generation_limit"] for x in calls)
            handle.flush()
            print("A1_SCALED_EVAL", label, args.set, op, json.dumps(dict(counts["operation/" + op])), flush=True)
    metrics = {"status": "complete", "method": args.method, "seed": args.seed, "set": args.set,
        "rows": metadata["rows"], "groups": {k: dict(v) for k, v in sorted(counts.items())},
        "cost": dict(cost), "candidate_diagnostic_pairs": sum(min(32, len(rows[op])) for op in cfg["operations"])
            if args.set == "paired" else 0,
        "wall_seconds_including_scoring_and_diagnostics": time.perf_counter() - start,
        "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "config_sha256": sha(CONFIG), "data_manifest_sha256": preflight["train"]["dataset_manifest_sha256"],
        "evaluator_sha256": sha(Path(__file__)), "predictions_sha256": sha(predictions),
        "limitations": cfg["limitations"]}
    write_metrics(dest / "metrics.json", metrics)
    print("A1_SCALED_EVAL_COMPLETE", label, args.set, json.dumps(dict(cost)), flush=True)


if __name__ == "__main__":
    main()

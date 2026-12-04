#!/usr/bin/env python3
"""Evaluate A1 pilot adapters on the full pre-existing candidate development set."""
from __future__ import annotations

import argparse
import collections
import copy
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
from expanded_common_v0_1 import CONFIG, load_development, read_cfg
from evaluate_v0_1 import generate
from train_v0_1 import ADDENDUM, CONFIG as PILOT_CONFIG
import eval_scale_v0_1 as project_eval


def public_skill_row(row):
    """Expose to the Skill checker only fields derivable from a displayed input."""
    kind, ctx = row["task_kind"], row["context"]
    required = {
        "span": ("passage",), "number": (), "mcq": ("ids",),
        "table_choice": ("case",), "python": ("public_tests",),
        "redact": ("original", "old", "replacement"), "table_judge": ("case", "statements"),
        "anli_judge": (), "scifact_judge": (),
    }
    if kind not in required:
        raise ValueError(f"Unsupported task kind: {kind}")
    public = {name: copy.deepcopy(ctx[name]) for name in required[kind]}
    if kind in ("anli_judge", "scifact_judge"):
        public["items"] = [{"item_id": item["item_id"]} for item in ctx["items"]]
    if kind == "scifact_judge":
        public["materials"] = [{"material_id": material["material_id"],
            "sentences": [{"id": sentence["id"]} for sentence in material["sentences"]]}
            for material in ctx["materials"]]
    return {"task_kind": kind, "context": public}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    cfg = read_cfg()
    if args.method not in cfg["methods"]:
        raise ValueError("Unknown evaluation condition")
    output = ROOT / cfg["output_dir"]
    audit = json.loads((output / "data_audit.json").read_text(encoding="utf8"))
    rows, group_by_sample, metadata = load_development(cfg)
    if (audit["status"] != "complete" or audit["data"] != metadata or
            audit["evaluator_sha256"] != sha(Path(__file__)) or
            audit["common_sha256"] != sha(ROOT / "experiments/04_a1_functional_loss/expanded_common_v0_1.py") or
            audit["project_scorer_sha256"] != sha(ROOT / "experiments/03_scale_up/eval_scale_v0_1.py")):
        raise ValueError("Expanded evaluation source, checker or code does not match the completed audit")
    dest = output / "evaluation" / args.method
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    if args.method not in ("BASE", "BASE_GUIDED", "BASE_SKILL"):
        adapter_dir = ROOT / cfg["pilot_experiment"] / "adapters" / args.method
        training = json.loads((adapter_dir / "result.json").read_text(encoding="utf8"))
        if (training.get("status") != "complete" or training.get("config_sha256") != sha(PILOT_CONFIG)
                or training.get("loss_addendum_sha256") != sha(ADDENDUM)
                or training.get("data_manifest_sha256") != metadata["pilot_data_manifest_sha256"]):
            raise ValueError(f"Pilot adapter is missing or mismatched: {args.method}")
        model = PeftModel.from_pretrained(model, adapter_dir / "adapter", is_trainable=False).eval()
    dest.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    counters = collections.defaultdict(collections.Counter)
    totals = collections.Counter()
    with (dest / "predictions.jsonl").open("x", encoding="utf8", newline="\n") as handle:
        for op in cfg["operations"]:
            subset = rows[op]
            guided = args.method in ("BASE_GUIDED", "BASE_SKILL")
            instructions = [("Skill: " + project_eval.GUIDANCE[row["task_kind"]] + "\n\n" if guided else "")
                            + row["instruction"] for row in subset]
            first = generate(model, tokenizer, instructions, cfg)
            final = list(first)
            retry_indices, retry_jobs, retries = [], [], []
            if args.method == "BASE_SKILL":
                for i, (row, first_output) in enumerate(zip(subset, first, strict=True)):
                    passed, feedback = project_eval.skill_check(public_skill_row(row), first_output["text"])
                    if not passed:
                        retry_indices.append(i)
                        retry_jobs.append([{"role": "user", "content": instructions[i]},
                            {"role": "assistant", "content": first_output["text"]},
                            {"role": "user", "content": "Check feedback: " + feedback + " Reconsider and return the requested output only."}])
                if retry_jobs:
                    retries = generate(model, tokenizer, retry_jobs, cfg)
                for index, value in zip(retry_indices, retries, strict=True):
                    final[index] = value
            retry_set = set(retry_indices)
            for i, (row, initial, prediction) in enumerate(zip(subset, first, final, strict=True)):
                evaluation = project_eval.score(row, prediction["text"])
                initial_eval = project_eval.score(row, initial["text"]) if i in retry_set else evaluation
                record = {"sample_id": row["sample_id"], "operation": op, "stratum": row["stratum"],
                    "language": row["language"], "source_id": row["source"]["dataset_id"],
                    "source_group_component": group_by_sample[(op, row["sample_id"])],
                    "task_kind": row["task_kind"], "initial_output": initial, "final_output": prediction,
                    "retry_used": i in retry_set, "initial_proxy": initial_eval, "proxy": evaluation}
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                for group in ("operation/" + op, "stratum/" + row["stratum"], "language/" + row["language"],
                              "source/" + row["source"]["dataset_id"], "task/" + row["task_kind"]):
                    counter = counters[group]
                    counter["n"] += 1
                    counter["proxy_success"] += int(bool(evaluation.get("proxy_success")))
                    counter["format_valid"] += int(bool(evaluation.get("format_valid")))
                    counter["retry_count"] += int(i in retry_set)
                    for field in ("items_total", "labels_correct", "citations_correct", "joint_correct", "rationale_nonempty"):
                        if field in evaluation:
                            counter[field] += int(evaluation[field])
            calls = first + retries
            totals["model_generations"] += len(calls)
            totals["retries"] += len(retries)
            totals["input_tokens"] += sum(x["input_tokens"] for x in calls)
            totals["output_tokens"] += sum(x["output_tokens"] for x in calls)
            totals["generation_limit_count"] += sum(x["hit_generation_limit"] for x in calls)
            handle.flush()
            print("A1_EXPANDED_EVAL", args.method, op, json.dumps(dict(counters["operation/" + op])), flush=True)
    metrics = {"status": "complete", "method": args.method, "split": "candidate_validation",
        "rows": metadata["rows"], "groups": {k: dict(v) for k, v in sorted(counters.items())},
        "cost": dict(totals), "wall_seconds_including_scoring": time.perf_counter() - started,
        "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "config_sha256": sha(CONFIG), "data_audit_sha256": sha(output / "data_audit.json"),
        "evaluator_sha256": sha(Path(__file__)), "predictions_sha256": sha(dest / "predictions.jsonl"),
        "limitations": cfg["limitations"]}
    (dest / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_EXPANDED_EVAL_COMPLETE", args.method, json.dumps({"rows": metadata["rows"], "cost": dict(totals)}), flush=True)


if __name__ == "__main__":
    main()

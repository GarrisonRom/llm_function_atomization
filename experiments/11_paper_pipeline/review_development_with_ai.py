#!/usr/bin/env python3
"""Blinded, evidence-quoted exploratory review of paired generated answers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from train_sft_baselines import digest, keyhash

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, value):
    temp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def text_leaves(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [x for v in value.values() for x in text_leaves(v)]
    if isinstance(value, list):
        return [x for v in value for x in text_leaves(v)]
    return []


def parse_review(raw, row, criteria, statuses):
    parsed, parse_error = None, None
    try:
        start = raw.find("{")
        if start < 0:
            raise ValueError("no JSON object")
        parsed, _ = json.JSONDecoder().raw_decode(raw[start:])
        if not isinstance(parsed, dict) or not isinstance(parsed.get("criteria"), dict):
            raise ValueError("missing criteria object")
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        parse_error = str(exc)
    input_values = text_leaves(row["input"])
    answer = row["answer"]
    result = {}
    for name in criteria:
        item = parsed.get("criteria", {}).get(name, {}) if parsed else {}
        if not isinstance(item, dict):
            item = {}
        raw_status = item.get("status")
        status = raw_status if raw_status in statuses else "uncertain"
        input_quote = item.get("input_quote") if isinstance(item.get("input_quote"), str) else ""
        output_quote = item.get("output_quote") if isinstance(item.get("output_quote"), str) else ""
        input_verified = bool(input_quote and any(input_quote in value for value in input_values))
        output_verified = bool(output_quote and output_quote in answer)
        reason = item.get("reason") if isinstance(item.get("reason"), str) else ""
        verification = "not_required_for_uncertain_or_not_applicable"
        if status in ("pass", "fail"):
            if not (input_verified and output_verified and reason.strip()):
                status = "uncertain"
                verification = "downgraded_missing_unverifiable_quote_or_reason"
            else:
                verification = "literal_quotes_verified_not_semantic_truth"
        if name == "completion" and not answer.strip():
            status = "fail"
            verification = "deterministic_empty_answer"
        result[name] = {"status": status, "reviewer_status": raw_status, "reason": reason,
                        "input_quote": input_quote, "output_quote": output_quote,
                        "input_quote_exists": input_verified, "output_quote_exists": output_verified,
                        "verification": verification}
    return result, parse_error


def summarize(records, cfg):
    by_key, lookup = defaultdict(Counter), {}
    for r in records:
        for criterion, item in r["criteria"].items():
            by_key[(r["operation"], r["mode"], criterion)][item["status"]] += 1
            lookup[(r["operation"], r["sample_id"], r["mode"], criterion)] = item["status"]
    summary = []
    for (operation, mode, criterion), counts in sorted(by_key.items()):
        n = counts["pass"] + counts["fail"] + counts["uncertain"]
        summary.append({"operation": operation, "mode": mode, "criterion": criterion,
            "n_applicable_or_uncertain": n, "pass": counts["pass"], "fail": counts["fail"],
            "uncertain": counts["uncertain"], "not_applicable": counts["not_applicable"],
            "confirmed_pass_rate": counts["pass"] / n if n else None,
            "review_uncertainty_rate": counts["uncertain"] / n if n else None,
            "unresolved_range": [counts["pass"] / n, (counts["pass"] + counts["uncertain"]) / n] if n else None})
    ops = sorted({r["operation"] for r in records})
    pairs = cfg.get("comparison_pairs", [("expert", "shared"), ("shared_skill", "shared"),
                                         ("expert_skill", "expert"), ("expert_skill", "shared_skill")])
    groups = {(r["operation"], r["sample_id"]): r["material_group_id"] for r in records}
    comparisons = []
    for op in ops:
        samples = sorted({r["sample_id"] for r in records if r["operation"] == op})
        for criterion in cfg["criteria"]:
            for left, right in pairs:
                grouped = defaultdict(list)
                for sid in samples:
                    a = lookup.get((op, sid, left, criterion), "uncertain")
                    b = lookup.get((op, sid, right, criterion), "uncertain")
                    if a in ("pass", "fail") and b in ("pass", "fail"):
                        grouped[groups[(op, sid)]].append(int(a == "pass") - int(b == "pass"))
                group_ids = sorted(grouped)
                vals = np.asarray([np.mean(grouped[g]) for g in group_ids], dtype=np.float64)
                if len(vals):
                    rng = np.random.Generator(np.random.PCG64(20261122))
                    boot = vals[rng.integers(0, len(vals), size=(2000, len(vals)))].mean(axis=1)
                    interval = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
                    mean = float(np.mean(vals))
                else:
                    mean, interval = None, None
                comparisons.append({"operation": op, "criterion": criterion, "left": left, "right": right,
                    "total_paired_samples": len(samples), "determinate_paired_samples": sum(len(v) for v in grouped.values()),
                    "determinate_material_groups": len(vals), "mean_difference": mean,
                    "material_group_bootstrap_95_percentile_interval": interval})
            if not {"expert_skill", "expert", "shared_skill", "shared"}.issubset({r["mode"] for r in records}):
                continue
            grouped = defaultdict(list)
            for sid in samples:
                order = [lookup.get((op, sid, m, criterion), "uncertain")
                         for m in ("expert_skill", "expert", "shared_skill", "shared")]
                if all(v in ("pass", "fail") for v in order):
                    y = [int(v == "pass") for v in order]
                    grouped[groups[(op, sid)]].append(y[0] - y[1] - y[2] + y[3])
            values = np.asarray([np.mean(grouped[g]) for g in sorted(grouped)], dtype=np.float64)
            if len(values):
                rng = np.random.Generator(np.random.PCG64(20261122))
                boot = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
                interval = [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]
                mean = float(np.mean(values))
            else:
                mean, interval = None, None
            comparisons.append({"operation": op, "criterion": criterion, "contrast": "expert_x_skill_interaction",
                "total_paired_samples": len(samples), "determinate_paired_samples": sum(len(v) for v in grouped.values()),
                "determinate_material_groups": len(values), "mean_difference": mean,
                "material_group_bootstrap_95_percentile_interval": interval})
    return {"criteria_counts": summary, "paired_comparisons": comparisons,
            "bootstrap": {"generator": "PCG64", "seed": 20261122, "iterations": 2000,
                          "unit": "material group", "population": "determinate complete pairs only"},
            "limitations": ["Uncertainty bounds do not account for model reviewer errors.",
                            "Determinate-pair selection may bias comparisons; inspect pair coverage.",
                            "One model reviewer from the same model family; no independent human truth."]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    gen, data, out = ROOT / cfg["generation_directory"], ROOT / cfg["data_directory"], ROOT / cfg["output_directory"]
    result = json.loads((gen / "result.json").read_text(encoding="utf-8"))
    if result.get("status") != "complete" or digest(gen / "selection.json") != result["selection_sha256"]:
        raise ValueError("development generation incomplete or selection changed")
    selection = json.loads((gen / "selection.json").read_text(encoding="utf-8"))
    sample_ids = {r["sample_id"] for r in selection["rows"]}
    data_path = data / "task_development.jsonl"
    if digest(data_path) != selection["data_sha256"]:
        raise ValueError("development data changed")
    source = {}
    with data_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["sample_id"] in sample_ids:
                source[r["sample_id"]] = r
    if set(source) != sample_ids:
        raise ValueError("selection missing in source")
    samples = []
    for mode in result["completed_modes"]:
        p = gen / (mode + ".jsonl")
        if digest(p) != result["files"][mode]:
            raise ValueError("generated output changed")
        rows = [json.loads(line) for line in p.open(encoding="utf-8")]
        if len(rows) != len(sample_ids) or {r["sample_id"] for r in rows} != sample_ids:
            raise ValueError("unpaired generation data")
        for row in rows:
            r = source[row["sample_id"]]
            samples.append({"blind_id": keyhash(cfg["blind_seed"], mode, row["sample_id"]),
                "sample_id": row["sample_id"], "material_group_id": row["material_group_id"],
                "operation": row["operation"], "mode": mode, "input": r["input"],
                "weak_source_reference": r["target"], "answer": row["answer"]})
    samples.sort(key=lambda r: r["blind_id"])
    if cfg["gpu_max_memory_fraction"] > .4 or not torch.cuda.is_available():
        raise ValueError("GPU limit invalid or CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU free memory")
    out.mkdir(parents=True, exist_ok=False)
    status_path = out / "status.json"
    started = time.monotonic()
    atomic(status_path, {"status": "loading_reviewer", "total": len(samples)})
    try:
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["review_model"], local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["review_model"], local_files_only=True,
                    device_map={"": 0}, quantization_config=quant, torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa")
        model.eval()
        reviews = []
        with (out / "reviews.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for i, row in enumerate(samples):
                body = {"task_input": row["input"], "weak_source_reference": row["weak_source_reference"],
                        "anonymous_model_response": row["answer"]}
                messages = [{"role": "system", "content": cfg["instructions"]},
                            {"role": "user", "content": json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2)}]
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                raw, parse_error, reviewer_tokens = "", None, 0
                if len(ids) > cfg["max_input_tokens"]:
                    parse_error = "review_input_too_long_not_truncated"
                    items, _ = parse_review("", row, cfg["criteria"], cfg["valid_statuses"])
                else:
                    x = torch.tensor([ids], dtype=torch.long, device="cuda")
                    with torch.inference_mode():
                        y = model.generate(input_ids=x, do_sample=False, num_beams=1,
                                max_new_tokens=cfg["max_new_tokens"],
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                                eos_token_id=model.generation_config.eos_token_id)
                    tokens = y[0, x.shape[1]:].tolist()
                    reviewer_tokens = len(tokens)
                    raw = tokenizer.decode(tokens, skip_special_tokens=True)
                    items, parse_error = parse_review(raw, row, cfg["criteria"], cfg["valid_statuses"])
                    del x, y
                record = {k: row[k] for k in ("blind_id", "sample_id", "material_group_id", "operation", "mode")}
                record.update({"criteria": items, "reviewer_raw": raw, "parse_error": parse_error,
                               "reviewer_input_tokens": len(ids), "reviewer_output_tokens": reviewer_tokens})
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                reviews.append(record)
                if i % 10 == 0:
                    atomic(status_path, {"status": "reviewing", "completed": i + 1, "total": len(samples),
                        "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                        "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                        "elapsed_seconds": round(time.monotonic() - started, 1),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        summary = summarize(reviews, cfg)
        atomic(out / "summary.json", summary)
        atomic(out / "result.json", {"status": "complete", "reviews": len(reviews),
            "reviews_sha256": digest(out / "reviews.jsonl"), "summary_sha256": digest(out / "summary.json"),
            "generation_result_sha256": digest(gen / "result.json"), "config_sha256": digest(config_path),
            "script_sha256": digest(Path(__file__)), "note": cfg["note"]})
        atomic(status_path, {"status": "complete", "reviews": len(reviews),
                             "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status_path, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                             "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Retry only truncated, unparseable blind reviews without altering originals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from review_development_with_ai import parse_review, summarize
from train_sft_baselines import atomic, digest

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    original_config_path = ROOT / cfg["original_review_config"]
    oc = json.loads(original_config_path.read_text(encoding="utf-8"))
    original = ROOT / cfg["original_review_directory"]
    result = json.loads((original / "result.json").read_text(encoding="utf-8"))
    if (result.get("status") != "complete" or digest(original / "reviews.jsonl") != result["reviews_sha256"] or
            digest(original_config_path) != result["config_sha256"]):
        raise ValueError("original review incomplete or changed")
    gen = ROOT / oc["generation_directory"]
    generation = json.loads((gen / "result.json").read_text(encoding="utf-8"))
    if digest(gen / "result.json") != result["generation_result_sha256"]:
        raise ValueError("generation result changed")
    selection = json.loads((gen / "selection.json").read_text(encoding="utf-8"))
    if digest(gen / "selection.json") != generation["selection_sha256"]:
        raise ValueError("generation selection changed")
    data_path = ROOT / oc["data_directory"] / "task_development.jsonl"
    if digest(data_path) != selection["data_sha256"]:
        raise ValueError("review input data changed")
    wanted = {r["sample_id"] for r in selection["rows"]}
    sources = {r["sample_id"]: r for r in (json.loads(line) for line in data_path.open(encoding="utf-8"))
               if r["sample_id"] in wanted}
    if set(sources) != wanted:
        raise ValueError("missing review inputs")
    answers = {}
    for mode in generation["completed_modes"]:
        path = gen / (mode + ".jsonl")
        if digest(path) != generation["files"][mode]:
            raise ValueError("generated response changed")
        for row in (json.loads(line) for line in path.open(encoding="utf-8")):
            key = (row["mode"], row["sample_id"])
            if key in answers:
                raise ValueError("duplicate generated response")
            answers[key] = row["answer"]
    records = [json.loads(line) for line in (original / "reviews.jsonl").open(encoding="utf-8")]
    if len(records) != result["reviews"] or len({(r["mode"], r["sample_id"]) for r in records}) != len(records):
        raise ValueError("original review record count or uniqueness failure")
    eligible = [r for r in records if r.get("parse_error") and
                r.get("reviewer_output_tokens", 0) >= oc["max_new_tokens"]]
    if cfg["retry_max_new_tokens"] <= oc["max_new_tokens"]:
        raise ValueError("retry cap must exceed original cap")
    if cfg["gpu_max_memory_fraction"] > .40 or not torch.cuda.is_available():
        raise ValueError("GPU limit invalid or CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient GPU free memory")
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        atomic(status, {"status": "loading_reviewer", "eligible": len(eligible)})
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        tokenizer = AutoTokenizer.from_pretrained(ROOT / oc["review_model"], local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(ROOT / oc["review_model"], local_files_only=True,
                    device_map={"": 0}, quantization_config=quant, torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa")
        model.eval()
        retried, merged = {}, []
        with (out / "retry_records.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for i, old in enumerate(eligible):
                source = sources[old["sample_id"]]
                answer = answers[(old["mode"], old["sample_id"])]
                body = {"task_input": source["input"], "weak_source_reference": source["target"],
                        "anonymous_model_response": answer}
                messages = [{"role": "system", "content": oc["instructions"]},
                            {"role": "user", "content": json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2)}]
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                if len(ids) > oc["max_input_tokens"]:
                    raise ValueError("retry unexpectedly exceeds unchanged input token limit")
                x = torch.tensor([ids], dtype=torch.long, device="cuda")
                with torch.inference_mode():
                    y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, num_beams=1,
                        max_new_tokens=cfg["retry_max_new_tokens"],
                        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                        eos_token_id=model.generation_config.eos_token_id)
                tokens = y[0, x.shape[1]:].tolist()
                raw = tokenizer.decode(tokens, skip_special_tokens=True)
                parsed, parse_error = parse_review(raw, {"input": source["input"], "answer": answer},
                                                   oc["criteria"], oc["valid_statuses"])
                new = {k: old[k] for k in ("blind_id", "sample_id", "material_group_id", "operation", "mode")}
                new.update({"criteria": parsed, "reviewer_raw": raw, "parse_error": parse_error,
                            "reviewer_input_tokens": len(ids), "reviewer_output_tokens": len(tokens),
                            "review_revision": "retry_original_cap_truncation", "original_parse_error": old["parse_error"]})
                log.write(json.dumps(new, ensure_ascii=False) + "\n")
                log.flush()
                retried[(old["mode"], old["sample_id"])] = new
                del x, y
                if i % 10 == 0:
                    atomic(status, {"status": "reviewing_truncation_retries", "completed": i + 1,
                        "total": len(eligible), "elapsed_seconds": round(time.monotonic() - started, 1),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
        original_counts, revised_counts = defaultdict(Counter), defaultdict(Counter)
        for old in records:
            new = retried.get((old["mode"], old["sample_id"]), old)
            merged.append(new)
            for criterion in oc["criteria"]:
                original_counts[criterion][old["criteria"][criterion]["status"]] += 1
                revised_counts[criterion][new["criteria"][criterion]["status"]] += 1
        with (out / "merged_reviews.jsonl").open("x", encoding="utf-8", newline="\n") as log:
            for row in merged:
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
        aggregate = summarize(merged, oc)
        aggregate["revision"] = {"eligible": len(eligible),
            "retry_parse_success": sum(not r["parse_error"] for r in retried.values()),
            "retry_parse_failure": sum(bool(r["parse_error"]) for r in retried.values()),
            "original_criterion_counts": {k: dict(v) for k, v in original_counts.items()},
            "revised_criterion_counts": {k: dict(v) for k, v in revised_counts.items()},
            "note": cfg["note"]}
        atomic(out / "summary.json", aggregate)
        atomic(out / "result.json", {"status": "complete", "total_records": len(merged),
            "eligible_retries": len(eligible), "original_review_result_sha256": digest(original / "result.json"),
            "original_reviews_sha256": digest(original / "reviews.jsonl"),
            "retry_records_sha256": digest(out / "retry_records.jsonl"),
            "merged_reviews_sha256": digest(out / "merged_reviews.jsonl"),
            "summary_sha256": digest(out / "summary.json"), "config_sha256": digest(config_path),
            "script_sha256": digest(Path(__file__)), "note": cfg["note"]})
        atomic(status, {"status": "complete", "eligible_retries": len(eligible),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()

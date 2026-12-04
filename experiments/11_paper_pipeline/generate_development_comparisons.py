#!/usr/bin/env python3
"""Generate paired development answers for baseline, expert and workflow."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_sft_baselines import choose_stratified, digest, keyhash

ROOT = Path(__file__).resolve().parents[2]


def atomic(path, value):
    temp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with temp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(temp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    data, sft, out = ROOT / cfg["data_directory"], ROOT / cfg["sft_directory"], ROOT / cfg["output_directory"]
    data_manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if data_manifest["status"] != "exploratory_candidates_not_quality_approved":
        raise ValueError("candidate manifest not complete")
    path = data / "task_development.jsonl"
    if digest(path) != data_manifest["outputs"][path.name]["sha256"]:
        raise ValueError("development file changed")
    sft_status = json.loads((sft / "status.json").read_text(encoding="utf-8"))
    if sft_status.get("status") != "complete":
        raise ValueError("SFT baselines not complete")
    if cfg["gpu_max_memory_fraction"] > .35 or not torch.cuda.is_available():
        raise ValueError("GPU limit invalid or CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    by_group = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["partition"] != "task_development" or row["operation"] not in cfg["operations"]:
                raise ValueError("unexpected development row")
            key = (row["operation"], row["material_group_id"])
            rank = (keyhash(cfg["selection_seed"], "within_group", row["sample_id"]),
                    row["sample_id"].encode("utf-8"))
            if key not in by_group or rank < by_group[key][0]:
                by_group[key] = (rank, row)
    selected = []
    for op in cfg["operations"]:
        rows = [r for (_, _), (_, r) in by_group.items() if r["operation"] == op]
        selected.extend(choose_stratified(rows, cfg["samples_per_operation"], cfg["selection_seed"], "evaluation:" + op))
    selected.sort(key=lambda r: (cfg["operations"].index(r["operation"]),
                                 keyhash(cfg["selection_seed"], "generation_order", r["sample_id"])))
    if len({r["sample_id"] for r in selected}) != len(selected):
        raise ValueError("duplicate evaluation sample")
    out.mkdir(parents=True, exist_ok=False)
    status_path = out / "status.json"
    started = time.monotonic()
    try:
        atomic(out / "selection.json", {"status": "frozen_before_generation", "sample_count": len(selected),
            "distinct_material_groups": len({r["material_group_id"] for r in selected}),
            "source_counts": dict(Counter(r["operation"] + "/" + r["stratum"] for r in selected)),
            "rows": [{"sample_id": r["sample_id"], "operation": r["operation"],
                      "material_group_id": r["material_group_id"], "stratum": r["stratum"]} for r in selected],
            "data_sha256": digest(path), "config_sha256": digest(config_path),
            "script_sha256": digest(Path(__file__)),
            "limitations": ["Exploratory candidate development cases; not the final paper test.",
                            "Source references, semantic quality, near duplicates and constituent rights are not fully verified.",
                            "The workflow is fixed two-call self-review without an independent verifier."]})
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
        completed_modes = []
        for mode in cfg["modes"]:
            output_path = out / (mode + ".jsonl")
            mode_rows = []
            with output_path.open("x", encoding="utf-8", newline="\n") as log:
                operations = cfg["operations"] if mode.startswith("expert") else [None]
                for selected_op in operations:
                    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
                              torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
                    adapter_dir = None
                    if mode != "raw_base":
                        adapter_dir = sft / (selected_op if selected_op is not None else "warm") / "final" / "adapter"
                        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=False)
                    model.eval()
                    eos = model.generation_config.eos_token_id
                    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
                    local_rows = [r for r in selected if selected_op is None or r["operation"] == selected_op]
                    for row in local_rows:
                        prompt_ids = row["tokenized"]["input_ids"][:row["tokenized"]["prompt_length"]]
                        calls = []

                        def generate(input_ids):
                            started_call = time.perf_counter()
                            x = torch.tensor([input_ids], dtype=torch.long, device="cuda")
                            with torch.inference_mode():
                                y = model.generate(input_ids=x, do_sample=False, num_beams=1,
                                    max_new_tokens=cfg["max_new_tokens_each_call"],
                                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                                    eos_token_id=eos)
                            generated = y[0, x.shape[1]:].tolist()
                            text = tokenizer.decode(generated, skip_special_tokens=True)
                            hit_limit = len(generated) >= cfg["max_new_tokens_each_call"] and (not generated or generated[-1] not in eos_ids)
                            calls.append({"input_tokens": len(input_ids), "output_tokens": len(generated),
                                          "elapsed_seconds": round(time.perf_counter() - started_call, 4),
                                          "max_output_reached": hit_limit})
                            del x, y
                            return text

                        draft = generate(prompt_ids)
                        answer = draft
                        if mode.endswith("_skill"):
                            original_input = json.dumps(row["input"], ensure_ascii=False, sort_keys=True, indent=2)
                            messages = [{"role": "user", "content": original_input},
                                        {"role": "assistant", "content": draft},
                                        {"role": "user", "content": cfg["skill_revision_prompts"][row["operation"]]}]
                            next_ids = tokenizer.apply_chat_template(messages, tokenize=True,
                                       add_generation_prompt=True, enable_thinking=False)
                            answer = generate(next_ids)
                        record = {"sample_id": row["sample_id"], "material_group_id": row["material_group_id"],
                                  "operation": row["operation"], "mode": mode, "draft": draft,
                                  "answer": answer, "calls": calls,
                                  "adapter_sha256": digest(adapter_dir / "adapter_model.safetensors") if adapter_dir else None,
                                  "empty_final_answer": not bool(answer.strip())}
                        log.write(json.dumps(record, ensure_ascii=False) + "\n")
                        log.flush()
                        mode_rows.append(row["sample_id"])
                        atomic(status_path, {"status": "generating", "mode": mode,
                            "completed_in_mode": len(mode_rows), "total_in_mode": len(selected),
                            "completed_modes": completed_modes,
                            "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 3),
                            "gpu_peak_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                            "elapsed_seconds": round(time.monotonic() - started, 1),
                            "updated_utc": datetime.now(timezone.utc).isoformat()})
                    del model
                    torch.cuda.empty_cache()
            if set(mode_rows) != {r["sample_id"] for r in selected} or len(mode_rows) != len(selected):
                raise ValueError("condition omitted or duplicated an evaluation row")
            completed_modes.append(mode)
            print("GENERATION_MODE_COMPLETE", mode, len(mode_rows), flush=True)
        atomic(out / "result.json", {"status": "complete", "completed_modes": completed_modes,
               "sample_count_per_mode": len(selected), "selection_sha256": digest(out / "selection.json"),
               "files": {mode: digest(out / (mode + ".jsonl")) for mode in cfg["modes"]},
               "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)),
               "elapsed_seconds": round(time.monotonic() - started, 1),
               "note": "Generated outputs only; no semantic quality has yet been established."})
        atomic(status_path, {"status": "complete", "completed_modes": completed_modes,
                             "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status_path, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                             "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()

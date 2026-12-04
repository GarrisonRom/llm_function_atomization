#!/usr/bin/env python3
"""Generate paired development answers for the five FP32 training arms."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time
import traceback

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_sft_baselines import atomic, digest

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    config_path = ROOT / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    source = ROOT / cfg["selection_directory"]
    intervention = ROOT / cfg["intervention_directory"]
    data = ROOT / cfg["data_directory"] / "task_development.jsonl"
    previous = json.loads((source / "result.json").read_text(encoding="utf-8"))
    im = json.loads((intervention / "manifest.json").read_text(encoding="utf-8"))
    if (previous.get("status") != "complete" or im.get("status") != "complete" or
            previous["selection_sha256"] != digest(source / "selection.json")):
        raise ValueError("paired development selection or intervention training incomplete")
    selection = json.loads((source / "selection.json").read_text(encoding="utf-8"))
    if digest(data) != selection["data_sha256"]:
        raise ValueError("development data changed")
    rows = {}
    for line in data.open(encoding="utf-8"):
        row = json.loads(line)
        rows[row["sample_id"]] = row
    chosen = [rows[r["sample_id"]] for r in selection["rows"]]
    if len({r["sample_id"] for r in chosen}) != selection["sample_count"]:
        raise ValueError("duplicate or missing selection")
    for op in cfg["operations"]:
        for mode in cfg["modes"]:
            name = op + "/" + mode
            path = intervention / name / "result.json"
            if digest(path) != im["results_sha256"][name]:
                raise ValueError("intervention result changed: " + name)
            arm = json.loads(path.read_text(encoding="utf-8"))
            if (arm.get("status") != "complete" or digest(intervention / name /
                "final/adapter/adapter_model.safetensors") != arm["final_adapter_sha256"]):
                raise ValueError("intervention adapter changed: " + name)
    if cfg["gpu_max_memory_fraction"] > .35 or cfg["disk_min_remaining_gib"] < 35:
        raise ValueError("resource contract exceeded")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < cfg["gpu_min_free_gib"] * 1024**3:
        raise RuntimeError("insufficient free GPU memory")
    out = ROOT / cfg["output_directory"]
    out.mkdir(parents=True, exist_ok=False)
    status = out / "status.json"
    started = time.monotonic()
    try:
        shutil.copyfile(source / "selection.json", out / "selection.json")
        if digest(out / "selection.json") != previous["selection_sha256"]:
            raise ValueError("copied selection changed")
        torch.cuda.set_per_process_memory_fraction(cfg["gpu_max_memory_fraction"])
        torch.set_num_threads(2)
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
        completed = []
        reference_totals = defaultdict(lambda: [0.0, 0, 0])
        for mode in cfg["modes"]:
            mode_rows = []
            with (out / (mode + ".jsonl")).open("x", encoding="utf-8", newline="\n") as log:
                for op in cfg["operations"]:
                    arm = intervention / op / mode
                    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
                              torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
                    model = PeftModel.from_pretrained(model, arm / "final/adapter", is_trainable=False)
                    model.eval()
                    eos = model.generation_config.eos_token_id
                    eos_ids = set(eos if isinstance(eos, list) else [eos]) if eos is not None else set()
                    for row in (r for r in chosen if r["operation"] == op):
                        if shutil.disk_usage(out).free < cfg["disk_min_remaining_gib"] * 1024**3:
                            raise RuntimeError("disk reserve reached")
                        ids = row["tokenized"]["input_ids"][:row["tokenized"]["prompt_length"]]
                        target_ids = row["tokenized"]["input_ids"]
                        full = torch.tensor([target_ids], dtype=torch.long, device="cuda")
                        prompt = row["tokenized"]["prompt_length"]
                        with torch.inference_mode():
                            result = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False)
                            logits = result.logits[0, prompt - 1:len(target_ids) - 1, :].float()
                            nll = float(F.cross_entropy(logits, full[0, prompt:], reduction="sum"))
                        target_count = len(target_ids) - prompt
                        if not math.isfinite(nll) or target_count <= 0:
                            raise ValueError("invalid reference teacher-forced NLL")
                        reference_totals[(mode, op)][0] += nll
                        reference_totals[(mode, op)][1] += target_count
                        reference_totals[(mode, op)][2] += 1
                        del full, result, logits
                        x = torch.tensor([ids], dtype=torch.long, device="cuda")
                        tic = time.perf_counter()
                        with torch.inference_mode():
                            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                num_beams=1, max_new_tokens=cfg["max_new_tokens_each_call"],
                                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                                eos_token_id=eos)
                        generated = y[0, x.shape[1]:].tolist()
                        answer = tokenizer.decode(generated, skip_special_tokens=True)
                        call = {"input_tokens": len(ids), "output_tokens": len(generated),
                                "elapsed_seconds": round(time.perf_counter() - tic, 4),
                                "max_output_reached": len(generated) >= cfg["max_new_tokens_each_call"] and
                                    (not generated or generated[-1] not in eos_ids)}
                        record = {"sample_id": row["sample_id"], "material_group_id": row["material_group_id"],
                                  "operation": op, "mode": mode, "answer": answer, "calls": [call],
                                  "reference_token_nll_sum_including_eos": nll,
                                  "reference_target_tokens_including_eos": target_count,
                                  "adapter_sha256": digest(arm / "final/adapter/adapter_model.safetensors"),
                                  "empty_final_answer": not bool(answer.strip())}
                        log.write(json.dumps(record, ensure_ascii=False) + "\n")
                        log.flush()
                        mode_rows.append(row["sample_id"])
                        atomic(status, {"status": "generating", "mode": mode,
                            "completed_in_mode": len(mode_rows), "total_in_mode": len(chosen),
                            "completed_modes": completed, "elapsed_seconds": round(time.monotonic() - started, 1),
                            "updated_utc": datetime.now(timezone.utc).isoformat()})
                        del x, y
                    del model
                    torch.cuda.empty_cache()
            if len(mode_rows) != len(chosen) or set(mode_rows) != {r["sample_id"] for r in chosen}:
                raise ValueError("condition is not paired with the frozen selection")
            completed.append(mode)
        nll_summary = {}
        for (mode, op), (nll, tokens, answers) in sorted(reference_totals.items()):
            nll_summary[mode + "/" + op] = {"nll_sum": nll, "target_tokens_including_eos": tokens,
                "answers": answers, "token_mean_nll": nll / tokens, "reference_ppl": math.exp(nll / tokens)}
        atomic(out / "result.json", {"status": "complete", "completed_modes": completed,
            "sample_count_per_mode": len(chosen), "selection_sha256": digest(out / "selection.json"),
            "files": {mode: digest(out / (mode + ".jsonl")) for mode in cfg["modes"]},
            "intervention_manifest_sha256": digest(intervention / "manifest.json"),
            "reference_ppl_by_mode_and_operation": nll_summary,
            "ppl_limit": "Teacher-forced fit to weak source references; not correctness or a measure of human likeness.",
            "config_sha256": digest(config_path), "script_sha256": digest(Path(__file__)), "note": cfg["note"]})
        atomic(status, {"status": "complete", "completed_modes": completed,
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                        "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare repeated and batched FP32 scoring on frozen SCM pairs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
from build_data_v0_1 import sha
from prepare_scm_local_v0_1 import config
from run_scm_local_v0_1 import score_no_grad
from scaled_common_v0_1 import config as scaled_config, load_scaled
from train_v0_1 import encode_pair


def batch_scores(model, example, pad):
    prompts, targets = example["prompts"], example["targets"]
    combinations = [(prompts[0], targets[0]), (prompts[0], targets[1]),
                    (prompts[1], targets[0]), (prompts[1], targets[1])]
    length = max(len(p) + len(y) for p, y in combinations)
    ids = torch.full((len(combinations), length), pad, dtype=torch.long)
    attention = torch.zeros_like(ids)
    for index, (prompt, answer) in enumerate(combinations):
        sequence = prompt + answer
        ids[index, -len(sequence):] = torch.tensor(sequence, dtype=torch.long)
        attention[index, -len(sequence):] = 1
    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=attention,
                       logits_to_keep=max(len(answer) for _, answer in combinations) + 1, use_cache=False)
        values = []
        for index, (_, answer) in enumerate(combinations):
            logits = output.logits[index, -len(answer)-1:-1, :].float()
            target = torch.tensor(answer, dtype=torch.long)
            values.append(float(-F.cross_entropy(logits, target, reduction="sum")))
    return values


def main():
    cfg = config()
    root = ROOT / cfg["output_dir"]
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    probe, _, meta = load_scaled(scaled_config(), "candidate_validation")
    if meta != selection["probe_data"]:
        raise ValueError("Probe data changed")
    destination = root / "score_batch_profile_v0_1"
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir()
    torch.set_num_threads(cfg["cpu_threads"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.float32, attn_implementation="sdpa").to("cpu")
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, ROOT / cfg["checkpoint_dir"] / "adapter", is_trainable=True).eval()
    rows = []
    for operation in cfg["operations"]:
        item = selection["items"][operation][0]
        row = next(row for row in probe[operation] if row["pair_id"] == item["probe_pair_id"])
        example = encode_pair(tokenizer, row, cfg)
        started = time.perf_counter()
        sequential = score_no_grad(model, example)["scores"]
        sequential_seconds = time.perf_counter() - started
        started = time.perf_counter()
        batched = batch_scores(model, example, tokenizer.pad_token_id)
        batched_seconds = time.perf_counter() - started
        output = {"operation": operation, "selection": item, "sequential_scores": sequential,
            "batched_scores": batched, "absolute_differences": [abs(a-b) for a,b in zip(sequential, batched)],
            "sequential_seconds": sequential_seconds, "batched_seconds": batched_seconds}
        rows.append(output)
        print("A1_SCM_BATCH_PROFILE", json.dumps(output), flush=True)
    result = {"status": "complete", "selection_sha256": sha(selection_path), "script_sha256": sha(Path(__file__)),
        "precision": "float32", "rows": rows,
        "limitations": ["Single-step score batching and timing only; numerical closeness does not prove gradient or free-generation equivalence.",
                        "Running with other processes, so wall-time ratios are indicative rather than isolated throughput benchmarks."]}
    with (destination / "result.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("A1_SCM_BATCH_PROFILE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

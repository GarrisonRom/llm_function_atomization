#!/usr/bin/env python3
"""Generate response-specific, automatically checked feedback for NLFT pilots.

Candidate answers come from the trained per-operation SFT adapters. Correctness
comes from the task's source reference or input-derived verifier; critiques are
templated program feedback, not human or LLM judgments.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import eval_scale_v0_1 as evaluation
import pilot_nlft_train_v0_2 as nlft
import pilot_train_v0_1 as common

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
MAX_EXAMPLES = 512
MAX_GENERATED = 192
SEED_OFFSET = 21


def feedback(row, text):
    kind, ctx = row["task_kind"], row["context"]
    snippet = " ".join(text.split())[:100] or "[empty]"
    if kind == "number":
        if evaluation.number(text) is None: return f"The response '{snippet}' is not a single numeric value as requested."
        return f"The numeric response '{snippet}' differs from the source-provided answer; recheck the calculation."
    if kind == "table_judge":
        parsed = evaluation.lines(text, evaluation.LINE_TABLE)
        expected_ids = {s["item_id"].lower() for s in ctx["statements"]}
        if set(parsed) != expected_ids: return "The response omits an item or fails the required item, label, citation, value and explanation format."
        ok, _ = evaluation.skill_check(row, text)
        return "At least one item uses a label or cited field/value inconsistent with the supplied table." if not ok else "The itemized response does not match all recorded labels and evidence."
    if kind == "table_choice":
        parsed = evaluation.parse_table_choice(text)
        if parsed is None: return f"The response '{snippet}' does not satisfy the DECISION|REASON format."
        return f"The proposed decision '{snippet}' fails the supplied constraint, missing-value, or tie-breaking rules."
    if kind == "mcq":
        if text.strip() not in ctx["ids"]: return f"The response '{snippet}' is not a permitted candidate ID."
        return f"The chosen candidate '{snippet}' does not match the answer supplied by the source dataset."
    if kind == "python":
        if not evaluation.check_code(text, ctx["public_tests"]): return "The proposed function fails a public example or the supported syntax check."
        return "The proposed function passes the public examples but fails at least one additional training I/O check."
    if kind == "redact":
        return "The proposed passage fails the requirement to replace the indicated text once while preserving all other characters."
    raise ValueError(f"No feedback rule for {kind}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    pairs = OUTPUT / "pair_data" / f"{args.operation}_train.jsonl"
    manifest = json.loads((OUTPUT / "pair_data/manifest.json").read_text(encoding="utf8"))
    if common.digest(pairs) != manifest["files"][pairs.name]["sha256"]: raise ValueError("Pair data mismatch")
    dest = OUTPUT / "nlft_data" / args.operation
    if dest.exists(): raise FileExistsError(dest)
    adapter = OUTPUT / "adapters" / args.operation / "sft"
    if json.loads((adapter / "result.json").read_text(encoding="utf8"))["status"] != "complete": raise ValueError("Incomplete generator")
    rows = [json.loads(line) for line in pairs.open(encoding="utf8")]
    rows = [r for r in rows if r["prompt_tokens"] <= 430 and r["target_tokens"] <= 180]
    rows.sort(key=lambda r: hashlib.sha256(("nlft-scale|" + r["sample_id"]).encode()).hexdigest())
    rows = rows[:MAX_EXAMPLES]
    if len(rows) < MAX_EXAMPLES: raise ValueError(f"Only {len(rows)} eligible NLFT prompts")
    seed = cfg["seed"] + SEED_OFFSET
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model = PeftModel.from_pretrained(base, adapter / "adapter", is_trainable=False).eval()
    candidates = []
    for start in range(0, len(rows), 8):
        batch_rows = rows[start:start + 8]
        chats = [tok.apply_chat_template([{"role": "user", "content": r["instruction"]}], tokenize=False,
                 add_generation_prompt=True, enable_thinking=False) for r in batch_rows]
        batch = tok(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            outputs = model.generate(**batch, do_sample=True, temperature=0.8, top_p=0.95, top_k=0,
                max_new_tokens=MAX_GENERATED, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        tail = outputs[:, batch["input_ids"].shape[1]:]
        for row, text, ids in zip(batch_rows, tok.batch_decode(tail, skip_special_tokens=True), tail, strict=True):
            text = text.strip(); checked = evaluation.score(row, text); correct = bool(checked["proxy_success"])
            critique = None if correct else feedback(row, text)
            record = {"case_id": row["sample_id"], "candidate": "sampled_sft", "instruction": row["instruction"],
                      "output": text, "standard_answer": row["target"], "correct": correct, "judgment": critique,
                      "task_kind": row["task_kind"], "sample_id": row["sample_id"], "source": row["source"],
                      "assessment_source": "versioned_program_checker_against_source_reference_or_input_rule",
                      "feedback_source": "program_template", "human_review_status": "pending",
                      "output_tokens": int((ids != tok.pad_token_id).sum()), "score": checked}
            # The exact answer is allowed in the standard condition, not in a critique.
            if critique and row["target"].casefold() in critique.casefold():
                record["judgment"] = "The proposed response fails the applicable task contract or source reference."
            nlft.make_triplet(tok, record, cfg)
            candidates.append(record)
        if (start + len(batch_rows)) % 128 == 0: print("SCALE_NLFT_GENERATED", args.operation, start + len(batch_rows), flush=True)
    dest.mkdir(parents=True)
    data = dest / "examples.jsonl"
    with data.open("x", encoding="utf8", newline="\n") as f:
        for row in candidates: f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    stats = collections.Counter((r["task_kind"], str(r["correct"])) for r in candidates)
    result = {"status": "complete", "operation": args.operation, "rows": len(candidates), "seed": seed,
        "generator_adapter_result_sha256": common.digest(adapter / "result.json"), "source_pairs_sha256": common.digest(pairs),
        "script_sha256": common.digest(Path(__file__)), "examples_sha256": common.digest(data),
        "correct": sum(r["correct"] for r in candidates), "by_task_and_correct": {"/".join(k): v for k, v in stats.items()},
        "limitations": ["Feedback is templated program feedback, not a human or LLM judge.",
                        "Source labels remain unreviewed; a finite verifier is an imperfect proxy for correctness.",
                        "Exact answer-string checks cannot exclude indirect feedback leakage.",
                        "Candidate generator is the full-data SFT adapter; feedback generation cost is additional."]}
    (dest / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_NLFT_DATA_COMPLETE", args.operation, json.dumps(result), flush=True)


if __name__ == "__main__": main()

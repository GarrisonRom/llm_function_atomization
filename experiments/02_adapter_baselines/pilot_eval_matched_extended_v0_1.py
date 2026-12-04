#!/usr/bin/env python3
"""Compare pilot adapters using the existing 384-token validation protocol."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import pilot_eval_extended_v0_1 as evaluation

PILOT = ROOT / "outputs/experiments/pilot_four_operations_v0_1"
FEEDBACK = ROOT / "outputs/experiments/pilot_ai_feedback_v0_1"
DEST = FEEDBACK / "evaluation_extended/choose"
METHODS = ("sft_matched_nlft_v1", "nlft_ai_critiques_v2", "reinforce_ai_reward_v2")


def main():
    paths = [DEST / (name + suffix) for name in METHODS for suffix in ("", "_skill")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Refusing to overwrite an existing evaluation")
    cfg = json.loads(evaluation.CONFIG.read_text(encoding="utf8"))
    manifest = json.loads((PILOT / "data/manifest.json").read_text(encoding="utf8"))
    source = PILOT / "data/choose_candidate_validation.jsonl"
    if (manifest["config_sha256"] != evaluation.digest(evaluation.CONFIG)
            or manifest["files"][source.name]["sha256"] != evaluation.digest(source)):
        raise ValueError("Validation data or configuration hash mismatch")
    for name in METHODS:
        result = FEEDBACK / "adapters" / name / "result.json"
        if json.loads(result.read_text(encoding="utf8"))["status"] != "complete":
            raise ValueError(f"Incomplete adapter: {name}")
    cfg = copy.deepcopy(cfg)
    cfg["max_new_tokens"]["choose"] = 384
    rows = [json.loads(line) for line in source.open(encoding="utf8")]
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    for name in METHODS:
        model = PeftModel.from_pretrained(base, FEEDBACK / "adapters" / name / "adapter", is_trainable=False).eval()
        for condition, suffix in (("sft", ""), ("sft_skill", "_skill")):
            evaluation.do_condition(model, tok, rows, "choose", condition, cfg, DEST / (name + suffix))
        base = model.unload().eval()
    run = {"status": "complete", "source_sha256": evaluation.digest(source),
           "config_sha256": evaluation.digest(evaluation.CONFIG), "script_sha256": evaluation.digest(Path(__file__)),
           "methods": METHODS, "max_new_tokens": 384, "split": "candidate_validation",
           "notes": ["Directory names identify the actual adapters; condition sft means standard prompt, sft_skill means retry workflow.",
                     "Same evaluator and token limit as pilot_four_operations_v0_1/evaluation_extended/choose.",
                     "Previously examined validation set; this is not final testing."]}
    (DEST / "matched_run_manifest_v0_1.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf8")
    print("MATCHED_EXTENDED_EVALUATION_COMPLETE", json.dumps(run), flush=True)


if __name__ == "__main__":
    main()

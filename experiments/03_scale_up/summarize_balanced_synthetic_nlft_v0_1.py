#!/usr/bin/env python3
"""Summarize the post-hoc synthetic NLFT comparison on development data."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = root / "outputs/experiments/balanced_synthetic_nlft_v0_1"
destination = out / "summary_candidate_validation_v0_1.json"
if destination.exists():
    raise FileExistsError(destination)
result = {"status": "complete", "split": "candidate_validation", "post_hoc": True,
          "protocol_sha256": hashlib.sha256((root / "experiments/03_scale_up/balanced_synthetic_nlft_protocol_v0_1.json").read_bytes()).hexdigest(),
          "limitations": ["Development-only analysis; the existing project final test is not used for this addendum.",
                          "1024 unique cases form 2048 reference/synthetic-negative response records per operation.",
                          "Program templates and synthetic negatives are not human or natural model feedback.",
                          "Training information and compute are unequal; data-build elapsed time was not recorded.",
                          "Judge rationale semantics are not scored by the automatic checker."],
          "operations": {}}
for operation in ("produce", "judge", "choose", "change"):
    result["operations"][operation] = {}
    for method in ("nlft_matched_sft", "nlft_auto"):
        train_path = out / "adapters" / operation / method / "result.json"
        metric_path = out / "evaluation" / operation / method / "metrics.json"
        train = json.loads(train_path.read_text(encoding="utf8"))
        metrics = json.loads(metric_path.read_text(encoding="utf8"))
        if train["status"] != "complete" or metrics["status"] != "complete":
            raise ValueError(f"Incomplete result: {operation}/{method}")
        result["operations"][operation][method] = {
            "groups": metrics["groups"], "train_examples": train["examples"],
            "train_seconds_excluding_loading_and_save": train["training_seconds_excluding_loading_and_save"],
            "nonpadding_training_tokens_approx": train["nonpadding_input_tokens_approx"],
            "eval_generations": metrics["model_generations"], "eval_input_tokens": metrics["input_tokens"],
            "eval_output_tokens": metrics["output_tokens"], "eval_wall_seconds_batched": metrics["wall_seconds_batched"],
            "train_result_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "metrics_sha256": hashlib.sha256(metric_path.read_bytes()).hexdigest()}
destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("BALANCED_NLFT_SUMMARY_COMPLETE", destination, flush=True)

#!/usr/bin/env python3
"""Summarize the author-style Qwen objective against earlier dev controls."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/experiments/nlft_upstream_objective_qwen_v0_1"
BALANCED = ROOT / "outputs/experiments/balanced_synthetic_nlft_v0_1"
PROTOCOL = ROOT / "experiments/03_scale_up/nlft_upstream_objective_protocol_v0_1.json"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    destination = OUT / "summary_candidate_validation_v0_1.json"
    if destination.exists():
        raise FileExistsError(destination)
    result = {"status": "complete", "split": "candidate_validation", "post_hoc": True,
              "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
              "limitations": ["Author-style objective on Qwen and local templates is not a full LLaMA reproduction.",
                              "Synthetic negative candidates, one seed and reused development set limit generalization.",
                              "Automatic labels do not verify natural-language rationale semantics.",
                              "Training information and compute differ between SFT and NLFT."], "operations": {}}
    for op in ("produce", "judge", "choose", "change"):
        result["operations"][op] = {}
        comparisons = (("author_style_objective_qwen", OUT, "nlft_auto"),
                       ("earlier_qwen_port", BALANCED, "nlft_auto"),
                       ("matched_sft", BALANCED, "nlft_matched_sft"))
        for label, root, method in comparisons:
            train = load(root / "adapters" / op / method / "result.json")
            metrics = load(root / "evaluation" / op / method / "metrics.json")
            if train["status"] != "complete" or metrics["status"] != "complete":
                raise ValueError(f"Incomplete comparison: {op}/{label}")
            result["operations"][op][label] = {"groups": metrics["groups"],
                "training_seconds_excluding_loading_and_save": train["training_seconds_excluding_loading_and_save"],
                "nonpadding_input_tokens_approx": train["nonpadding_input_tokens_approx"],
                "eval_input_tokens": metrics["input_tokens"], "eval_output_tokens": metrics["output_tokens"],
                "eval_wall_seconds_batched": metrics["wall_seconds_batched"]}
    with destination.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("NLFT_UPSTREAM_SUMMARY_COMPLETE", destination, flush=True)


if __name__ == "__main__":
    main()

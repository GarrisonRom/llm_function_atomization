#!/usr/bin/env python3
"""Train or evaluate one author-style NLFT loss on isolated Qwen artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/nlft_upstream_objective_qwen_v0_1"
CONFIG = ROOT / "configs/training/nlft_author_style_qwen_v0_1.json"
PROTOCOL = HERE / "nlft_upstream_objective_protocol_v0_1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("train", "evaluate"))
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    args = parser.parse_args()
    adaptation = json.loads(CONFIG.read_text(encoding="utf8"))
    base_config = ROOT / adaptation["base_training_config"]
    if sha(base_config) != adaptation["base_training_config_sha256"]:
        raise ValueError("SHA-pinned base training config changed; build a new NLFT profile instead")
    if adaptation["output_experiment"] != str(OUTPUT.relative_to(ROOT)).replace("\\", "/"):
        raise ValueError("NLFT output directory differs from the adaptation profile")
    if adaptation["data_experiment"] != "outputs/experiments/balanced_synthetic_nlft_v0_1":
        raise ValueError("NLFT data source differs from the frozen balanced development data")
    if adaptation["upstream"]["loss_methods"] != [
        "correct_loss", "unlikelihood", "token_cluster", "measure_hidden_state_distance"
    ]:
        raise ValueError("Adaptation profile does not describe the pinned author loss methods")
    if adaptation["pinned_objective_constants"] != {
        "correct_probability_threshold": 0.95,
        "hidden_state_cluster_distance": 0.4,
        "loss_multiplier": 10.0,
        "probability_clamping": False,
    }:
        raise ValueError("Pinned objective constants differ from the extracted author methods")
    if adaptation["training"]["optimizer"] != "AdamW":
        raise ValueError("The current Qwen NLFT trainer implements AdamW only")
    if adaptation["upstream"]["unlikelihood_threshold"] != 1.5:
        raise ValueError("The pinned author wrapper is configured for the upstream threshold 1.5")
    import nlft_upstream_objective_qwen_v0_1 as objective
    import eval_scale_v0_1 as evaluation
    evaluation.CONFIG = base_config
    evaluation.OUTPUT = OUTPUT
    if args.job == "train":
        import train_balanced_synthetic_nlft_v0_1 as module
        base_cfg = json.loads(base_config.read_text(encoding="utf8"))
        for key, base_key in (("r", "lora_r"), ("alpha", "lora_alpha"), ("dropout", "lora_dropout")):
            if adaptation["lora"][key] != base_cfg[base_key]:
                raise ValueError(f"NLFT LoRA {key} must match the pinned base config for this comparison")
        module.OUTPUT = OUTPUT
        module.CONFIG = base_config
        module.ADAPTATION_CONFIG = adaptation
        module.ADAPTATION_CONFIG_PATH = CONFIG
        module.nlft.loss_for_batch = objective.loss_for_batch
        original_clip = module.torch.nn.utils.clip_grad_norm_

        def checked_clip(parameters, max_norm, *positional, **keywords):
            keywords["error_if_nonfinite"] = True
            return original_clip(parameters, max_norm, *positional, **keywords)

        module.torch.nn.utils.clip_grad_norm_ = checked_clip
        arguments = ["--operation", args.operation, "--method", "nlft_auto"]
    else:
        import eval_scale_pairs_v0_1 as module
        arguments = ["--operation", args.operation, "--methods", "nlft_auto"]
    info = {"status": "complete", "job": args.job, "operation": args.operation,
            "protocol_sha256": sha(PROTOCOL), "config_sha256": sha(CONFIG),
            "base_training_config_sha256": sha(base_config),
            "wrapper_sha256": sha(Path(__file__)), "implementation_sha256": sha(Path(module.__file__)),
            "author_objective_wrapper_sha256": sha(Path(objective.__file__)),
            "pinned_author_source_sha256": sha(objective.OFFICIAL),
            "scope": "Author-style objective on Qwen; not an unchanged LLaMA implementation."}
    metadata = OUTPUT / "job_metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    marker = metadata / f"{args.operation}_{args.job}.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf8")) != info:
            raise ValueError(f"Existing job provenance differs: {marker}")
    else:
        with marker.open("x", encoding="utf8", newline="\n") as handle:
            json.dump(info, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print("NLFT_UPSTREAM_JOB", json.dumps(info), flush=True)
    sys.argv = [module.__file__, *arguments]
    module.main()


if __name__ == "__main__":
    main()

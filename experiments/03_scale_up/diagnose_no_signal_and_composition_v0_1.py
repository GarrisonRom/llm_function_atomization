#!/usr/bin/env python3
"""Record no-signal RL and paired Skill-composition development diagnostics."""
import collections
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file
import torch

out = Path("outputs/experiments/scale_four_operations_v0_1")
dest = out / "no_signal_composition_diagnostic_v0_1.json"
if dest.exists():
    raise FileExistsError(dest)
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
paths = {name: out / "adapters/change" / name / "adapter/adapter_model.safetensors" for name in ("sft", "rule_rl")}
models = {name: load_file(path, device="cpu") for name, path in paths.items()}
if set(models["sft"]) != set(models["rule_rl"]):
    raise ValueError("Adapter tensor names differ")
unequal = [key for key in models["sft"] if not torch.equal(models["sft"][key], models["rule_rl"][key])]
training = json.loads((out / "adapters/change/rule_rl/result.json").read_text(encoding="utf8"))
folder = out / "skill_composition"
records = {}
for condition in ("direct", "combined"):
    path = folder / f"{condition}_predictions.jsonl"
    records[condition] = {row["sample_id"]: row for row in (json.loads(line) for line in path.open(encoding="utf8"))}
if set(records["direct"]) != set(records["combined"]):
    raise ValueError("Composition sample IDs differ")
paired = collections.Counter((records["direct"][key]["status"], records["combined"][key]["status"])
                             for key in records["direct"])
result = {"status": "complete", "split": "candidate_validation",
          "change_rl": {"reward_groups": training["reward_groups"],
                        "groups_with_reward_variation": training["groups_with_reward_variation"],
                        "adapter_tensor_count": len(models["sft"]), "unequal_tensor_count": len(unequal),
                        "adapter_tensors_exactly_equal": not unequal,
                        "weight_file_sha256": {name: sha(path) for name, path in paths.items()}},
          "composition": {"sample_ids": len(records["direct"]),
                          "direct_verified_combined_verified": paired[("verified", "verified")],
                          "direct_verified_combined_needs_review": paired[("verified", "needs_review")],
                          "direct_needs_review_combined_verified": paired[("needs_review", "verified")],
                          "direct_needs_review_combined_needs_review": paired[("needs_review", "needs_review")],
                          "direct_predictions_sha256": sha(folder / "direct_predictions.jsonl"),
                          "combined_predictions_sha256": sha(folder / "combined_predictions.jsonl")},
          "limitations": ["Zero reward variation here implies no gradient signal for this group-normalized training run, not for other reward designs.",
                          "Composition checks a narrow synthetic table task using an input-derived rule; rationale semantics are not checked.",
                          "Validation outputs and source references are not independently human reviewed."]}
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("NO_SIGNAL_COMPOSITION_DIAGNOSTIC", json.dumps(result, ensure_ascii=False), flush=True)

#!/usr/bin/env python3
"""Compare the training objective wrapper to pinned methods on CPU tensors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import audit_nlft_objective_tensors_v0_1 as audit
import nlft_upstream_objective_qwen_v0_1 as wrapper
import torch

DEST = audit.ROOT / "outputs/experiments/nlft_upstream_objective_qwen_v0_1/tensor_wrapper_audit_v0_1.json"


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(1)
    audit.port.loss_for_batch = wrapper.loss_for_batch
    cases = [audit.make_case("correct_equal_logits", True, True, True, False),
             audit.make_case("correct_different_logits", True, True, False, False),
             audit.make_case("incorrect_equal_prefix", False, True, False, True),
             audit.make_case("incorrect_unequal_prefix", False, False, False, True)]
    passed = all(item["absolute_total_difference"] < 1e-5 and
                 item["max_absolute_logit_gradient_difference"] < 1e-5 for item in cases)
    result = {"status": "complete", "passed": passed,
              "scope": "Synthetic CPU logits/hidden states, batch size 1; not end-to-end Qwen parameter gradients.",
              "wrapper_sha256": hashlib.sha256(Path(wrapper.__file__).read_bytes()).hexdigest(),
              "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "cases": cases}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("NLFT_UPSTREAM_WRAPPER_AUDIT", json.dumps(result, ensure_ascii=False), flush=True)
    if not passed:
        raise ValueError("Author-style wrapper did not match the pinned objective on diagnostic tensors")


if __name__ == "__main__":
    main()

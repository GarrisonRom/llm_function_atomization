#!/usr/bin/env python3
"""Compare pinned NLFT objective components on small, artificial CPU tensors.

This is an implementation diagnostic, not an end-to-end model equivalence test.
The original methods are extracted from the pinned source without importing its
hard-coded model paths or changing the running training code.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/02_adapter_baselines"))
import pilot_nlft_train_v0_2 as port

OFFICIAL = ROOT / "related_work/sources/nlft_official_ef88576a/modeling_llama_unlikelihood_dynamic_correct.py"
DEST = ROOT / "outputs/experiments/scale_four_operations_v0_1/nlft_objective_tensor_audit_v0_1.json"
METHODS = {"measure_hidden_state_distance", "correct_loss", "token_cluster", "unlikelihood"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_components():
    tree = ast.parse(OFFICIAL.read_text(encoding="utf8"), filename=str(OFFICIAL))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NLFTLlamaForCausalLM")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    if {node.name for node in methods} != METHODS:
        raise ValueError("Pinned official methods differ from the expected names")
    body = ast.ClassDef(name="OfficialComponents", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[body], type_ignores=[]))
    scope = {"torch": torch, "F": F}
    exec(compile(module, str(OFFICIAL), "exec"), scope)
    instance = scope["OfficialComponents"]()
    instance.threshold = port.THRESHOLD
    return instance


def make_case(name, correct, same_prefix, same_base_wrap, high_unlike):
    torch.manual_seed(8501)
    length, vocabulary, response = 12, 17, [2, 7, 3, 11]
    offsets = {"wrap": 3 if same_prefix else 5, "base": 3, "correct": 7}
    logits = torch.randn(3, length, vocabulary, dtype=torch.float32)
    if same_base_wrap:
        logits[1] = logits[0].clone()
    if high_unlike:
        for i, token in enumerate(response):
            logits[0, offsets["wrap"] + i - 1, token] = 5.0
            logits[1, offsets["base"] + i - 1, token] = -4.0
            logits[2, offsets["correct"] + i - 1, token] = -4.0
    logits.requires_grad_(True)
    hidden = torch.randn(3, length, 6)
    batch = {}
    for key, start in offsets.items():
        labels = [-100] * length
        labels[start:start + len(response)] = response
        batch[key] = {"input_ids": torch.zeros((1, length), dtype=torch.long),
                      "attention_mask": torch.ones((1, length), dtype=torch.long),
                      "labels": torch.tensor([labels], dtype=torch.long)}
    model = lambda **kwargs: SimpleNamespace(logits=logits, hidden_states=(hidden,))
    local_loss, local_parts = port.loss_for_batch(model, batch, [{"correct": correct}])
    probs = torch.softmax(logits.float(), dim=-1)
    reference = official_components()
    nll = F.nll_loss(torch.log(probs[0:1, :-1, :]).reshape(-1, vocabulary),
                     batch["base"]["labels"][:, 1:].reshape(-1))
    if correct:
        branch = reference.correct_loss(probs[0:1], probs[2:3], batch["base"]["labels"],
                                        batch["correct"]["labels"], hidden[1:2])
    else:
        branch = reference.unlikelihood(probs[1:2], probs[0:1], probs[2:3], batch["base"]["labels"],
                                        batch["wrap"]["labels"], batch["correct"]["labels"], hidden[1:2])
    official_loss = 10 * (nll + branch)
    local_grad = torch.autograd.grad(local_loss, logits, retain_graph=True)[0]
    official_grad = torch.autograd.grad(official_loss, logits)[0]
    return {"case": name, "polarity": "correct" if correct else "incorrect",
            "prefix_offsets": offsets, "identical_wrap_and_base_logits": same_base_wrap,
            "high_unlikelihood_token_probabilities": high_unlike,
            "local_nll": local_parts["nll"], "official_nll": float(nll.detach()),
            "local_branch_loss": local_parts["branch"], "official_branch_loss": float(branch.detach()),
            "local_total_loss": float(local_loss.detach()), "official_total_loss": float(official_loss.detach()),
            "absolute_total_difference": float((local_loss - official_loss).detach().abs()),
            "max_absolute_logit_gradient_difference": float((local_grad - official_grad).abs().max())}


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    torch.set_num_threads(1)
    cases = [make_case("correct_equal_logits", True, True, True, False),
             make_case("correct_different_logits", True, True, False, False),
             make_case("incorrect_equal_prefix", False, True, False, True),
             make_case("incorrect_unequal_prefix", False, False, False, True)]
    result = {"status": "complete", "scope": "CPU synthetic logits and hidden states, batch size 1",
              "official_source_sha256": sha(OFFICIAL), "port_source_sha256": sha(Path(port.__file__)),
              "script_sha256": sha(Path(__file__)), "cases": cases,
              "observations": ["Official forward uses base labels with wrap logits for its NLL; the port uses wrap labels with wrap logits.",
                               "For correct responses, official correct_loss reads the wrap logits, while the port reads base logits. Those prompts have identical content in the port, but train-time dropout can make the logits differ.",
                               "The artificial logits are not a Qwen forward pass and do not establish end-to-end equivalence, data quality, or model performance."]}
    with DEST.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("NLFT_OBJECTIVE_TENSOR_AUDIT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

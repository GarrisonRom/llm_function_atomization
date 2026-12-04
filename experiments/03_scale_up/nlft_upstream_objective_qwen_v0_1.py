#!/usr/bin/env python3
"""Author-style NLFT objective on Qwen; micro-batch size must be one."""
from __future__ import annotations

import ast
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / "related_work/sources/nlft_official_ef88576a/modeling_llama_unlikelihood_dynamic_correct.py"
METHODS = {"measure_hidden_state_distance", "correct_loss", "token_cluster", "unlikelihood"}


def official_components():
    tree = ast.parse(OFFICIAL.read_text(encoding="utf8"), filename=str(OFFICIAL))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NLFTLlamaForCausalLM")
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in METHODS]
    if {node.name for node in methods} != METHODS:
        raise ValueError("Pinned author objective methods do not match expected names")
    definition = ast.ClassDef(name="OfficialComponents", bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[definition], type_ignores=[]))
    scope = {"torch": torch, "F": F}
    exec(compile(module, str(OFFICIAL), "exec"), scope)
    result = scope["OfficialComponents"]()
    result.threshold = 1.5
    return result


COMPONENTS = official_components()


def loss_for_batch(model, batch, items):
    if len(items) != 1:
        raise ValueError("The author-style comparison requires micro-batch size 1")
    ordered = [batch[name] for name in ("wrap", "base", "correct")]
    ids = torch.cat([part["input_ids"] for part in ordered], dim=0)
    masks = torch.cat([part["attention_mask"] for part in ordered], dim=0)
    output = model(input_ids=ids, attention_mask=masks, output_hidden_states=True, use_cache=False)
    probabilities = torch.softmax(output.logits.float(), dim=-1)
    wrap, base, standard = probabilities.chunk(3, dim=0)
    hidden_base = output.hidden_states[-1].chunk(3, dim=0)[1]
    labels = batch["base"]["labels"]
    # This intentionally retains the author's base-label / wrap-logit pairing.
    nll = F.nll_loss(torch.log(wrap[:, :-1, :].contiguous()).view(-1, wrap.shape[-1]),
                     labels[:, 1:].contiguous().view(-1))
    if items[0]["correct"]:
        branch = COMPONENTS.correct_loss(wrap, standard, labels, batch["correct"]["labels"], hidden_base)
    else:
        branch = COMPONENTS.unlikelihood(base, wrap, standard, labels, batch["wrap"]["labels"],
                                         batch["correct"]["labels"], hidden_base)
    loss = 10 * (nll + branch)
    return loss, {"nll": float(nll.detach().cpu()), "branch": float(branch.detach().cpu())}

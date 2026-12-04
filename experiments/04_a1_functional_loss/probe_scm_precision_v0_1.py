#!/usr/bin/env python3
"""Probe score precision using identical BF16-derived parameter interventions."""
from __future__ import annotations

import gc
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
from prepare_scm_local_v0_1 import CONFIG, config
from run_scm_local_v0_1 import fingerprint, score_no_grad, score_tensor
from scaled_common_v0_1 import config as scaled_config, load_scaled
from scm_local_core_v0_1 import apply_clipped_sgd, combine, complete_gradients, norm, restore
from train_v0_1 import encode_pair


def load_model(cfg, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / cfg["base_model"], local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa").to("cpu")
    model.config.use_cache = False
    return PeftModel.from_pretrained(model, ROOT / cfg["checkpoint_dir"] / "adapter", is_trainable=True).eval()


def main():
    cfg = config()
    root = ROOT / cfg["output_dir"]
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    if selection["config_sha256"] != sha(CONFIG):
        raise ValueError("Stale frozen selection")
    item = selection["items"]["produce"][0]
    train, _, train_meta = load_scaled(scaled_config(), "candidate_train")
    dev, _, dev_meta = load_scaled(scaled_config(), "candidate_validation")
    if train_meta != selection["train_data"] or dev_meta != selection["probe_data"]:
        raise ValueError("Changed frozen data")
    train_row = next(row for row in train["produce"] if row["pair_id"] == item["train_pair_id"])
    probe_row = next(row for row in dev["produce"] if row["pair_id"] == item["probe_pair_id"])
    destination = root / "precision_probe_v0_1"
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True)
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["selection_seed"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    encoded_train = encode_pair(tokenizer, train_row, cfg)
    encoded_probe = encode_pair(tokenizer, probe_row, cfg)
    start = time.perf_counter()

    model = load_model(cfg, torch.bfloat16)
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    params = [param for _, param in named]
    checkpoint_sha = fingerprint(named)
    originals = [param.detach().clone() for param in params]
    s00, s01, s10, s11 = score_tensor(model, encoded_train)
    targets = encoded_train["targets"]
    sft = -(s00 / len(targets[0]) + s11 / len(targets[1])) / 2
    temp = cfg["temperature"]
    auxiliary = temp * F.softplus(-(s00 + s11 - s01 - s10) / temp)
    sft_grad = complete_gradients(torch.autograd.grad(sft, params, retain_graph=True, allow_unused=True), params)
    aux_grad = complete_gradients(torch.autograd.grad(auxiliary, params, allow_unused=True), params)
    gradients = {"F0": sft_grad, "A1T": combine(sft_grad, aux_grad, cfg["auxiliary_weight"])}
    ratio = cfg["auxiliary_weight"] * norm(aux_grad) / norm(sft_grad)

    def observe(label):
        before = [score_no_grad(model, encoded_probe) for _ in range(2)]
        branches = {}
        for method in ("F0", "A1T"):
            update = apply_clipped_sgd(params, originals, gradients[method], cfg["learning_rate"], cfg["max_grad_norm"])
            branches[method] = {"update": update, "probe_after": score_no_grad(model, encoded_probe)}
            restore(params, originals)
            if fingerprint(named) != checkpoint_sha:
                raise ValueError("Failed to restore common adapter")
        print("A1_SCM_PRECISION_STAGE", label, "seconds", round(time.perf_counter() - start, 3), flush=True)
        return {"before_repeats": before, "branches": branches}

    observations = {"bfloat16_model": observe("bfloat16_complete")}
    del model, named, params, originals, s00, s01, s10, s11, sft, auxiliary, aux_grad, sft_grad
    gc.collect()
    model = load_model(cfg, torch.float32)
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    params = [param for _, param in named]
    originals = [param.detach().clone() for param in params]
    if fingerprint(named) != checkpoint_sha:
        raise ValueError("Adapter checkpoint differs between precision conditions")
    observations["float32_model"] = observe("float32_complete")
    output = {"status": "complete", "selection": item, "selection_sha256": sha(selection_path),
              "script_sha256": sha(Path(__file__)), "checkpoint_adapter_sha256": checkpoint_sha,
              "gradient_source": "BF16 model; identical SFT and A1T gradients applied in both precision conditions",
              "weighted_aux_to_sft_gradient_norm": ratio, "observations": observations,
              "elapsed_seconds": time.perf_counter() - start,
              "limitations": ["One fixed Produce case; precision sensitivity cannot be generalized to the other cases.",
                              "Float32 evaluation of the stored checkpoint does not restore precision absent from the checkpoint weights.",
                              "A precision difference is not evidence of a full-training effect or unique causal mechanism."]}
    with (destination / "result.json").open("x", encoding="utf8") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print("A1_SCM_PRECISION_COMPLETE", json.dumps({"seconds": output["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()

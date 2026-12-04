#!/usr/bin/env python3
"""Run reproducible one-step interventions from one common pilot SFT checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/04_a1_functional_loss"
sys.path.insert(0, str(HERE))
from build_data_v0_1 import sha
from evaluate_v0_1 import assess
from prepare_scm_local_v0_1 import CONFIG, config
from scaled_common_v0_1 import config as scaled_config, load_scaled
from scm_local_core_v0_1 import apply_clipped_sgd, combine, complete_gradients, cosine, norm, restore
from train_v0_1 import encode_pair, sequence_log_probability


def fingerprint(params):
    digest = hashlib.sha256()
    for name, param in params:
        digest.update(name.encode("utf8"))
        digest.update(param.detach().cpu().float().contiguous().numpy().tobytes())
    return digest.hexdigest()


def score_tensor(model, example):
    p, y = example["prompts"], example["targets"]
    return [sequence_log_probability(model, p[0], y[0]), sequence_log_probability(model, p[0], y[1]),
            sequence_log_probability(model, p[1], y[0]), sequence_log_probability(model, p[1], y[1])]


def describe_scores(values, example):
    s00, s01, s10, s11 = [float(x.detach().cpu()) for x in values]
    m0, m1 = s00 - s01, s11 - s10
    delta = m0 + m1
    q = float(torch.sigmoid(torch.tensor(delta, dtype=torch.float64)))
    out = {"scores": [s00, s01, s10, s11], "margins": [m0, m1], "joint_delta": delta,
        "relative_candidate_match_q": q, "both_candidate_rankings_correct": m0 > 0 and m1 > 0,
        "mean_reference_token_nll": (-s00 / len(example["targets"][0]) - s11 / len(example["targets"][1])) / 2}
    if not all(math.isfinite(x) for x in (s00, s01, s10, s11, delta, q, out["mean_reference_token_nll"])):
        raise ValueError("Non-finite candidate score")
    return out


def score_no_grad(model, example):
    with torch.inference_mode():
        return describe_scores(score_tensor(model, example), example)


def generate(model, tokenizer, pair, cfg):
    instructions = [view["instruction"] for view in pair["views"]]
    messages = [[{"role": "user", "content": value}] for value in instructions]
    chats = [tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for message in messages]
    batch = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cpu")
    with torch.inference_mode():
        outputs = model.generate(**batch, do_sample=False, max_new_tokens=cfg["max_new_tokens"],
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
    tails = outputs[:, batch["input_ids"].shape[1]:]
    texts = tokenizer.batch_decode(tails, skip_special_tokens=True)
    results = []
    for index, text in enumerate(texts):
        tokens = tails[index].tolist()
        n = tokens.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in tokens else len(tokens)
        answer = text.strip()
        results.append({"text": answer, "input_tokens": int(batch["attention_mask"][index].sum()),
            "output_tokens": n, "hit_generation_limit": tokenizer.eos_token_id not in tokens,
            "assessment": assess(pair, index, answer)})
    return results


def measured_gradients(model, example, params, cfg):
    s00, s01, s10, s11 = values = score_tensor(model, example)
    y = example["targets"]
    sft = -(s00 / len(y[0]) + s11 / len(y[1])) / 2
    joint = F.softplus(-(s00 + s11 - s01 - s10))
    local = (F.softplus(s01 - s00) + F.softplus(s10 - s11)) / 2
    temperature = cfg["temperature"]
    joint_t = temperature * F.softplus(-(s00 + s11 - s01 - s10) / temperature)
    objectives = {"F0": sft, "A1_aux": joint, "F1_aux": local, "A1T_aux": joint_t}
    gradients = {}
    for index, (name, loss) in enumerate(objectives.items()):
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite {name} loss")
        gradients[name] = complete_gradients(torch.autograd.grad(loss, params,
            retain_graph=index < len(objectives) - 1, allow_unused=True), params)
    direct = gradients["F0"]
    branch_grads = {"F0": direct}
    diagnostic = {"sft_gradient_norm": norm(direct), "auxiliary": {}}
    for method in ("A1", "F1", "A1T"):
        aux = gradients[method + "_aux"]
        weight = cfg["auxiliary_weight"]
        branch_grads[method] = combine(direct, aux, weight)
        scaled = [weight * item for item in aux]
        diagnostic["auxiliary"][method] = {"unweighted_loss": float(objectives[method + "_aux"].detach().cpu()),
            "weighted_gradient_norm": norm(scaled), "cosine_with_sft": cosine(direct, scaled),
            "weighted_aux_to_sft_ratio": norm(scaled) / norm(direct) if norm(direct) > 1e-12 else None}
    return branch_grads, diagnostic, describe_scores(values, example)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("micro", "main"))
    args = parser.parse_args()
    cfg = config()
    out = ROOT / cfg["output_dir"]
    selection_path = out / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf8"))
    if selection.get("status") != "complete" or selection.get("config_sha256") != sha(CONFIG):
        raise ValueError("Missing or stale frozen selection")
    scfg = scaled_config()
    train, _, train_metadata = load_scaled(scfg, "candidate_train")
    probe, _, probe_metadata = load_scaled(scfg, "candidate_validation")
    if (selection["train_data"] != train_metadata or selection["probe_data"] != probe_metadata
            or selection["scaled_config_sha256"] != sha(ROOT / cfg["scaled_experiment_config"])):
        raise ValueError("Data or configuration changed after selection")
    checkpoint = ROOT / cfg["checkpoint_dir"]
    if (selection["checkpoint_result_sha256"] != sha(checkpoint / "result.json") or
            any(sha(checkpoint / "adapter" / name) != value for name, value in selection["checkpoint_adapter_sha256"].items())):
        raise ValueError("Common SFT checkpoint changed")
    train_by_id = {row["pair_id"]: row for rows in train.values() for row in rows}
    probe_by_id = {row["pair_id"]: row for rows in probe.values() for row in rows}
    limit = cfg["micro_pairs_per_operation"] if args.mode == "micro" else cfg["pairs_per_operation"]
    jobs = [(op, item) for op in cfg["operations"] for item in selection["items"][op][:limit]]
    if len(jobs) != len(cfg["operations"]) * limit:
        raise ValueError("Frozen selection does not satisfy the requested count")
    for op, item in jobs:
        a, b = train_by_id[item["train_pair_id"]], probe_by_id[item["probe_pair_id"]]
        if a["operation"] != op or b["operation"] != op or set(a["source_group_keys"]) & set(b["source_group_keys"]):
            raise ValueError("Operation mismatch or known source overlap")
    destination = out / args.mode
    if destination.exists():
        raise FileExistsError(f"Preserving existing results: {destination}")
    random.seed(cfg["selection_seed"])
    torch.manual_seed(cfg["selection_seed"])
    torch.set_num_threads(cfg["cpu_threads"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cpu")
    model.config.use_cache = False
    model = PeftModel.from_pretrained(model, checkpoint / "adapter", is_trainable=True).eval()
    named = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not named or any("lora_" not in name for name, _ in named):
        raise ValueError("Unexpected trainable parameters")
    params = [param for _, param in named]
    original = [param.detach().clone() for param in params]
    initial_sha = fingerprint(named)
    destination.mkdir(parents=True)
    path = destination / "interventions.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for index, (operation, item) in enumerate(jobs):
            train_row, probe_row = train_by_id[item["train_pair_id"]], probe_by_id[item["probe_pair_id"]]
            encoded_train = encode_pair(tokenizer, train_row, cfg)
            encoded_probe = encode_pair(tokenizer, probe_row, cfg)
            if fingerprint(named) != initial_sha:
                raise RuntimeError("Common checkpoint was not restored")
            branch_gradients, gradient_diagnostic, train_before = measured_gradients(model, encoded_train, params, cfg)
            probe_before = score_no_grad(model, encoded_probe)
            generate_this = bool(item["generate_outputs"]) and (args.mode == "main" or operation == "choose")
            generation = {"NO_UPDATE": generate(model, tokenizer, probe_row, cfg)} if generate_this else None
            order = list(cfg["branches"])
            order_seed = int(hashlib.sha256(f"{cfg['selection_seed']}|branch-order|{item['train_pair_id']}".encode()).hexdigest()[:16], 16)
            random.Random(order_seed).shuffle(order)
            branches = {}
            for name in order:
                update = apply_clipped_sgd(params, original, branch_gradients[name], cfg["learning_rate"], cfg["max_grad_norm"])
                branch = {"update": update, "train_after": score_no_grad(model, encoded_train),
                          "probe_after": score_no_grad(model, encoded_probe)}
                if generate_this:
                    branch["generated"] = generate(model, tokenizer, probe_row, cfg)
                branches[name] = branch
                restore(params, original)
                if fingerprint(named) != initial_sha:
                    raise RuntimeError("Checkpoint restoration failed")
            record = {"index": index, "operation": operation, "selection": item,
                "train_language": train_row["language"], "probe_language": probe_row["language"],
                "train_variant": train_row["variant"], "probe_variant": probe_row["variant"],
                "train_before": train_before, "probe_before": probe_before, "gradient_diagnostic": gradient_diagnostic,
                "branch_order": order, "branches": branches, "probe_views": probe_row["views"] if generate_this else None,
                "no_update_generated": generation["NO_UPDATE"] if generation else None,
                "elapsed_seconds": round(time.perf_counter() - start, 3)}
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            handle.flush()
            print("A1_SCM_PAIR", args.mode, json.dumps({"done": index + 1, "total": len(jobs),
                "operation": operation, "elapsed_seconds": record["elapsed_seconds"], "generated": generate_this}), flush=True)
    result = {"status": "complete", "mode": args.mode, "pairs": len(jobs), "pairs_per_operation": limit,
        "optimizer": "fresh one-step clipped SGD without momentum; pilot AdamW state unavailable",
        "checkpoint_param_sha256": initial_sha, "trainable_parameters": sum(p.numel() for p in params),
        "config_sha256": sha(CONFIG), "selection_sha256": sha(selection_path),
        "intervention_records_sha256": sha(path), "script_sha256": sha(Path(__file__)),
        "cpu_threads": torch.get_num_threads(), "dtype": "bfloat16 base; adapter dtype from PEFT",
        "torch": torch.__version__, "elapsed_seconds_including_model_load": time.perf_counter() - start,
        "limitations": cfg["limitations"] + (["Micro pairs are a subset of main and cannot be treated as independent results."]
                                                 if args.mode == "micro" else [])}
    with (destination / "result.json").open("x", encoding="utf8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print("A1_SCM_RUN_COMPLETE", json.dumps({"mode": args.mode, "pairs": len(jobs),
        "seconds": result["elapsed_seconds_including_model_load"]}), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Exploratory free generation and candidate-probability evaluation for A1."""
from __future__ import annotations

import argparse
import collections
import copy
import json
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
sys.path.insert(0, str(ROOT / "experiments/03_scale_up"))
sys.path.insert(0, str(ROOT / "scripts"))
from build_data_v0_1 import sha
from audit_data_v0_1 import parse_input
from train_v0_1 import ADDENDUM, CONFIG, encode_pair, load_pairs, sequence_log_probability
import eval_scale_v0_1 as project_eval
import safe_code_verifier_v0_10 as code_verifier

PAIR_GUIDANCE = {
    "produce": "Locate the requested candidate and field, copy its value, then cite the table.",
    "judge": "Compare the claim with the actual field value, then explain the verdict using both values.",
    "choose": "Check all three constraints for every candidate, then choose the lowest-cost eligible one and explain.",
    "change": "Follow the precise requested change, preserve the rest, and check the public examples or exact replacement.",
}


def generated_code(text):
    match = re.fullmatch(r"\s*```(?:python)?\s*\n(.*?)```\s*", text, re.I | re.S)
    return (match.group(1) if match else text).strip()


def assess(pair, index, text):
    contract = pair["contract"]
    operation = pair["operation"]
    actual = text.strip()
    target = pair["views"][index]["target"].strip()
    result = {"answer_correct": False, "evidence_mention_proxy": None, "exact_reference": actual == target}
    if operation == "produce":
        match = re.search(r"(?im)^\s*Answer\s*:\s*(-?\d+)\s*$", actual)
        value = contract["values"][index]
        result["answer_correct"] = bool(match and int(match.group(1)) == value)
        evidence = actual.split("\n", 1)[1] if "\n" in actual else ""
        result["evidence_mention_proxy"] = all(x.casefold() in evidence.casefold()
            for x in (contract["candidate"], contract["field"], str(value)))
    elif operation == "judge":
        match = re.search(r"(?im)^\s*Verdict\s*:\s*(SUPPORTED|CONTRADICTED)\s*$", actual)
        expected = "SUPPORTED" if index == 0 else "CONTRADICTED"
        result["answer_correct"] = bool(match and match.group(1).upper() == expected)
        evidence = actual.split("\n", 1)[1] if "\n" in actual else ""
        result["evidence_mention_proxy"] = all(x.casefold() in evidence.casefold()
            for x in (contract["candidate"], contract["field"], str(contract["values"][index])))
    elif operation == "choose":
        match = re.search(r"(?im)^\s*Selected\s*:\s*([A-Z])\s*$", actual)
        expected = contract["selected"][index]
        result["answer_correct"] = bool(match and match.group(1).upper() == expected)
        evidence = actual.split("\n", 1)[1] if "\n" in actual else ""
        case = contract["case"]
        chosen = next(c for c in case["candidates"] if c["id"] == expected)
        result["evidence_mention_proxy"] = all(str(chosen[f]).casefold() in evidence.casefold()
            for f in case["fields"].values())
    elif contract["kind"] == "python_affine":
        try:
            checks = contract["checks"][index]
            result["public_pass"] = bool(code_verifier.verify(generated_code(actual), checks[:3])["all_passed"])
            result["hidden_pass"] = bool(code_verifier.verify(generated_code(actual), checks[3:])["all_passed"])
            result["answer_correct"] = result["public_pass"] and result["hidden_pass"]
        except (ValueError, TypeError, KeyError, SyntaxError, OverflowError, ZeroDivisionError):
            result["public_pass"] = result["hidden_pass"] = False
    elif contract["kind"] == "redact":
        result["answer_correct"] = actual == target
    else:
        raise ValueError(f"Unknown contract {contract['kind']}")
    return result


def public_skill_check(operation, instruction, text):
    """Check only the displayed instruction and response, without pair metadata or targets.

    The table checks recompute an answer from the input, so this is a deterministic
    verifier-assisted Skill, not an ordinary prompt-only baseline. Code checking is
    restricted to examples explicitly included in the input.
    """
    parsed = parse_input(operation, {"instruction": instruction})
    actual = text.strip()
    evidence = actual.split("\n", 1)[1] if "\n" in actual else ""
    if operation == "produce":
        match = re.search(r"(?im)^\s*Answer\s*:\s*(-?\d+)\s*$", actual)
        return bool(match and int(match.group(1)) == parsed["value"] and
            all(str(x).casefold() in evidence.casefold()
                for x in (parsed["candidate"], parsed["field"], parsed["value"])))
    if operation == "judge":
        match = re.search(r"(?im)^\s*Verdict\s*:\s*(SUPPORTED|CONTRADICTED)\s*$", actual)
        verdict = "SUPPORTED" if parsed["value"] == parsed["claim"] else "CONTRADICTED"
        return bool(match and match.group(1).upper() == verdict and
            all(str(x).casefold() in evidence.casefold()
                for x in (parsed["candidate"], parsed["field"], parsed["value"])))
    if operation == "choose":
        match = re.search(r"(?im)^\s*Selected\s*:\s*([A-Z])\s*$", actual)
        values = parsed["table"][parsed["candidate"]]
        return bool(match and match.group(1).upper() == parsed["candidate"] and
            all(str(values[field]).casefold() in evidence.casefold()
                for field in (parsed["cost"], parsed["minimum"], parsed["maximum"])))
    if parsed["kind"] == "code":
        public = json.loads(instruction.rsplit("\nPublic examples: ", 1)[1])
        try:
            return bool(code_verifier.verify(generated_code(actual), public)["all_passed"])
        except (ValueError, TypeError, KeyError, SyntaxError, OverflowError, ZeroDivisionError):
            return False
    if parsed["kind"] == "redaction":
        return actual == parsed["passage"].replace(parsed["old"], parsed["marker"], 1)
    raise ValueError(f"Unsupported public Skill input: {operation}")


def generate(model, tokenizer, jobs, cfg):
    outputs = [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: len(str(jobs[i])))
    for start in range(0, len(order), cfg["eval_batch_size"]):
        ids = order[start:start + cfg["eval_batch_size"]]
        messages = [[{"role": "user", "content": jobs[i]}] if isinstance(jobs[i], str) else jobs[i] for i in ids]
        chats = [tokenizer.apply_chat_template(message,
                    tokenize=False, add_generation_prompt=True, enable_thinking=False) for message in messages]
        batch = tokenizer(chats, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            prediction = model.generate(**batch, do_sample=False, max_new_tokens=cfg["eval_max_new_tokens"],
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True)
        tails = prediction[:, batch["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(tails, skip_special_tokens=True)
        for offset, index in enumerate(ids):
            values = tails[offset].tolist()
            tokens = values.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in values else len(values)
            outputs[index] = {"text": texts[offset].strip(), "input_tokens": int(batch["attention_mask"][offset].sum()),
                "output_tokens": tokens, "hit_generation_limit": tokenizer.eos_token_id not in values}
    return outputs


def candidate_diagnostic(model, tokenizer, pair, cfg):
    example = encode_pair(tokenizer, pair, cfg)
    p, y = example["prompts"], example["targets"]
    with torch.inference_mode():
        values = [sequence_log_probability(model, p[0], y[0]), sequence_log_probability(model, p[0], y[1]),
                  sequence_log_probability(model, p[1], y[0]), sequence_log_probability(model, p[1], y[1])]
    s00, s01, s10, s11 = (float(v.cpu()) for v in values)
    delta = s00 + s11 - s01 - s10
    q = float(torch.sigmoid(torch.tensor(delta, dtype=torch.float64)))
    return {"log_probabilities": [s00, s01, s10, s11], "delta": delta, "relative_match_q": q,
            "both_individual_rankings_correct": s00 > s01 and s11 > s10}


def natural_probe(cfg):
    source = ROOT / cfg["source_experiment"]
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    selected = []
    for op in cfg["operations"]:
        path = source / f"{op}_candidate_validation.jsonl"
        if sha(path) != manifest["files"][path.name]["sha256"]:
            raise ValueError(f"Source validation hash mismatch: {path}")
        with path.open(encoding="utf8") as handle:
            rows = [json.loads(line) for line in handle]
        by_kind = collections.defaultdict(list)
        for row in sorted(rows, key=lambda r: sha_text(str(cfg["seed"]) + "|" + r["sample_id"])):
            by_kind[row["task_kind"]].append(row)
        count = 0
        while count < 8 and any(by_kind.values()):
            for kind in sorted(by_kind):
                if by_kind[kind] and count < 8:
                    selected.append(by_kind[kind].pop())
                    count += 1
    return selected


def sha_text(text):
    import hashlib
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=("BASE", "BASE_SKILL", "F0", "F1", "A1", "F1T", "A1T", "A1G"))
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    groups = load_pairs(cfg, "candidate_validation")
    pairs = [row for op in cfg["operations"] for row in groups[op]]
    dest = ROOT / cfg["output_dir"] / "evaluation" / args.method
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(ROOT / cfg["base_model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    if args.method not in ("BASE", "BASE_SKILL"):
        adapter_dir = ROOT / cfg["output_dir"] / "adapters" / args.method
        if json.loads((adapter_dir / "result.json").read_text(encoding="utf8"))["status"] != "complete":
            raise ValueError("Adapter training is incomplete")
        model = PeftModel.from_pretrained(model, adapter_dir / "adapter", is_trainable=False).eval()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # In free generation only the user-visible instruction is presented to the model.
    instructions = [("Skill: " + PAIR_GUIDANCE[pair["operation"]] + "\n\n" if args.method == "BASE_SKILL" else "")
                    + view["instruction"] for pair in pairs for view in pair["views"]]
    first_generated = generate(model, tokenizer, instructions, cfg)
    generated = list(first_generated)
    pair_retries = []
    if args.method == "BASE_SKILL":
        retry_indices, retry_jobs = [], []
        for i, pair in enumerate(pairs):
            for j in (0, 1):
                index = 2 * i + j
                passed = public_skill_check(pair["operation"], pair["views"][j]["instruction"],
                                            first_generated[index]["text"])
                if not passed:
                    retry_indices.append(index)
                    retry_jobs.append([{"role": "user", "content": instructions[index]},
                        {"role": "assistant", "content": first_generated[index]["text"]},
                        {"role": "user", "content": "The answer failed a format, supplied-input rule, or public-example check. Recheck the input and return the requested output."}])
        pair_retries = generate(model, tokenizer, retry_jobs, cfg)
        for index, retry in zip(retry_indices, pair_retries, strict=True):
            generated[index] = retry
    diagnostics = []
    counters = collections.defaultdict(collections.Counter)
    for i, pair in enumerate(pairs):
        outputs = generated[2*i:2*i+2]
        assessments = [assess(pair, j, outputs[j]["text"]) for j in (0, 1)]
        diagnostic_pair = pair
        if args.method == "BASE_SKILL":
            diagnostic_pair = copy.deepcopy(pair)
            for view in diagnostic_pair["views"]:
                view["instruction"] = "Skill: " + PAIR_GUIDANCE[pair["operation"]] + "\n\n" + view["instruction"]
        probabilities = candidate_diagnostic(model, tokenizer, diagnostic_pair, cfg)
        diagnostics.append({"pair_id": pair["pair_id"], "operation": pair["operation"], "variant": pair["variant"],
            "language": pair["language"], "outputs": outputs, "assessments": assessments,
            "first_outputs": first_generated[2*i:2*i+2] if args.method == "BASE_SKILL" else None,
            "candidate_diagnostic": probabilities})
        for group in ("overall", "operation/" + pair["operation"], "variant/" + pair["variant"], "language/" + pair["language"]):
            counter = counters[group]
            counter["pairs"] += 1
            counter["first_correct"] += int(assessments[0]["answer_correct"])
            counter["second_correct"] += int(assessments[1]["answer_correct"])
            counter["both_correct"] += int(all(x["answer_correct"] for x in assessments))
            counter["both_exact_reference"] += int(all(x["exact_reference"] for x in assessments))
            counter["both_candidate_rankings_correct"] += int(probabilities["both_individual_rankings_correct"])
            counter["evidence_mention_proxy_count"] += sum(x["evidence_mention_proxy"] is True for x in assessments)
            counter["evidence_mention_proxy_denominator"] += sum(x["evidence_mention_proxy"] is not None for x in assessments)
        if (i + 1) % 16 == 0:
            print("A1_EVAL_PAIRS", args.method, i + 1, "/", len(pairs), flush=True)
    # The reused project development probe is deliberately separate from paired data.
    natural = natural_probe(cfg)
    natural_instructions = [("Skill: " + project_eval.GUIDANCE[r["task_kind"]] + "\n\n" if args.method == "BASE_SKILL" else "")
                            + r["instruction"] for r in natural]
    natural_first = generate(model, tokenizer, natural_instructions, cfg)
    natural_outputs = list(natural_first)
    natural_retries = []
    if args.method == "BASE_SKILL":
        retry_indices, retry_jobs = [], []
        for i, (row, output) in enumerate(zip(natural, natural_first, strict=True)):
            passed, feedback = project_eval.skill_check(row, output["text"])
            if not passed:
                retry_indices.append(i)
                retry_jobs.append([{"role": "user", "content": natural_instructions[i]},
                    {"role": "assistant", "content": output["text"]},
                    {"role": "user", "content": "Check feedback: " + feedback + " Reconsider and return the requested output only."}])
        natural_retries = generate(model, tokenizer, retry_jobs, cfg)
        for index, retry in zip(retry_indices, natural_retries, strict=True):
            natural_outputs[index] = retry
    natural_records, natural_counts = [], collections.defaultdict(collections.Counter)
    for row, output in zip(natural, natural_outputs, strict=True):
        score = project_eval.score(row, output["text"])
        natural_records.append({"sample_id": row["sample_id"], "operation": row["operation"],
            "stratum": row["stratum"], "language": row["language"], "output": output, "proxy": score,
            "first_output": natural_first[len(natural_records)] if args.method == "BASE_SKILL" else None})
        for group in ("overall", "operation/" + row["operation"], "stratum/" + row["stratum"]):
            natural_counts[group]["n"] += 1
            natural_counts[group]["proxy_success"] += int(bool(score.get("proxy_success")))
    dest.mkdir(parents=True)
    for name, records in (("paired_predictions.jsonl", diagnostics), ("project_dev_probe_predictions.jsonl", natural_records)):
        with (dest / name).open("x", encoding="utf8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    calls = first_generated + pair_retries + natural_first + natural_retries
    result = {"status": "complete", "method": args.method, "split": "candidate_validation",
        "pair_groups": {k: dict(v) for k, v in sorted(counters.items())},
        "project_dev_probe": {k: dict(v) for k, v in sorted(natural_counts.items())},
        "pair_count": len(pairs), "model_generations": len(calls),
        "skill_retry_count": len(pair_retries) + len(natural_retries),
        "free_generation_input_tokens": sum(x["input_tokens"] for x in calls),
        "free_generation_output_tokens": sum(x["output_tokens"] for x in calls),
        "generation_limit_count": sum(x["hit_generation_limit"] for x in calls),
        "seconds_including_candidate_scoring": time.perf_counter() - start,
        "max_allocated_gpu_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "config_sha256": sha(CONFIG), "eval_script_sha256": sha(Path(__file__)),
        "loss_addendum_sha256": sha(ADDENDUM),
        "data_manifest_sha256": sha(ROOT / cfg["output_dir"] / "data/manifest.json"),
        "limitations": cfg["limitations"] + ["Evidence mention is a string proxy, not a semantic or human assessment.",
            "The 32-item project dev probe is reused development data, with source proxy scoring and no statistical power.",
            "Candidate scores use reference completions and are diagnostics; free generation does not receive them.",
            "BASE_SKILL is verifier-assisted: input-only rules or public examples can trigger at most one retry; no reference targets enter the retry checker.",
            "Reported generation tokens and elapsed time include retries; the checker recomputes answers for the synthetic table tasks."]}
    (dest / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_EVAL_COMPLETE", args.method, json.dumps(result["pair_groups"]["overall"]), flush=True)


if __name__ == "__main__":
    main()

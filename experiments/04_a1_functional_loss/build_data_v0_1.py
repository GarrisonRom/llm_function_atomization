#!/usr/bin/env python3
"""Create small, source-grouped, rule-checked A1 input/output pairs."""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import safe_code_verifier_v0_10 as code_verifier

CONFIG = ROOT / "configs/training/a1_pilot_v0_1.json"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rank(seed, name, sample_id):
    return hashlib.sha256(f"{seed}|{name}|{sample_id}".encode()).hexdigest()


def table(case):
    fields = case["fields"]
    names = [fields["cost"], fields["minimum"], fields["maximum"]]
    return "\n".join(
        item["id"] + " " + " ".join(f"{name}={item[name] if item[name] is not None else 'null'}" for name in names)
        for item in case["candidates"]
    )


def source_metadata(row, operation, variant):
    return {
        "pair_id": f"a1:{operation}:{variant}:{row['sample_id']}",
        "operation": operation,
        "variant": variant,
        "language": row["language"],
        "source_sample_id": row["sample_id"],
        "source_group_keys": row["group_keys"],
        "source": row["source"],
        "source_quality": row.get("quality", {}),
        "audit_status": "program_checked_not_human_reviewed",
    }


def make_table_pair(row, operation, seed):
    case0 = copy.deepcopy(row["context"]["case"])
    choices = [(c["id"], f) for c in case0["candidates"] for f in case0["fields"].values()
               if type(c.get(f)) is int]
    if not choices:
        return None
    choice_index = int(rank(seed, operation, row["sample_id"])[:12], 16)
    candidate_id, field = choices[choice_index % len(choices)]
    c0 = next(c for c in case0["candidates"] if c["id"] == candidate_id)
    value0 = c0[field]
    value1 = value0 + 1 + choice_index % 7
    case1 = copy.deepcopy(case0)
    next(c for c in case1["candidates"] if c["id"] == candidate_id)[field] = value1
    views = []
    for value, case in ((value0, case0), (value1, case1)):
        if operation == "produce":
            instruction = (
                "Use only the supplied table. State the requested value and cite the candidate and field. "
                "Use two lines: Answer: VALUE, then Evidence: EXPLANATION.\nTable:\n"
                + table(case) + f"\nQuestion: What is candidate {candidate_id}'s {field}?"
            )
            target = (f"Answer: {value}\nEvidence: Candidate {candidate_id}'s {field} "
                      f"is {value} in the supplied table.")
        else:
            instruction = (
                "Check the claim against the supplied table. Return a verdict and explain using the table. "
                "Use two lines: Verdict: SUPPORTED or CONTRADICTED, then Evidence: EXPLANATION.\nTable:\n"
                + table(case) + f"\nClaim: Candidate {candidate_id}'s {field} is {value0}."
            )
            verdict = "SUPPORTED" if value == value0 else "CONTRADICTED"
            target = (f"Verdict: {verdict}\nEvidence: Candidate {candidate_id}'s {field} "
                      f"is {value} in the table; the claim states {value0}.")
        views.append({"instruction": instruction, "target": target})
    out = source_metadata(row, operation, "table_value_flip")
    out.update(views=views, contract={"kind": "table_value_flip", "candidate": candidate_id,
        "field": field, "values": [value0, value1], "claim_value": value0,
        "four_cell_check": "Each target cites a different exact value; cross-target has the wrong value or verdict."})
    if value0 == value1 or views[0]["target"] == views[1]["target"]:
        return None
    return out


def selected(case, minimum):
    fields, limits = case["fields"], case["limits"]
    eligible = [c for c in case["candidates"] if c[fields["cost"]] <= limits["maximum_cost"]
        and c[fields["minimum"]] >= minimum and c[fields["maximum"]] <= limits["maximum_requirement"]]
    return min(eligible, key=lambda c: (c[fields["cost"]], c["id"])) if eligible else None


def make_choice_pair(row):
    case = row["context"]["case"]
    fields, limits = case["fields"], case["limits"]
    if any(type(c.get(f)) is not int for c in case["candidates"] for f in fields.values()):
        return None
    thresholds = sorted({c[fields["minimum"]] for c in case["candidates"]})
    pairs = [(a, b) for i, a in enumerate(thresholds) for b in thresholds[i + 1:]
             if selected(case, a) and selected(case, b) and selected(case, a)["id"] != selected(case, b)["id"]]
    if not pairs:
        return None
    low, high = pairs[0]
    views, outcomes = [], []
    for minimum in (low, high):
        answer = selected(case, minimum)
        ident = answer["id"]
        instruction = (
            f"Choose the eligible candidate with lowest {fields['cost']}; break ties by ID. "
            f"Requirements: {fields['cost']} <= {limits['maximum_cost']}, {fields['minimum']} >= {minimum}, "
            f"and {fields['maximum']} <= {limits['maximum_requirement']}. "
            "Return two lines: Selected: ID, then Evidence: EXPLANATION.\nTable:\n" + table(case)
        )
        target = (f"Selected: {ident}\nEvidence: Candidate {ident} has {fields['cost']}={answer[fields['cost']]}, "
                  f"{fields['minimum']}={answer[fields['minimum']]} and {fields['maximum']}={answer[fields['maximum']]}; "
                  "it has the lowest cost among eligible candidates, with ties broken by ID.")
        views.append({"instruction": instruction, "target": target})
        outcomes.append(ident)
    out = source_metadata(row, "choose", "threshold_flip")
    out.update(views=views, contract={"kind": "table_choice", "case": case, "minimums": [low, high],
        "selected": outcomes, "four_cell_check": "Selection is recomputed under each threshold with cost and ID tie-break."})
    return out


def make_code_pair(row):
    context = row["context"]
    match = re.fullmatch(r"Return (\d+) times x plus (\d+)\.", context["specification"])
    if not match:
        return None
    a, b = map(int, match.groups())
    if b <= 0:
        return None
    bs = [b, b + 1]
    targets = [f"def solve(x):\n    return {a} * x + {value}" for value in bs]
    # Expected values come from the specification, not from running generated code.
    checks = [[{"args": [x], "expected": a * x + value} for x in (-7, -2, 0, 1, 3, 11)] for value in bs]
    for i in (0, 1):
        if not code_verifier.verify(targets[i], checks[i])["all_passed"]:
            return None
        if code_verifier.verify(targets[1 - i], checks[i])["all_passed"]:
            return None
    views = []
    for value, target, check in zip(bs, targets, checks, strict=True):
        instruction = ("Repair the Python function to satisfy the specification. "
            "Return only the complete function named solve.\n"
            f"Specification: Return {a} times x plus {value}.\n"
            f"Original code:\n{context['original_code'].strip()}\n"
            "Public examples: " + json.dumps(check[:3], separators=(",", ":")))
        views.append({"instruction": instruction, "target": target})
    out = source_metadata(row, "change", "python_affine_spec_flip")
    out.update(views=views, contract={"kind": "python_affine", "multiplier": a, "offsets": bs,
        "checks": checks, "four_cell_check": "Restricted AST interpreter: own target passes, swapped target fails."})
    return out


def make_redaction_pair(row):
    context = row["context"]
    original, old = context["original"], context["old"]
    markers = [context["replacement"], "[MASKED]"]
    if (not old or original.count(old) != 1 or len(set(markers)) != 2
            or any(marker in original or "\n" in marker for marker in markers)):
        return None
    views = []
    for marker in markers:
        instruction = ("Replace the exact indicated text with the marker once. Return the complete passage, "
            "changing nothing else.\nText to replace: " + old + "\nMarker: " + marker + "\nPassage:\n" + original)
        views.append({"instruction": instruction, "target": original.replace(old, marker, 1)})
    if views[0]["target"] == views[1]["target"]:
        return None
    out = source_metadata(row, "change", "multilingual_exact_marker_flip")
    out.update(views=views, contract={"kind": "redact", "original": original, "old": old, "markers": markers,
        "four_cell_check": "Unique span replacement and exact preservation; cross-target has the wrong marker."})
    return out


def fits(pair, tokenizer, cfg):
    for view in pair["views"]:
        chat = tokenizer.apply_chat_template([{"role": "user", "content": view["instruction"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt = tokenizer.encode(chat, add_special_tokens=False)
        target = tokenizer.encode(view["target"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if (len(prompt) > cfg["max_prompt_tokens"] or len(target) > cfg["max_answer_tokens_including_eos"]
                or len(prompt) + len(target) > cfg["max_total_tokens"]):
            return False
    return True


def select(rows, operation, split, count, cfg, tokenizer, variant=None):
    ordered = sorted(rows, key=lambda r: rank(cfg["seed"], f"{split}|{operation}|{variant}", r["sample_id"]))
    if variant == "redact":
        # Round-robin available languages so English is not the only natural-text source.
        by_language = collections.defaultdict(list)
        for row in ordered:
            by_language[row["language"]].append(row)
        ordered = []
        while any(by_language.values()):
            for lang in sorted(by_language):
                if by_language[lang]:
                    ordered.append(by_language[lang].pop())
    selected_rows, groups = [], set()
    skipped = collections.Counter()
    for row in ordered:
        if not row.get("group_keys") or any(g in groups for g in row["group_keys"]):
            skipped["same_or_missing_source_group"] += 1
            continue
        try:
            if operation in ("produce", "judge"):
                pair = make_table_pair(row, operation, cfg["seed"])
            elif operation == "choose":
                pair = make_choice_pair(row)
            elif variant == "code":
                pair = make_code_pair(row)
            else:
                pair = make_redaction_pair(row)
            if pair is None:
                skipped["contract_not_applicable"] += 1
                continue
            if not fits(pair, tokenizer, cfg):
                skipped["token_limit"] += 1
                continue
        except (ValueError, KeyError, TypeError, SyntaxError, OverflowError) as exc:
            skipped[f"invalid_{type(exc).__name__}"] += 1
            continue
        pair["split"] = split
        selected_rows.append(pair)
        groups.update(row["group_keys"])
        if len(selected_rows) == count:
            break
    return selected_rows, dict(skipped)


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    source = ROOT / cfg["source_experiment"]
    dest = ROOT / cfg["output_dir"] / "data"
    if dest.exists():
        raise FileExistsError(f"Refusing to overwrite {dest}")
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf8"))
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("A1 complete-output comparison requires EOS")
    all_rows, provenance, diagnostics = {}, {}, {}
    for split, quota in (("candidate_train", cfg["train_pairs_per_operation"]),
                         ("candidate_validation", cfg["validation_pairs_per_operation"])):
        inputs = {}
        for source_op in ("judge", "choose", "change"):
            path = source / f"{source_op}_{split}.jsonl"
            digest = sha(path)
            if source_manifest["files"][path.name]["sha256"] != digest:
                raise ValueError(f"Source hash mismatch: {path}")
            provenance[path.name] = digest
            with path.open(encoding="utf8") as stream:
                inputs[source_op] = [json.loads(line) for line in stream]
        for op in cfg["operations"]:
            if op in ("produce", "judge"):
                candidates = [r for r in inputs["judge"] if r["stratum"] == "judge/table"]
                pairs, skipped = select(candidates, op, split, quota, cfg, tokenizer)
            elif op == "choose":
                candidates = [r for r in inputs["choose"] if r["stratum"] == "choose/table"]
                pairs, skipped = select(candidates, op, split, quota, cfg, tokenizer)
            else:
                n_code = int(quota * cfg["change_code_fraction"])
                codes, skip_code = select([r for r in inputs["change"] if r["stratum"] == "change/python"],
                    op, split, n_code, cfg, tokenizer, "code")
                redactions, skip_redact = select([r for r in inputs["change"] if r["stratum"].startswith("change/redact/")],
                    op, split, quota - n_code, cfg, tokenizer, "redact")
                pairs, skipped = codes + redactions, {"code": skip_code, "redact": skip_redact}
            if len(pairs) < quota:
                raise ValueError(f"Insufficient validated data for {split}/{op}: {len(pairs)}/{quota}; {skipped}")
            all_rows[(split, op)] = pairs
            diagnostics[f"{split}/{op}"] = {"selected": len(pairs), "skipped": skipped}
    train_groups = {g for (split, _), rows in all_rows.items() if split == "candidate_train"
                    for row in rows for g in row["source_group_keys"]}
    validation_groups = {g for (split, _), rows in all_rows.items() if split == "candidate_validation"
                         for row in rows for g in row["source_group_keys"]}
    overlap = train_groups & validation_groups
    if overlap:
        raise ValueError(f"Known source groups overlap between train and validation: {len(overlap)}")
    dest.mkdir(parents=True)
    files = {}
    for (split, op), rows in sorted(all_rows.items()):
        path = dest / f"{op}_{split}.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[path.name] = {"sha256": sha(path), "pairs": len(rows),
            "languages": dict(collections.Counter(r["language"] for r in rows)),
            "variants": dict(collections.Counter(r["variant"] for r in rows)),
            "source_groups": len({g for row in rows for g in row["source_group_keys"]})}
    manifest = {"status": "complete", "experiment_id": cfg["experiment_id"], "method": "A1",
        "config_sha256": sha(CONFIG), "builder_sha256": sha(Path(__file__)),
        "source_manifest_sha256": sha(source / "manifest.json"), "sources": provenance,
        "known_train_validation_group_intersection": 0, "files": files, "diagnostics": diagnostics,
        "evaluation_status": "candidate validation only; no final test opened", "limitations": cfg["limitations"]}
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_DATA_COMPLETE", json.dumps({k: v["pairs"] for k, v in files.items()}), flush=True)


if __name__ == "__main__":
    main()

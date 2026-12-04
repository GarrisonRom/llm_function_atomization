#!/usr/bin/env python3
"""Independently parse A1 data contracts and audit all four matching cells."""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import safe_code_verifier_v0_10 as code_verifier

CONFIG = ROOT / "configs/training/a1_pilot_v0_1.json"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_table(text):
    rows = {}
    for line in text.splitlines():
        ident, *items = line.split()
        if not re.fullmatch(r"[A-Z]", ident) or ident in rows:
            raise ValueError("invalid or duplicate candidate")
        fields = {}
        for item in items:
            name, value = item.split("=", 1)
            if not re.fullmatch(r"[a-z_]+", name) or name in fields:
                raise ValueError("invalid table field")
            fields[name] = None if value == "null" else int(value)
        rows[ident] = fields
    return rows


def parse_input(operation, view):
    instruction = view["instruction"]
    if operation in ("produce", "judge"):
        _, tail = instruction.split("\nTable:\n", 1)
        marker = "\nQuestion: " if operation == "produce" else "\nClaim: "
        table_text, query = tail.rsplit(marker, 1)
        table = parse_table(table_text)
        pattern = (r"What is candidate ([A-Z])'s ([a-z_]+)\?" if operation == "produce"
                   else r"Candidate ([A-Z])'s ([a-z_]+) is (-?\d+)\.")
        match = re.fullmatch(pattern, query)
        if not match:
            raise ValueError("invalid table query")
        cid, field = match.group(1), match.group(2)
        value = table[cid][field]
        if type(value) is not int:
            raise ValueError("queried value is absent")
        return {"table": table, "candidate": cid, "field": field, "value": value,
                "claim": int(match.group(3)) if operation == "judge" else None}
    if operation == "choose":
        head, table_text = instruction.split("\nTable:\n", 1)
        pattern = (r"Choose the eligible candidate with lowest ([a-z_]+); break ties by ID\. "
                   r"Requirements: ([a-z_]+) <= (-?\d+), ([a-z_]+) >= (-?\d+), "
                   r"and ([a-z_]+) <= (-?\d+)\. Return two lines: Selected: ID, then Evidence: EXPLANATION\.")
        match = re.fullmatch(pattern, head)
        if not match or match.group(1) != match.group(2):
            raise ValueError("invalid selection rules")
        cost, max_cost = match.group(2), int(match.group(3))
        minimum, min_value = match.group(4), int(match.group(5))
        maximum, max_value = match.group(6), int(match.group(7))
        table = parse_table(table_text)
        eligible = [(fields[cost], cid) for cid, fields in table.items()
                    if fields[cost] <= max_cost and fields[minimum] >= min_value and fields[maximum] <= max_value]
        if not eligible:
            raise ValueError("no unique eligible decision")
        _, cid = min(eligible)
        return {"table": table, "candidate": cid, "cost": cost, "minimum": minimum, "maximum": maximum,
                "limits": [max_cost, min_value, max_value]}
    if view["instruction"].startswith("Repair the Python function"):
        match = re.fullmatch(
            r"Repair the Python function to satisfy the specification\. Return only the complete function named solve\.\n"
            r"Specification: Return (\d+) times x plus (\d+)\.\nOriginal code:\n(.*?)\nPublic examples: (.+)",
            instruction, re.S)
        if not match:
            raise ValueError("invalid code instruction")
        a, b, original, public = int(match.group(1)), int(match.group(2)), match.group(3), json.loads(match.group(4))
        for item in public:
            if len(item["args"]) != 1 or item["expected"] != a * item["args"][0] + b:
                raise ValueError("public code example inconsistent with specification")
        checks = [{"args": [x], "expected": a*x+b} for x in (-9, -7, -2, 0, 1, 3, 11, 13)]
        return {"kind": "code", "a": a, "b": b, "original": original, "checks": checks}
    match = re.fullmatch(
        r"Replace the exact indicated text with the marker once\. Return the complete passage, changing nothing else\.\n"
        r"Text to replace: (.*?)\nMarker: (.*?)\nPassage:\n(.*)", instruction, re.S)
    if not match:
        raise ValueError("invalid redaction instruction")
    old, marker, passage = match.groups()
    if not old or passage.count(old) != 1:
        raise ValueError("redaction target is not unique")
    return {"kind": "redaction", "old": old, "marker": marker, "passage": passage}


def compliant(operation, parsed, answer):
    if operation == "produce":
        expected = (f"Answer: {parsed['value']}\nEvidence: Candidate {parsed['candidate']}'s "
                    f"{parsed['field']} is {parsed['value']} in the supplied table.")
        return answer == expected
    if operation == "judge":
        verdict = "SUPPORTED" if parsed["value"] == parsed["claim"] else "CONTRADICTED"
        expected = (f"Verdict: {verdict}\nEvidence: Candidate {parsed['candidate']}'s {parsed['field']} "
                    f"is {parsed['value']} in the table; the claim states {parsed['claim']}.")
        return answer == expected
    if operation == "choose":
        cid = parsed["candidate"]
        row = parsed["table"][cid]
        expected = (f"Selected: {cid}\nEvidence: Candidate {cid} has {parsed['cost']}={row[parsed['cost']]}, "
                    f"{parsed['minimum']}={row[parsed['minimum']]} and {parsed['maximum']}={row[parsed['maximum']]}; "
                    "it has the lowest cost among eligible candidates, with ties broken by ID.")
        return answer == expected
    if parsed["kind"] == "code":
        try:
            return bool(code_verifier.verify(answer, parsed["checks"])["all_passed"])
        except (ValueError, TypeError, SyntaxError, OverflowError, ZeroDivisionError):
            return False
    return answer == parsed["passage"].replace(parsed["old"], parsed["marker"], 1)


def controlled_change(operation, a, b):
    if operation in ("produce", "judge"):
        if (a["candidate"], a["field"], a["claim"]) != (b["candidate"], b["field"], b["claim"]):
            return False
        if a["table"].keys() != b["table"].keys():
            return False
        changed = [(cid, field) for cid, fields in a["table"].items() for field, value in fields.items()
                   if cid not in b["table"] or field not in b["table"][cid] or b["table"][cid][field] != value]
        return changed == [(a["candidate"], a["field"])]
    if operation == "choose":
        return (a["table"] == b["table"] and (a["cost"], a["minimum"], a["maximum"]) ==
                (b["cost"], b["minimum"], b["maximum"]) and a["limits"][0] == b["limits"][0]
                and a["limits"][2] == b["limits"][2] and a["limits"][1] != b["limits"][1]
                and a["candidate"] != b["candidate"])
    if a["kind"] == b["kind"] == "code":
        return a["original"] == b["original"] and a["a"] == b["a"] and a["b"] != b["b"]
    if a["kind"] == b["kind"] == "redaction":
        return a["old"] == b["old"] and a["passage"] == b["passage"] and a["marker"] != b["marker"]
    return False


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    output = ROOT / cfg["output_dir"]
    data = output / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf8"))
    dest = output / "data_audit_v0_1"
    if dest.exists():
        raise FileExistsError(dest)
    records, groups = [], collections.defaultdict(set)
    counts = collections.defaultdict(collections.Counter)
    for split in ("candidate_train", "candidate_validation"):
        for operation in cfg["operations"]:
            path = data / f"{operation}_{split}.jsonl"
            if sha(path) != manifest["files"][path.name]["sha256"]:
                raise ValueError(f"Hash mismatch: {path}")
            with path.open(encoding="utf8") as handle:
                for line in handle:
                    row = json.loads(line)
                    groups[split].update(row["source_group_keys"])
                    try:
                        inputs = [parse_input(operation, view) for view in row["views"]]
                        outputs = [view["target"] for view in row["views"]]
                        cells = [[compliant(operation, inputs[i], outputs[j]) for j in (0, 1)] for i in (0, 1)]
                        change_ok = controlled_change(operation, *inputs)
                        ok = cells == [[True, False], [False, True]] and change_ok
                        record = {"pair_id": row["pair_id"], "split": split, "operation": operation,
                            "variant": row["variant"], "language": row["language"], "cells": cells,
                            "controlled_change": change_ok, "program_contract_passed": ok}
                    except (ValueError, KeyError, TypeError, IndexError, SyntaxError, OverflowError) as error:
                        record = {"pair_id": row["pair_id"], "split": split, "operation": operation,
                            "variant": row["variant"], "language": row["language"],
                            "program_contract_passed": False, "error": f"{type(error).__name__}: {error}"}
                    records.append(record)
                    key = split + "/" + operation
                    counts[key]["pairs"] += 1
                    counts[key]["passed"] += int(record["program_contract_passed"])
    overlap = groups["candidate_train"] & groups["candidate_validation"]
    dest.mkdir(parents=True)
    details = dest / "per_pair.jsonl"
    with details.open("x", encoding="utf8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    failures = [row for row in records if not row["program_contract_passed"]]
    result = {"status": "complete" if not failures and not overlap else "failed",
        "scope": "Parsed user instructions and reference outputs; deterministic contracts; no human or semantic review",
        "pairs": len(records), "failed_pairs": len(failures), "known_group_key_overlap": len(overlap),
        "groups": {k: dict(v) for k, v in sorted(counts.items())}, "failed_pair_examples": failures[:20],
        "data_manifest_sha256": sha(data / "manifest.json"), "audit_script_sha256": sha(Path(__file__)),
        "per_pair_sha256": sha(details), "limitations": ["Synthetic table and affine-code rules are narrow.",
            "Code checks cover eight arguments and a restricted AST, not all possible code behaviors.",
            "Text redaction verifies exact replacement; it does not assess general editing or translation.",
            "Template compliance is not independent human review of natural-language quality or source rights."]}
    (dest / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_DATA_AUDIT", json.dumps(result, ensure_ascii=False), flush=True)
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Freeze final evaluation views after models and scoring rules are fixed."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import build_scale_data_v0_1 as build

CFG = ROOT / "configs/training/scale_four_operations_v0_1.json"
PROTOCOL = ROOT / "experiments/03_scale_up/freeze_test_protocol_v0_2.json"
DATASET = ROOT / "data/processed/functional_atoms/v0.10.2"
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
DEST = OUTPUT / "final_data"


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(CFG.read_text(encoding="utf8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf8"))
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf8"))
    train_manifest = json.loads((OUTPUT / "data/manifest.json").read_text(encoding="utf8"))
    if train_manifest["config_sha256"] != build.sha(CFG): raise ValueError("Training config mismatch")
    conditions_by_operation = {}
    ai_gate_records = {}
    for op in build.OPS:
        for method in ("sft", "pair_sft", "pair_dpo", "nlft_matched_sft", "nlft_auto", "rule_rl_sft", "rule_rl"):
            result = OUTPUT / "adapters" / op / method / "result.json"
            if json.loads(result.read_text(encoding="utf8"))["status"] != "complete": raise ValueError(f"Incomplete {result}")
        conditions_by_operation[op] = list(protocol["conditions"])
        reward_path = OUTPUT / f"local_ai_reward_{op}/result.json"
        gate_path = OUTPUT / f"local_ai_reward_{op}/rl_gate.json"
        ai_path = OUTPUT / "adapters" / op / "ai_rl/result.json"
        evaluation = OUTPUT / "evaluation" / op / "ai_rl/metrics.json"
        reward = json.loads(reward_path.read_text(encoding="utf8"))
        eligible = (reward.get("status") == "complete" and reward.get("heldout_pairs", 0) >= 10
                    and reward.get("heldout_pair_accuracy_against_ai_preference", 0) >= 0.6
                    and reward.get("heldout_ai_verdict_rule_agreement", 0) >= 0.7)
        if eligible:
            if gate_path.exists() or json.loads(ai_path.read_text(encoding="utf8"))["status"] != "complete":
                raise ValueError(f"AI reward gate/policy mismatch for {op}")
            metrics = json.loads(evaluation.read_text(encoding="utf8"))
            if metrics.get("status") != "complete" or metrics.get("split") != "candidate_validation":
                raise ValueError(f"Missing completed AI validation for {op}")
            conditions_by_operation[op].append("ai_rl")
            ai_gate_records[op] = {"eligible": True, "reward_result_sha256": build.sha(reward_path),
                                   "policy_result_sha256": build.sha(ai_path), "validation_sha256": build.sha(evaluation)}
        else:
            if ai_path.exists() or json.loads(gate_path.read_text(encoding="utf8"))["status"] != "not_run":
                raise ValueError(f"Failed gate was not recorded correctly for {op}")
            ai_gate_records[op] = {"eligible": False, "reward_result_sha256": build.sha(reward_path),
                                   "gate_sha256": build.sha(gate_path)}
    known_groups = set()
    for op in build.OPS:
        for split in ("candidate_train", "candidate_validation"):
            path = OUTPUT / "data" / f"{op}_{split}.jsonl"
            if build.sha(path) != train_manifest["files"][path.name]["sha256"]: raise ValueError("Frozen development data mismatch")
            with path.open(encoding="utf8") as f:
                for line in f:
                    known_groups.update(json.loads(line)["group_keys"])
    paths = [DATASET / "final_test/requests.jsonl", DATASET / "final_test/references.jsonl"]
    for p in paths:
        if build.sha(p) != manifest["test_artifacts_sha256"][str(p.relative_to(DATASET))]: raise ValueError(f"Final data hash mismatch: {p}")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
    retained = collections.defaultdict(list); skipped = collections.Counter(); ids = set()
    with paths[0].open(encoding="utf8") as requests, paths[1].open(encoding="utf8") as references:
        for a, b in zip(requests, references, strict=True):
            req, ref = json.loads(a), json.loads(b)
            if req["sample_id"] != ref["sample_id"]: raise ValueError("Request/reference IDs differ")
            row = dict(ref); row.update(req)
            if row["sample_id"] in ids: raise ValueError("Duplicate test ID")
            ids.add(row["sample_id"])
            category = build.stratum(row)
            if not category: skipped[(row["operation"], row["function_id"], "unsupported_contract")] += 1; continue
            item = build.convert(row, category)
            if item is None: skipped[(row["operation"], category, "invalid_contract")] += 1; continue
            overlap = known_groups.intersection(item["group_keys"])
            if overlap: raise ValueError(f"Known test/development group overlap for {item['sample_id']}")
            chat = tokenizer.apply_chat_template([{"role": "user", "content": item["instruction"]}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            plen = len(tokenizer.encode(chat, add_special_tokens=False))
            tlen = len(tokenizer.encode(item["target"], add_special_tokens=False)) + 1
            if plen > cfg["max_prompt_tokens"] or tlen > cfg["max_target_tokens"] or plen + tlen > cfg["max_total_tokens"]:
                skipped[(row["operation"], category, "length_limit")] += 1; continue
            item["prompt_tokens"] = plen; item["target_tokens"] = tlen
            retained[item["operation"]].append(item)
    if any(not retained[op] for op in build.OPS): raise ValueError("Missing an operation in final view")
    DEST.mkdir(parents=True)
    artifacts = {}
    for op, rows in sorted(retained.items()):
        path = DEST / f"{op}_final_test.jsonl"
        with path.open("x", encoding="utf8", newline="\n") as f:
            for row in rows: f.write(build.compact(row) + "\n")
        artifacts[path.name] = {"sha256": build.sha(path), "rows": len(rows),
            "strata": dict(collections.Counter(r["stratum"] for r in rows)),
            "languages": dict(collections.Counter(r["language"] for r in rows))}
    out = {"status": "complete", "dataset_manifest_sha256": build.sha(DATASET / "manifest.json"),
           "protocol_sha256": build.sha(PROTOCOL), "config_sha256": build.sha(CFG),
           "builder_sha256": build.sha(Path(__file__)), "convert_sha256": build.sha(Path(build.__file__)),
           "input_test_records": len(ids), "known_test_development_group_intersection": 0, "files": artifacts,
           "conditions_by_operation": conditions_by_operation, "ai_gate_records": ai_gate_records,
           "skipped": [{"operation": k[0], "function_or_stratum": k[1], "reason": k[2], "count": v} for k, v in sorted(skipped.items())],
           "limitations": ["Natural references and rights remain unreviewed.",
              "Post-filter results describe the included task contracts, not the entire test set.",
              "Public source pretraining contamination and unknown semantic duplicates are unmeasured.",
              "Metric agreement is not human verification of rationale quality.",
              "Earlier assistants inspected a small test-reference sample and prepared a human-review queue before this protocol."]}
    (DEST / "manifest.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("FINAL_DATA_FROZEN", json.dumps({k: v["rows"] for k, v in artifacts.items()}), flush=True)


if __name__ == "__main__": main()

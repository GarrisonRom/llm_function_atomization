#!/usr/bin/env python3
"""Recheck larger A1 pairs and summarize content, grouping and token lengths."""
from __future__ import annotations

import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/04_a1_functional_loss"))
import audit_data_v0_1 as checks
from build_data_v0_1 import sha
from train_v0_1 import CONFIG as PILOT_CONFIG, load_pairs

CONFIG = ROOT / "configs/training/a1_scaled_pairs_v0_1.json"


def quantiles(values):
    ordered = sorted(values)
    return {"min": ordered[0], "median": statistics.median(ordered),
        "p90": ordered[int(0.90 * (len(ordered) - 1))],
        "p99": ordered[int(0.99 * (len(ordered) - 1))], "max": ordered[-1]}


def component_count(rows):
    parent, owner = list(range(len(rows))), {}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, row in enumerate(rows):
        for key in row["source_group_keys"]:
            if key in owner:
                a, b = find(i), find(owner[key])
                if a != b:
                    parent[b] = a
            else:
                owner[key] = i
    return len({find(i) for i in range(len(rows))})


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    root = ROOT / cfg["output_dir"]
    data = root / "data"
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    dest = root / "audit_v0_1"
    if dest.exists():
        raise FileExistsError(dest)
    if manifest.get("status") != "complete" or manifest.get("config_sha256") != sha(CONFIG):
        raise ValueError("Scaled pair manifest mismatch")
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["base_model"], local_files_only=True)
    summaries, groups_by_split, review, failures = {}, collections.defaultdict(set), [], []
    for split in ("candidate_train", "candidate_validation"):
        for op in cfg["operations"]:
            path = data / f"{op}_{split}.jsonl"
            info = manifest["files"][path.name]
            if sha(path) != info["sha256"]:
                raise ValueError(f"Pair file hash mismatch: {path.name}")
            with path.open(encoding="utf8") as handle:
                rows = [json.loads(line) for line in handle]
            if len(rows) != info["pairs"] or len({r["pair_id"] for r in rows}) != len(rows):
                raise ValueError(f"Pair count or IDs invalid: {path.name}")
            prompts, targets = [], []
            licenses = collections.Counter()
            for row in rows:
                if row["operation"] != op or row["split"] != split or not row.get("source_group_keys"):
                    raise ValueError(f"Invalid operation, split or grouping: {row.get('pair_id')}")
                groups_by_split[split].update(row["source_group_keys"])
                src = row.get("source", {})
                licenses[str(src.get("declared_license", "unspecified"))] += 1
                try:
                    parsed = [checks.parse_input(op, view) for view in row["views"]]
                    answers = [view["target"] for view in row["views"]]
                    matrix = [[checks.compliant(op, parsed[i], answers[j]) for j in (0, 1)] for i in (0, 1)]
                    if matrix != [[True, False], [False, True]] or not checks.controlled_change(op, *parsed):
                        raise ValueError("four-cell contract mismatch")
                    for view in row["views"]:
                        chat = tokenizer.apply_chat_template([{"role": "user", "content": view["instruction"]}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        plen = len(tokenizer.encode(chat, add_special_tokens=False))
                        tlen = len(tokenizer.encode(view["target"], add_special_tokens=False)) + 1
                        if (plen > cfg["max_prompt_tokens"] or tlen > cfg["max_answer_tokens_including_eos"]
                                or plen + tlen > cfg["max_total_tokens"]):
                            raise ValueError("token limit exceeded")
                        prompts.append(plen)
                        targets.append(tlen)
                except (ValueError, KeyError, TypeError, IndexError, SyntaxError, OverflowError) as error:
                    failures.append({"pair_id": row["pair_id"], "error": f"{type(error).__name__}: {error}"})
            sample = sorted(rows, key=lambda r: hashlib.sha256(f"{cfg['seed']}|review|{r['pair_id']}".encode()).hexdigest())[:2]
            for row in sample:
                review.append({"pair_id": row["pair_id"], "operation": op, "split": split,
                    "language": row["language"], "source": row["source"], "variant": row["variant"],
                    "views": row["views"], "review_status": "not_reviewed"})
            summaries[split + "/" + op] = {"pairs": len(rows), "connected_source_groups_within_operation": component_count(rows),
                "languages": dict(sorted(collections.Counter(r["language"] for r in rows).items())),
                "variants": dict(sorted(collections.Counter(r["variant"] for r in rows).items())),
                "sources": dict(sorted(collections.Counter(r["source"]["dataset_id"] for r in rows).items())),
                "declared_licenses": dict(sorted(licenses.items())), "prompt_token_lengths": quantiles(prompts),
                "target_token_lengths_including_eos": quantiles(targets)}
            print("A1_SCALED_AUDIT_GROUP", split, op, len(rows), flush=True)
    pilot_cfg = json.loads(PILOT_CONFIG.read_text(encoding="utf8"))
    pilot = {g for rows in load_pairs(pilot_cfg, "candidate_train").values() for row in rows for g in row["source_group_keys"]}
    overlap = groups_by_split["candidate_train"] & groups_by_split["candidate_validation"]
    pilot_overlap = pilot & groups_by_split["candidate_validation"]
    if failures or overlap or pilot_overlap:
        raise ValueError(f"Scaled data audit failed: {len(failures)} pairs, {len(overlap)} train/dev groups, {len(pilot_overlap)} pilot/dev groups")
    dest.mkdir(parents=True)
    review_path = dest / "review_candidates.jsonl"
    with review_path.open("x", encoding="utf8", newline="\n") as handle:
        for item in review:
            handle.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    result = {"status": "complete", "pairs": sum(x["pairs"] for x in summaries.values()),
        "failed_pairs": 0, "known_train_validation_group_overlap": len(overlap),
        "known_pilot_train_validation_group_overlap": len(pilot_overlap), "groups": summaries,
        "review_candidates": len(review), "review_candidates_status": "not_reviewed",
        "review_candidates_sha256": sha(review_path), "dataset_manifest_sha256": sha(manifest_path),
        "config_sha256": sha(CONFIG), "audit_script_sha256": sha(Path(__file__)),
        "limitations": cfg["limitations"] + ["Programmatic contract checks do not establish diverse content or human semantic approval.",
            "Code verification is a restricted interpreter on finite inputs; templates remain narrow."]}
    (dest / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("A1_SCALED_AUDIT_COMPLETE", json.dumps({"pairs": result["pairs"], "failed_pairs": 0,
        "review_candidates": len(review), "overlap": len(overlap)}), flush=True)


if __name__ == "__main__":
    main()

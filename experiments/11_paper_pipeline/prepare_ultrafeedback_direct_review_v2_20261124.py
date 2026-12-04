#!/usr/bin/env python3
"""Build a stratified, review-only pack from three UltraFeedback source categories."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/gradient_process_candidates/matched_ultrafeedback_review_20261124_v1"
SOURCE = DATA / "candidate_materials.jsonl"
MANIFEST = DATA / "manifest.json"
OUT = ROOT / "outputs/data_audits/ultrafeedback_direct_ai_review_20261124_v2"
SEED = "ultrafeedback-direct-review-20261124-v1"
CATEGORIES = ("ultrachat", "evol_instruct", "sharegpt")
GROUPS_PER_CATEGORY = 2
COMPLETIONS_PER_GROUP = 2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(*parts):
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def main():
    before = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in (SOURCE, MANIFEST)}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if digest(SOURCE) != manifest["output_sha256"][SOURCE.name]:
        raise ValueError("candidate file changed")
    eligible, counts, seen = {c: [] for c in CATEGORIES}, Counter(), set()
    with SOURCE.open(encoding="utf-8") as stream:
        for line in stream:
            material = json.loads(line)
            mid = material["material_id"]
            if mid in seen:
                raise ValueError("duplicate material ID")
            seen.add(mid)
            variants = sorted(material["source_variants"], key=lambda x: x["sample_id"])
            categories = {v["source"].get("source_category") for v in variants}
            if len(categories) != 1 or not categories.issubset(set(CATEGORIES)):
                counts["mixed_or_unknown_category_groups"] += 1
                continue
            category = next(iter(categories))
            variant = variants[0]
            instruction = variant["input"].get("original_instruction")
            if not isinstance(instruction, str) or not instruction.strip():
                counts["missing_instruction"] += 1
                continue
            choices, response_seen = [], set()
            for item in variant.get("original_completions_and_annotations", []):
                response, critique = item.get("response"), item.get("critique")
                if not isinstance(response, str) or not isinstance(critique, str) or len(response.strip()) < 20 or len(critique.strip()) < 20:
                    continue
                response_hash = hashlib.sha256(response.encode("utf-8")).hexdigest()
                if response_hash in response_seen:
                    continue
                response_seen.add(response_hash)
                model = str(item.get("model") or "unknown_model")
                choices.append((rank(SEED, mid, model, response_hash), model, response_hash, item))
            if len(choices) < COMPLETIONS_PER_GROUP:
                counts["fewer_than_two_distinct_critiqued_completions"] += 1
                continue
            choices.sort(key=lambda x: (x[0], x[1], x[2]))
            eligible[category].append((rank(SEED, category, mid), mid, variant, choices))
    selected = []
    for category in CATEGORIES:
        eligible[category].sort(key=lambda x: (x[0], x[1]))
        if len(eligible[category]) < GROUPS_PER_CATEGORY:
            raise ValueError("not enough eligible groups: " + category)
        for order_hash, mid, variant, choices in eligible[category][:GROUPS_PER_CATEGORY]:
            outputs = []
            for completion_hash, model, response_hash, item in choices[:COMPLETIONS_PER_GROUP]:
                outputs.append({"completion_rank_sha256": completion_hash, "model": model,
                    "response_sha256": response_hash, "response": item["response"],
                    "critique": item["critique"], "upstream_custom_system_prompt": item.get("custom_system_prompt"),
                    "upstream_principle": item.get("principle"), "upstream_overall_score": item.get("overall_score"),
                    "upstream_fine_grained_score": item.get("fine-grained_score")})
            selected.append({"material_id": mid, "source_category": category, "group_rank_sha256": order_hash,
                "source_sample_id": variant["sample_id"], "source": variant["source"],
                "original_instruction": variant["input"]["original_instruction"],
                "selected_completions": outputs, "review_status": "pending_direct_ai_review",
                "training_approval": False})
    OUT.mkdir(parents=True, exist_ok=False)
    pack = OUT / "review_pack.jsonl"
    with pack.open("x", encoding="utf-8", newline="\n") as output:
        for row in selected:
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    after = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in (SOURCE, MANIFEST)}
    if before != after:
        raise RuntimeError("input changed during selection")
    result = {"status": "review_pack_only_not_approved", "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED, "eligible_groups_by_source_category": {k: len(v) for k, v in eligible.items()},
        "selected_groups_by_source_category": {k: GROUPS_PER_CATEGORY for k in CATEGORIES},
        "selected_group_count": len(selected), "selected_completion_count": len(selected) * COMPLETIONS_PER_GROUP,
        "filter_counts": dict(counts), "inputs_sha256": before, "pack_sha256": digest(pack),
        "script_sha256": digest(Path(__file__)),
        "limits": ["Stratified small diagnostic selection, not a random sample of all public data.",
            "For multiple variants the lexicographically smallest sample ID is used; only two completions are sampled.",
            "v1 omitted per-completion custom system prompts; v2 retains them, while the original critique prompt remains unknown.",
            "Upstream scores and critiques are weak labels and can conflict with task and response.",
            "Rights, semantic quality, near duplicates and a Change target remain unverified."]}
    (OUT / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

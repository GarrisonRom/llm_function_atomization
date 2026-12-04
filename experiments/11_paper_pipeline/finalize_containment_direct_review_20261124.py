#!/usr/bin/env python3
"""Attach direct AI observations to selected new exact-containment clues."""
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "outputs/data_audits/paper_dev_cross_input_containment_20261124_v1"
PREVIOUS = ROOT / "outputs/data_audits/paper_dev_cross_input_overlap_20261124_v1"
CASES = {
    ("0c9a34b974bb6075", "817ce6f8dbe8690c"):
        "开发侧是一组关于古埃及的题目，训练侧出现其中一条完整具体问题。任务轮次和功能可能不同，不能据此认定参考答案泄漏。",
    ("0c9a34b974bb6075", "b58a988b8e381c9b"):
        "同一开发题目列表与上述训练对话还共享另一条完整具体问题；这两条线索不应计为两个开发材料组。",
    ("24c481bbf45d7b0d", "932f6a90dc966053"):
        "训练材料完整嵌在开发侧较长的生成式人工智能说明文字中；任务不同可能仍使用共享材料，不能声称目标答案泄漏。",
    ("34271196b41788bf", "9937dfe1c7edefb4"):
        "开发侧电商平台代码请求完整出现在训练侧请求中，训练侧额外带有界面文字；需要作为相关材料组处理，功能与目标未必相同。",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((DIR / "manifest.json").read_text(encoding="utf-8"))
    clues = DIR / "clues.jsonl.gz"
    if manifest["clues_sha256"] != digest(clues):
        raise ValueError("containment clues changed")
    with gzip.open(PREVIOUS / "clues.jsonl.gz", "rt", encoding="utf-8") as stream:
        old = {(r["development_text_sha256"], r["protected_text_sha256"]) for r in map(json.loads, stream)}
    previous_groups = json.loads((PREVIOUS / "reviewed_quarantine_candidates.json").read_text(encoding="utf-8"))["groups"]
    old_group_ids = {r["development_material_group_id"] for r in previous_groups}
    matches = defaultdict(list)
    with gzip.open(clues, "rt", encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            for pair in CASES:
                if row["development_text_sha256"].startswith(pair[0]) and row["protected_text_sha256"].startswith(pair[1]):
                    matches[pair].append(row)
    if set(matches) != set(CASES) or any(len(v) != 1 for v in matches.values()):
        raise ValueError("reviewed pair prefix missing or ambiguous")
    result, group_ids, answer_ids = [], set(), set()
    for pair, observation in CASES.items():
        row = matches[pair][0]
        if ((row["development_text_sha256"], row["protected_text_sha256"]) in old or
                row["high_frequency_in_development_ge_10_answers"]):
            raise ValueError("case is not a new non-high-frequency clue")
        sft = [loc for loc in row["protected_locations"] if loc["pool"] == "sft_selected"]
        if not sft:
            raise ValueError("case does not involve selected SFT data")
        for loc in row["development_locations"]:
            if loc["material_group_id"] in old_group_ids:
                raise ValueError("reviewed group was already in earlier quarantine")
            group_ids.add(loc["material_group_id"])
            answer_ids.add(loc["sample_id"])
        result.append({"development_text_sha256": row["development_text_sha256"],
            "protected_text_sha256": row["protected_text_sha256"], "relation": row["relation"],
            "development_locations": row["development_locations"], "selected_sft_locations": sft,
            "direct_ai_observation": observation})
    if len(group_ids) != 3 or len(answer_ids) != 4:
        raise ValueError("reviewed group or answer count unexpectedly changed")
    output = {"status": "direct_ai_review_only_not_leakage_verdict", "created_utc": datetime.now(timezone.utc).isoformat(),
        "clues_sha256": digest(clues), "previous_jaccard_clues_sha256": digest(PREVIOUS / "clues.jsonl.gz"),
        "previous_review_sha256": digest(PREVIOUS / "reviewed_quarantine_candidates.json"),
        "script_sha256": digest(Path(__file__)), "clue_pairs": result,
        "new_development_material_groups": sorted(group_ids), "new_development_answers": sorted(answer_ids),
        "new_group_count": len(group_ids), "new_answer_count": len(answer_ids),
        "action": "Keep all frozen records and outputs; mark these groups as additional posthoc sensitivity-analysis candidates.",
        "limitations": ["Direct AI review is not independently verified ground truth.",
            "The previous and this scan cover only specified input fields; more overlaps may remain.",
            "Exact material overlap does not establish target-answer leakage.",
            "No records were deleted or repartitioned."]}
    path = DIR / "reviewed_new_containment_candidates.json"
    if path.exists():
        raise FileExistsError("refusing to overwrite review")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "groups": len(group_ids), "answers": len(answer_ids),
                      "review_sha256": digest(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

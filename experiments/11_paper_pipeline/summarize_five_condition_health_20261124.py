#!/usr/bin/env python3
"""Validate and summarize all five paired generation conditions.

This stage is deliberately non-semantic: it checks pairing, completeness,
output truncation, empty answers, repetition diagnostics, and teacher-forced
reference PPL.  It does not assign task success labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata


ROOT = Path(__file__).resolve().parents[2]
EXPECTED_MODES = ("ordinary", "joint", "structure_only", "matched_random", "other_function")
OPERATIONS = ("produce", "judge", "choose", "change")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def repetition_ratio(text: str) -> float | None:
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    if len(normalized) < 64:
        return None
    grams = [normalized[i : i + 4] for i in range(len(normalized) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid_json:{path}:{line_number}") from exc
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--risk-summary", default="")
    args = ap.parse_args()

    generation = ROOT / args.generation_dir
    output = ROOT / args.output_dir
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    status_path = output / "status.json"
    atomic_json(status_path, {"status": "validating", "updated_utc": datetime.now(timezone.utc).isoformat()})

    result_path = generation / "result.json"
    selection_path = generation / "selection.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("status") != "complete":
        raise ValueError("generation_result_not_complete")
    modes = tuple(result.get("completed_modes", []))
    if modes != EXPECTED_MODES:
        raise ValueError(f"unexpected_completed_modes:{modes}")
    sample_count = int(result["sample_count_per_mode"])
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected_ids = {row["sample_id"] for row in selection["rows"]}
    if len(selected_ids) != sample_count:
        raise ValueError("selection_ids_not_unique_or_count_mismatch")
    if digest(selection_path) != result["selection_sha256"]:
        raise ValueError("selection_sha256_mismatch")

    datasets: dict[str, dict[str, dict]] = {}
    file_hashes: dict[str, str] = {}
    for mode in modes:
        path = generation / f"{mode}.jsonl"
        if digest(path) != result["files"][mode]:
            raise ValueError(f"generation_file_sha256_mismatch:{mode}")
        rows = load_rows(path)
        if len(rows) != sample_count:
            raise ValueError(f"row_count_mismatch:{mode}:{len(rows)}")
        by_id = {row["sample_id"]: row for row in rows}
        if len(by_id) != len(rows) or set(by_id) != selected_ids:
            raise ValueError(f"sample_id_pairing_mismatch:{mode}")
        if any(row.get("mode") != mode for row in rows):
            raise ValueError(f"mode_field_mismatch:{mode}")
        datasets[mode] = by_id
        file_hashes[mode] = digest(path)

    anchor = datasets[modes[0]]
    for sample_id in selected_ids:
        for mode in modes[1:]:
            row = datasets[mode][sample_id]
            if (row.get("operation") != anchor[sample_id].get("operation") or
                    row.get("material_group_id") != anchor[sample_id].get("material_group_id")):
                raise ValueError(f"paired_metadata_mismatch:{sample_id}:{mode}")

    risk_groups: set[str] = set()
    if args.risk_summary:
        risk_path = ROOT / args.risk_summary
        if risk_path.exists():
            risk_groups = set(json.loads(risk_path.read_text(encoding="utf-8"))
                              .get("selected_sft_overlap_candidate_development_groups", []))

    aggregates: dict[str, dict] = {}
    for subset_name, subset_ids in (("all", selected_ids),
                                    ("excluding_risk_groups", {
                                        sid for sid in selected_ids
                                        if anchor[sid].get("material_group_id") not in risk_groups
                                    })):
        for mode in modes:
            for operation in (*OPERATIONS, "all_operations"):
                rows = [datasets[mode][sid] for sid in sorted(subset_ids)
                        if operation == "all_operations" or datasets[mode][sid].get("operation") == operation]
                if not rows:
                    continue
                ratios = [repetition_ratio(str(row.get("answer", ""))) for row in rows]
                eligible = [x for x in ratios if x is not None]
                nll = sum(float(row["reference_token_nll_sum_including_eos"]) for row in rows)
                tokens = sum(int(row["reference_target_tokens_including_eos"]) for row in rows)
                if tokens <= 0 or not math.isfinite(nll):
                    raise ValueError(f"invalid_reference_nll:{mode}:{operation}")
                high_repeat = sum(value >= 0.5 for value in eligible)
                aggregates[f"{subset_name}/{mode}/{operation}"] = {
                    "answers": len(rows),
                    "material_groups": len({row["material_group_id"] for row in rows}),
                    "empty_count": sum(not str(row.get("answer", "")).strip() for row in rows),
                    "output_limit_count": sum(bool(row["calls"][0]["max_output_reached"]) for row in rows),
                    "repetition_eligible_answers": len(eligible),
                    "repetition_ratio_at_least_0_5_count": high_repeat,
                    "reference_nll_sum_including_eos": nll,
                    "reference_target_tokens_including_eos": tokens,
                    "reference_ppl": math.exp(nll / tokens),
                }

    summary = {
        "status": "complete_nonsemantic_health_snapshot",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "generation_directory": str(generation.relative_to(ROOT)),
        "modes": list(modes),
        "sample_count_per_mode": sample_count,
        "total_answers": sample_count * len(modes),
        "risk_group_count": len(risk_groups),
        "selection_sha256": digest(selection_path),
        "mode_file_sha256": file_hashes,
        "aggregates": aggregates,
        "interpretation": {
            "reference_ppl": "teacher-forced fit to the supplied reference; not task success",
            "repetition": "NFKC-normalized consecutive character 4-gram heuristic; not semantic quality",
            "independence": "paired sample IDs and material groups; overlapping spans are not treated as independent",
        },
        "limitations": [
            "This snapshot does not judge semantic correctness.",
            "AI contract scoring is a separate later stage.",
            "Risk-group exclusion is a sensitivity view, not automatic deletion or decontamination.",
        ],
    }
    atomic_json(output / "summary.json", summary)
    atomic_json(status_path, {"status": "complete", "total_answers": sample_count * len(modes),
                              "updated_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"status": summary["status"], "total_answers": summary["total_answers"],
                      "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()

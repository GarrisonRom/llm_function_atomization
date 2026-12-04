#!/usr/bin/env python3
"""Snapshot completed generation arms and compute non-semantic diagnostics."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
GEN = BASE / "intervention_development_generation_ari06_20261124_v1"
REVIEW = ROOT / "outputs/data_audits/paper_existing_clues_review_packets_20261124_v1/direct_ai_text_pair_review_summary.json"
OUT = BASE / "generation_health_snapshot_20261124_v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def repetition_4gram(text):
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    if len(text) < 64:
        return None
    grams = [text[i:i+4] for i in range(len(text)-3)]
    return 1.0 - len(set(grams)) / len(grams)


def main():
    status = json.loads((GEN / "status.json").read_text(encoding="utf-8"))
    modes = status["completed_modes"]
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("no unique completed generation arms")
    selection = json.loads((GEN / "selection.json").read_text(encoding="utf-8"))
    ids = {x["sample_id"] for x in selection["rows"]}
    if len(ids) != selection["sample_count"]:
        raise ValueError("selection contains duplicate sample IDs")
    risk_groups = set(json.loads(REVIEW.read_text(encoding="utf-8"))["selected_sft_overlap_candidate_development_groups"])
    datasets, hashes = {}, {}
    for mode in modes:
        path = GEN / (mode + ".jsonl")
        before = digest(path)
        rows = [json.loads(x) for x in path.open(encoding="utf-8")]
        if before != digest(path) or len(rows) != len(ids) or {r["sample_id"] for r in rows} != ids:
            raise ValueError("completed arm is incomplete, changed or not paired: " + mode)
        if len({r["sample_id"] for r in rows}) != len(rows) or any(r["mode"] != mode for r in rows):
            raise ValueError("duplicate or incorrect mode")
        datasets[mode] = {r["sample_id"]:r for r in rows}
        hashes[mode] = before
    reference = datasets[modes[0]]
    for sid in ids:
        for mode in modes[1:]:
            if (datasets[mode][sid]["material_group_id"] != reference[sid]["material_group_id"] or
                datasets[mode][sid]["operation"] != reference[sid]["operation"]):
                raise ValueError("paired sample metadata disagree")
    excluded_ids = {sid for sid in ids if reference[sid]["material_group_id"] in risk_groups}
    all_groups = {reference[s]["material_group_id"] for s in ids}
    aggregates = {}
    for subset, keep in (("all", ids), ("excluding_8_candidate_groups", ids-excluded_ids)):
        for mode in modes:
            for op in ("produce", "judge", "choose", "change", "all_operations"):
                selected = [datasets[mode][sid] for sid in sorted(keep)
                            if op == "all_operations" or datasets[mode][sid]["operation"] == op]
                if not selected:
                    continue
                repetitions = [repetition_4gram(r["answer"]) for r in selected]
                eligible = [v for v in repetitions if v is not None]
                nll = sum(float(r["reference_token_nll_sum_including_eos"]) for r in selected)
                tokens = sum(int(r["reference_target_tokens_including_eos"]) for r in selected)
                if tokens <= 0 or not math.isfinite(nll):
                    raise ValueError("invalid reference NLL")
                truncated = sum(bool(r["calls"][0]["max_output_reached"]) for r in selected)
                empty = sum(not r["answer"].strip() for r in selected)
                high_repeat = sum(v >= .5 for v in eligible)
                aggregates[f"{subset}/{mode}/{op}"] = {
                    "answers":len(selected), "material_groups":len({r["material_group_id"] for r in selected}),
                    "empty_count":empty, "empty_fraction":empty/len(selected),
                    "output_limit_count":truncated, "output_limit_fraction":truncated/len(selected),
                    "character_4gram_repetition_eligible_answers":len(eligible),
                    "character_4gram_repeat_ratio_at_least_0_5_count":high_repeat,
                    "character_4gram_repeat_ratio_at_least_0_5_fraction":None if not eligible else high_repeat/len(eligible),
                    "reference_nll_sum_including_eos":nll, "reference_target_tokens_including_eos":tokens,
                    "reference_ppl":math.exp(nll/tokens)}
    OUT.mkdir(parents=True, exist_ok=False)
    result = {"status":"complete_diagnostic_snapshot_not_task_scoring", "created_utc":datetime.now(timezone.utc).isoformat(),
        "modes_completed_at_snapshot":modes, "paired_answers_per_mode":len(ids), "material_groups":len(all_groups),
        "sensitivity_posthoc_candidate_groups_total":len(risk_groups), "sensitivity_excluded_answers":len(excluded_ids),
        "sensitivity_excluded_selected_groups":len({reference[s]["material_group_id"] for s in excluded_ids}),
        "source_status_at_snapshot":status, "mode_file_sha256":hashes, "selection_sha256":digest(GEN/"selection.json"),
        "review_summary_sha256":digest(REVIEW), "script_sha256":digest(Path(__file__)),
        "definitions":{"empty":"decoded answer.strip() is empty; denominator all selected answers",
          "output_limit":"calls[0].max_output_reached; denominator all selected answers",
          "repetition":"NFKC + whitespace collapse; if >=64 Unicode characters, ratio=1-distinct consecutive character 4-grams/total character 4-gram occurrences; high if ratio>=0.5; denominator eligible answers only; heuristic, not correctness",
          "reference_ppl":"exp(sum reference_token_nll_sum_including_eos / sum reference_target_tokens_including_eos)",
          "independence":"paired answer IDs; multiple answers may share material; no significance tests"},
        "aggregates":aggregates,
        "limitations":["Three completed modes at snapshot; remaining modes excluded until complete.",
          "Decoded-text repetition heuristic can flag useful repetition and miss other failures; this is not a semantic grade.",
          "8 excluded groups are posthoc candidates from restricted input scans; this is not full decontamination.",
          "Teacher-forced PPL uses references including EOS; it is not a task-success metric.",
          "Task contract, multi-answer acceptability, evidence and reasoning scoring remain uncalibrated."]}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k != "aggregates"},ensure_ascii=False))


if __name__ == "__main__":
    main()

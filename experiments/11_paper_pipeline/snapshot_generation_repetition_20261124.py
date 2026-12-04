#!/usr/bin/env python3
"""Snapshot exploratory answer prefixes and describe repeated token 4-grams."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
IN = BASE / "intervention_development_generation_ari06_20261124_v1/ordinary.jsonl"
MODEL = ROOT / "models/base/qwen3_1_7b"
OUT = BASE / "ordinary_generation_repetition_snapshot_20261124_v1"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    before = {p.name: digest(p) for p in (MODEL / "tokenizer.json", MODEL / "tokenizer_config.json")}
    before["script"] = digest(Path(__file__))
    # The live file is append-only. Freeze the byte prefix ending at a newline;
    # an incomplete trailing line, if any, is not included in the snapshot.
    data = IN.read_bytes()
    end = data.rfind(b"\n")
    if end < 0:
        raise ValueError("no complete lines available")
    data = data[:end + 1]
    raw_lines = data.splitlines()
    rows = [json.loads(line) for line in raw_lines]
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("empty or duplicate sample snapshot")
    if any(r["mode"] != "ordinary" or len(r["calls"]) != 1 for r in rows):
        raise ValueError("unexpected generation mode or call structure")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "generation_prefix_snapshot.jsonl").write_bytes(data)
    metrics, groups = [], defaultdict(list)
    for row, raw in zip(rows, raw_lines):
        tokens = tokenizer.encode(row["answer"], add_special_tokens=False)
        ngrams = [tuple(tokens[j:j+4]) for j in range(len(tokens) - 3)]
        repeated = (1 - len(set(ngrams)) / len(ngrams)) if ngrams else None
        metric = {"sample_id": row["sample_id"], "operation": row["operation"],
                  "material_group_id": row["material_group_id"],
                  "original_record_line_sha256": hashlib.sha256(raw).hexdigest(),
                  "stored_generated_token_count": row["calls"][0]["output_tokens"],
                  "retokenized_answer_token_count": len(tokens),
                  "max_output_reached": row["calls"][0]["max_output_reached"],
                  "empty_final_answer": row["empty_final_answer"],
                  "repeated_4gram_fraction": repeated}
        metrics.append(metric)
        groups[row["operation"]].append(metric)
    out = OUT / "per_answer_metrics.jsonl"
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for row in metrics:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    summaries = {}
    for operation, items in groups.items():
        by_cap = {}
        for flag in (False, True):
            subset = [r for r in items if r["max_output_reached"] == flag]
            scores = [r["repeated_4gram_fraction"] for r in subset if r["repeated_4gram_fraction"] is not None]
            by_cap[str(flag).lower()] = {"answers": len(subset), "defined_4gram_scores": len(scores),
                "median_repeated_4gram_fraction": statistics.median(scores) if scores else None,
                "answers_repeated_4gram_fraction_ge_0_5": sum(x >= 0.5 for x in scores)}
        summaries[operation] = {"answers": len(items), "material_groups": len({r["material_group_id"] for r in items}),
            "max_output_reached": sum(r["max_output_reached"] for r in items),
            "empty_answers": sum(r["empty_final_answer"] for r in items), "by_max_output_reached": by_cap}
    after = {p.name: digest(p) for p in (MODEL / "tokenizer.json", MODEL / "tokenizer_config.json")}
    if any(before[k] != after[k] for k in after):
        raise ValueError("tokenizer changed during snapshot")
    summary = {"status": "complete_exploratory_snapshot_not_quality_score", "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_answers": len(rows), "operations": summaries, "source_prefix_sha256": hashlib.sha256(data).hexdigest(),
        "per_answer_metrics_sha256": digest(out), "inputs_sha256": before,
        "limits": ["Snapshot is a sequential prefix, not a random or complete condition sample.",
            "Decoded text is retokenized with add_special_tokens=False; this is not necessarily the original token sequence.",
            "Repeated 4-grams can be legitimate, and low repetition does not guarantee correctness.",
            "The 0.5 cutoff is descriptive, not calibrated as a quality or looping classifier.",
            "Each row is an answer; answers within a material group are not independent.",
            "Generated-token cap is an indicator of stopping at a limit, not proof of semantic incompleteness."]}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a small reference-blind assistant audit of generated training answers."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", required=True, choices=("produce", "judge", "choose", "change"))
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    source = OUTPUT / "nlft_data" / args.operation / "examples.jsonl"
    source_bytes = source.read_bytes()
    rows = [json.loads(line) for line in source_bytes.splitlines()]
    ranked = sorted(rows, key=lambda x: hashlib.sha256(("codex-blind-audit-v1|" + x["sample_id"]).encode()).hexdigest())
    dest = OUTPUT / "codex_blind_audit" / args.operation
    if dest.exists():
        raise FileExistsError(dest)
    if not 1 <= args.count <= len(ranked):
        raise ValueError("Invalid audit count")
    dest.mkdir(parents=True)
    path = dest / "blind_queue.jsonl"
    with path.open("x", encoding="utf8", newline="\n") as handle:
        for row in ranked[:args.count]:
            visible = {key: row[key] for key in ("sample_id", "task_kind", "instruction", "output")}
            handle.write(json.dumps(visible, ensure_ascii=False) + "\n")
    manifest = {"status": "prepared", "operation": args.operation, "count": args.count,
                "selection": "sha256('codex-blind-audit-v1|' + sample_id); first N",
                "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
                "queue_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "visible_fields": ["sample_id", "task_kind", "instruction", "output"],
                "limitations": ["Assistant audit is not independent human review.",
                                "A small sample cannot establish overall feedback quality."]}
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()

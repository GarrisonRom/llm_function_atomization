#!/usr/bin/env python3
"""Select ANLI validation answers for an evidence-based blind assistant audit.

Only the instruction and generated response appear in the queue; reference
labels and automatic score fields are not exposed to the auditor.
"""
import hashlib
import json
from pathlib import Path

root = Path.cwd()
out = root / "outputs/experiments/scale_four_operations_v0_1"
data = out / "data/judge_candidate_validation.jsonl"
predictions = out / "evaluation/judge/sft/predictions.jsonl"
destination = out / "codex_blind_audit/judge_anli_dev_sft_v0_1"
if destination.exists():
    raise FileExistsError(destination)
examples = {x["sample_id"]: x for x in (json.loads(line) for line in data.open(encoding="utf8"))}
answers = [json.loads(line) for line in predictions.open(encoding="utf8")]
answers = [x for x in answers if x["task_kind"] == "anli_judge"]
answers.sort(key=lambda x: hashlib.sha256(("judge-anli-rationale-audit-v1|" + x["sample_id"]).encode()).hexdigest())
count = 8
if len(answers) < count or len({x["sample_id"] for x in answers}) != len(answers):
    raise ValueError("Insufficient or duplicate ANLI predictions")
destination.mkdir(parents=True)
queue = destination / "blind_queue.jsonl"
with queue.open("x", encoding="utf8", newline="\n") as handle:
    for answer in answers[:count]:
        example = examples[answer["sample_id"]]
        row = {"sample_id": answer["sample_id"], "instruction": example["instruction"],
               "response": answer["final_output"]}
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("BLIND_AUDIT_ROW", json.dumps(row, ensure_ascii=False), flush=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {"status": "prepared", "count": count, "operation": "judge", "task": "anli_judge",
            "split": "candidate_validation", "condition": "sft",
            "selection": "first 8 by sha256('judge-anli-rationale-audit-v1|' + sample_id)",
            "data_sha256": sha(data), "predictions_sha256": sha(predictions), "queue_sha256": sha(queue),
            "visible_fields": ["sample_id", "instruction", "response"],
            "limitations": ["Assistant judgments are not independent human review.",
                            "Development set; an eight-example audit cannot estimate population quality reliably.",
                            "ANLI can contain ambiguous or contested inferences."]}
(destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
print("BLIND_AUDIT_PREPARED", json.dumps(manifest), flush=True)

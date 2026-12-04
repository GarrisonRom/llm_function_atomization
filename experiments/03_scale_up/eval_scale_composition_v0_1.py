#!/usr/bin/env python3
"""Evaluate registered Judge→Choose flow on frozen table validation data."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src/assembly"))
import eval_scale_v0_1 as e
from skill_registry_v0_2 import DEFAULT_SKILLS

OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
DEST = OUTPUT / "skill_composition"


def make_preflight(row):
    case = row["context"]["case"]
    values = [(c, field, c[field]) for c in case["candidates"] for field in
              (case["fields"]["cost"], case["fields"]["minimum"], case["fields"]["maximum"]) if c[field] is not None]
    if len(values) < 4: return None
    statements, items = [], []
    for i, (candidate, field, actual) in enumerate(values[:4]):
        claimed = actual + (1 if i % 2 else 0)
        item_id = f"s{i + 1}"
        statements.append({"item_id": item_id, "text": f"Candidate {candidate['id']} has {field} equal to {claimed}."})
        items.append({"item_id": item_id, "label": "supported" if claimed == actual else "contradicted",
                      "evidence": {"candidate_id": candidate["id"], "field": field, "observed": actual}})
    table = "\n".join(" ".join([c["id"]] + [f"{k}={'null' if v is None else v}" for k, v in c.items() if k != "id"])
                      for c in case["candidates"])
    prompt = ("For each statement, compare it with the table. A missing value is unknown. For every statement return one line: "
              "ITEM|LABEL|CANDIDATE.FIELD|VALUE|EXPLANATION. Use labels supported, contradicted, or insufficient_information; "
              "use null for a missing value. Add one short explanation based on the cited value to each line. Return only the four lines.\nTable:\n"
              + table + "\nStatements:\n" + "\n".join(s["item_id"] + ": " + s["text"] for s in statements))
    return {"sample_id": row["sample_id"] + ":preflight", "task_kind": "table_judge", "instruction": prompt,
            "context": {"case": case, "items": items, "statements": statements}}


def choose(model, tok, rows, guidance, cfg):
    jobs = [{"messages": [{"role": "user", "content": "Skill: " + guidance + "\n\n" + r["instruction"]}]} for r in rows]
    first = e.generate(model, tok, jobs, cfg)
    pending = []; indexes = []
    for i, (row, output) in enumerate(zip(rows, first, strict=True)):
        valid, feedback = e.skill_check(row, output["text"])
        if not valid:
            indexes.append(i)
            pending.append({"messages": jobs[i]["messages"] + [{"role": "assistant", "content": output["text"]},
                {"role": "user", "content": "Check feedback: " + feedback + " Reconsider and return the requested output only."}]})
    retries = e.generate(model, tok, pending, cfg) if pending else []
    retry_map = dict(zip(indexes, retries, strict=True))
    records = []
    for i, (row, initial) in enumerate(zip(rows, first, strict=True)):
        final = retry_map.get(i, initial); valid = e.skill_check(row, final["text"])[0]
        records.append({"sample_id": row["sample_id"], "status": "verified" if valid else "needs_review",
            "verified_output": final["text"] if valid else None, "raw_output": final["text"],
            "retry_used": i in retry_map, "proxy_success": e.score(row, final["text"])["proxy_success"]})
    return records, list(first) + list(retries)


def sums(records, generations):
    return {"n": len(records), "verified": sum(x["status"] == "verified" for x in records),
        "needs_review": sum(x["status"] == "needs_review" for x in records),
        "verified_proxy_success": sum(x["status"] == "verified" and x["proxy_success"] for x in records),
        "model_generations": len(generations), "input_tokens": sum(x["input_tokens"] for x in generations),
        "output_tokens": sum(x["output_tokens"] for x in generations)}


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    cfg = json.loads(e.CONFIG.read_text(encoding="utf8"))
    source = OUTPUT / "data/choose_candidate_validation.jsonl"
    manifest = json.loads((OUTPUT / "data/manifest.json").read_text(encoding="utf8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != manifest["files"][source.name]["sha256"]:
        raise ValueError("Validation hash mismatch")
    judge_skill, choose_skill = DEFAULT_SKILLS.compose(["judge_table_evidence", "choose_constrained"])
    raw = [json.loads(line) for line in source.open(encoding="utf8")]
    selected = [(r, make_preflight(r)) for r in raw if r["task_kind"] == "table_choice"]
    selected = [(r, j) for r, j in selected if j is not None]
    if not selected: raise ValueError("No eligible table cases")
    tok = AutoTokenizer.from_pretrained(ROOT / cfg["model"], local_files_only=True, padding_side="left")
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(ROOT / cfg["model"], local_files_only=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    choose_path = OUTPUT / "adapters/choose/sft/adapter"
    judge_path = OUTPUT / "adapters/judge/sft/adapter"
    model = PeftModel.from_pretrained(base, choose_path, is_trainable=False).eval()
    direct, direct_calls = choose(model, tok, [r for r, _ in selected], choose_skill.guidance, cfg)
    base = model.unload().eval()
    model = PeftModel.from_pretrained(base, judge_path, is_trainable=False).eval()
    jobs = [{"messages": [{"role": "user", "content": "Skill: " + judge_skill.guidance + "\n\n" + j["instruction"]}]} for _, j in selected]
    judgments = e.generate(model, tok, jobs, cfg)
    eligible = []
    for (row, judge_row), result in zip(selected, judgments, strict=True):
        if e.skill_check(judge_row, result["text"])[0]:
            enriched = dict(row); enriched["instruction"] += "\nVerified preflight judgments:\n" + result["text"]
            eligible.append(enriched)
    base = model.unload().eval()
    model = PeftModel.from_pretrained(base, choose_path, is_trainable=False).eval()
    chosen, choose_calls = choose(model, tok, eligible, choose_skill.guidance, cfg)
    by_id = {r["sample_id"]: r for r in chosen}; combined = []
    for (row, judge_row), judgment in zip(selected, judgments, strict=True):
        result = by_id.get(row["sample_id"], {"sample_id": row["sample_id"], "status": "needs_review",
                   "verified_output": None, "raw_output": None, "retry_used": False, "proxy_success": False})
        result["judge_output"] = judgment["text"]
        result["judge_preflight_pass"] = e.skill_check(judge_row, judgment["text"])[0]
        combined.append(result)
    metrics = {"status": "complete", "split": "candidate_validation", "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "registry_names": [judge_skill.name, choose_skill.name], "preflight_pass": len(eligible),
        "direct": sums(direct, direct_calls), "combined": sums(combined, judgments + choose_calls),
        "limitations": ["Preflight statements are synthesized from the input and checked by a deterministic program.",
                        "The selection checker calculates the answer from the supplied table.",
                        "Rationale text is required but semantic quality is not assessed.",
                        "This fixed two-step flow is not a general production router."]}
    DEST.mkdir(parents=True)
    for name, records in (("direct", direct), ("combined", combined)):
        with (DEST / f"{name}_predictions.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for r in records: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (DEST / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("SCALE_COMPOSITION_COMPLETE", json.dumps(metrics), flush=True)


if __name__ == "__main__": main()

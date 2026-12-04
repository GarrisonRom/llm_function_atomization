#!/usr/bin/env python3
"""Resume scaled validation on one GPU, preserving every partial artifact."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUTPUT = ROOT / "outputs/experiments/scale_four_operations_v0_1"
OPS = ("produce", "judge", "choose", "change")


def verify(done, allowed=("complete",)):
    if not done.exists():
        return False
    result = json.loads(done.read_text(encoding="utf8"))
    if result.get("status") not in allowed:
        raise ValueError(f"Unexpected status in {done}: {result.get('status')}")
    return True


def preserve_partial(destination, label):
    if not destination.exists():
        return
    if not destination.resolve().is_relative_to(OUTPUT.resolve()):
        raise ValueError("Partial output is outside the experiment root")
    archive_root = OUTPUT / "interrupted"
    archive_root.mkdir(parents=True, exist_ok=True)
    archive = archive_root / f"{time.strftime('%Y%m%dT%H%M%S')}_{label}_{uuid.uuid4().hex[:8]}"
    if archive.exists():
        raise FileExistsError(archive)
    os.rename(destination, archive)
    print("PRESERVED_PARTIAL", str(destination), str(archive), flush=True)


def run(op, label, script, args, done, destination=None):
    if verify(done):
        print("RESUME_REUSE", op, label, flush=True)
        return
    if destination is not None:
        preserve_partial(destination, f"{op}_{label}")
    print("RESUME_START", op, label, flush=True)
    result = subprocess.run([sys.executable, "-u", str(HERE / script), *args], cwd=ROOT)
    if result.returncode:
        raise RuntimeError(f"{op}/{label} exited with {result.returncode}")
    if not verify(done):
        raise RuntimeError(f"{op}/{label} did not write {done}")
    print("RESUME_FINISHED", op, label, flush=True)


def main():
    for op in OPS:
        base_eval = OUTPUT / "evaluation" / op
        for condition in ("base", "base_skill", "sft", "sft_skill"):
            dest = base_eval / condition
            run(op, f"evaluate_{condition}", "eval_scale_v0_1.py",
                ["--operation", op, "--conditions", condition], dest / "metrics.json", dest)
        nlft_data = OUTPUT / "nlft_data" / op
        run(op, "nlft_feedback", "build_scale_nlft_feedback_v0_1.py", ["--operation", op],
            nlft_data / "manifest.json", nlft_data)
        for method in ("nlft_matched_sft", "nlft_auto"):
            dest = OUTPUT / "adapters" / op / method
            run(op, method, "train_scale_nlft_v0_1.py", ["--operation", op, "--method", method],
                dest / "result.json", dest)
            result = base_eval / method
            run(op, "evaluate_" + method, "eval_scale_pairs_v0_1.py",
                ["--operation", op, "--methods", method], result / "metrics.json", result)
        for method in ("pair_sft", "pair_dpo"):
            dest = OUTPUT / "adapters" / op / method
            run(op, method, "train_scale_pairs_v0_1.py", ["--operation", op, "--method", method],
                dest / "result.json", dest)
            result = base_eval / method
            run(op, "evaluate_" + method, "eval_scale_pairs_v0_1.py",
                ["--operation", op, "--methods", method], result / "metrics.json", result)
        for method in ("rule_rl_sft", "rule_rl"):
            dest = OUTPUT / "adapters" / op / method
            run(op, method, "train_scale_rule_rl_v0_1.py", ["--operation", op, "--method", method],
                dest / "result.json", dest)
            result = base_eval / method
            run(op, "evaluate_" + method, "eval_scale_pairs_v0_1.py",
                ["--operation", op, "--methods", method], result / "metrics.json", result)
    dest = OUTPUT / "skill_composition"
    run("all", "composition", "eval_scale_composition_v0_1.py", [], dest / "metrics.json", dest)
    summary = OUTPUT / "summary_candidate_validation_v0_1.json"
    run("all", "summary", "summarize_scale_v0_1.py", ["--split", "candidate_validation"], summary)
    print("SCALE_VALIDATION_RESUMED_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

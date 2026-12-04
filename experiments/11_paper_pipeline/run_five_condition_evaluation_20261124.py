#!/usr/bin/env python3
"""Run health validation, then five-condition AI contract review, with status logs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]


def atomic(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generation-dir", required=True)
    ap.add_argument("--review-config", required=True)
    ap.add_argument("--risk-summary", default="outputs/data_audits/paper_existing_clues_review_packets_20261124_v1/direct_ai_text_pair_review_summary.json")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    output = ROOT / args.output_dir
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)
    status_path = output / "status.json"
    started = datetime.now(timezone.utc)
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}

    def run_stage(name: str, command: list[str]) -> None:
        log_path = output / f"{name}.log"
        atomic(status_path, {"status": "running", "stage": name,
                             "command": command, "updated_utc": datetime.now(timezone.utc).isoformat()})
        with log_path.open("x", encoding="utf-8", buffering=1) as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, env=env)
            atomic(status_path, {"status": "running", "stage": name, "pid": child.pid,
                                 "log": str(log_path.relative_to(ROOT)),
                                 "updated_utc": datetime.now(timezone.utc).isoformat()})
            code = child.wait()
        if code != 0:
            raise RuntimeError(f"stage_failed:{name}:exit={code}:log={log_path}")

    try:
        run_stage("health", [sys.executable, "-u",
                              str(ROOT / "experiments/11_paper_pipeline/summarize_five_condition_health_20261124.py"),
                              "--generation-dir", args.generation_dir,
                              "--output-dir", args.output_dir + "/health",
                              "--risk-summary", args.risk_summary])
        run_stage("ai_review", [sys.executable, "-u",
                                str(ROOT / "experiments/11_paper_pipeline/review_development_with_ai.py"),
                                "--config", args.review_config])
        review_status = ROOT / json.loads((ROOT / args.review_config).read_text(encoding="utf-8"))["output_directory"] / "status.json"
        review_state = json.loads(review_status.read_text(encoding="utf-8"))
        if review_state.get("status") != "complete":
            raise RuntimeError(f"review_not_complete:{review_state}")
        atomic(status_path, {"status": "complete", "stage": "ai_review",
                             "health_summary": args.output_dir + "/health/summary.json",
                             "review_status": str(review_status.relative_to(ROOT)),
                             "started_utc": started.isoformat(),
                             "finished_utc": datetime.now(timezone.utc).isoformat()})
    except BaseException as exc:
        atomic(status_path, {"status": "failed_or_interrupted", "error": str(exc),
                             "traceback": traceback.format_exc(),
                             "started_utc": started.isoformat(),
                             "updated_utc": datetime.now(timezone.utc).isoformat()})
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run answer-level analysis only after the post hoc structure is frozen."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from cluster_anonymous_spans import ROOT, atomic

BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--structure-pid", type=int, required=True)
    args = parser.parse_args()
    control = BASE / "control"
    state = control / "queue_ari06_weak_supervision_status.json"
    if state.exists():
        raise FileExistsError("refusing_to_overwrite_queue_status")
    prerequisite = BASE / "blind_structure_ari06_posthoc_v0_2/clusters/status.json"
    result_status = BASE / "weak_supervision_ari06_posthoc_v0_2/status.json"
    classifier = ROOT / "experiments/11_paper_pipeline/classify_answer_bags.py"
    config = "configs/training/paper_pipeline_classification_ari06_posthoc_20261123.json"
    log = control / "ari06_weak_supervision_stage.log"
    started = time.monotonic()
    try:
        while True:
            existing = json.loads(prerequisite.read_text(encoding="utf-8")) if prerequisite.exists() else {}
            value = existing.get("status", "not_yet_created")
            if value == "complete":
                break
            if value in ("failed_or_interrupted", "failed", "aborted"):
                raise RuntimeError("structure_failed:" + str(existing.get("error")))
            if not alive(args.structure_pid):
                raise RuntimeError("structure_process_stopped_before_completion; inspect its log")
            atomic(state, {"status": "waiting_for_anonymous_structure", "structure_status": value,
                           "structure_answers": existing.get("answers"), "structure_pid": args.structure_pid,
                           "elapsed_seconds": round(time.monotonic() - started, 1),
                           "updated_utc": datetime.now(timezone.utc).isoformat()})
            time.sleep(15)
        env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
        with log.open("xb", buffering=0) as sink:
            child = subprocess.Popen([sys.executable, "-u", str(classifier), "--config", config], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=sink, stderr=subprocess.STDOUT, env=env)
            atomic(state, {"status": "running_answer_level_weak_supervision", "child_pid": child.pid,
                           "elapsed_seconds": round(time.monotonic() - started, 1)})
            code = child.wait()
        if code != 0:
            raise RuntimeError("classifier_exited_" + str(code) + "; inspect " + str(log))
        result = json.loads(result_status.read_text(encoding="utf-8"))
        if result.get("status") != "complete":
            raise RuntimeError("classifier_exited_without_complete_status")
        atomic(state, {"status": "complete", "elapsed_seconds": round(time.monotonic() - started, 1)})
    except BaseException as exc:
        atomic(state, {"status": "failed_or_interrupted", "error": str(exc), "traceback": traceback.format_exc(),
                       "elapsed_seconds": round(time.monotonic() - started, 1)})
        raise


if __name__ == "__main__":
    main()

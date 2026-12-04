#!/usr/bin/env python3
"""Run a concrete follow-up only after its prerequisite reports completion."""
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

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"


def atomic(path, value):
    tmp = path.with_name(path.name + ".tmp." + str(os.getpid()))
    with tmp.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", choices=("review", "review_retry", "projection", "cluster", "weak_supervision", "attribution", "directions", "intervention", "intervention_generation", "intervention_review"), required=True)
    args = ap.parse_args()
    flows = {
        "review": ("task_development_generation/status.json", "review_development_with_ai.py",
                   "paper_pipeline_ai_review_20261123.json", "ai_development_review/status.json", True),
        "review_retry": ("ai_development_review/status.json", "retry_truncated_ai_reviews.py",
                         "paper_pipeline_review_retry_20261123.json", "ai_development_review_retry_cap_v0_1/status.json", True),
        "projection": ("gradient_capture/capture_fp32_v0_2/status.json", "project_blind_gradients.py",
                       "paper_pipeline_structure_20261123.json", "blind_structure_v0_1/projection/status.json", True),
        "cluster": ("blind_structure_v0_1/projection/status.json", "cluster_anonymous_spans.py",
                    "paper_pipeline_structure_20261123.json", "blind_structure_v0_1/clusters/status.json", True),
        "weak_supervision": ("blind_structure_v0_1/clusters/status.json", "classify_answer_bags.py",
                            "paper_pipeline_classification_20261123.json", "weak_supervision_v0_1/status.json", False),
        "attribution": ("weak_supervision_v0_1/status.json", "attribute_gradient_blocks.py",
                        "paper_pipeline_coordinate_attribution_20261123.json", "coordinate_ablation_v0_1/status.json", True),
        "directions": ("weak_supervision_v0_1/status.json", "select_span_directions.py",
                       "paper_pipeline_direction_20261123.json", "span_directions_v0_1/status.json", False),
        "intervention": ("span_directions_v0_1/status.json", "train_direction_interventions.py",
                         "paper_pipeline_intervention_20261123.json", "fp32_direction_intervention_v0_1/status.json", True),
        "intervention_generation": ("fp32_direction_intervention_v0_1/status.json", "generate_intervention_comparisons.py",
            "paper_pipeline_intervention_generation_20261123.json", "intervention_development_generation_v0_1/status.json", True),
        "intervention_review": ("intervention_development_generation_v0_1/status.json", "review_development_with_ai.py",
            "paper_pipeline_intervention_ai_review_20261123.json", "intervention_ai_development_review_v0_1/status.json", True),
    }
    prior, script_name, config_name, final_status, needs_gpu = flows[args.flow]
    prerequisite = BASE / prior
    script = ROOT / "experiments/11_paper_pipeline" / script_name
    config = "configs/training/" + config_name
    control = BASE / "control"
    status = control / ("queue_" + args.flow + "_status.json")
    if status.exists():
        raise FileExistsError("refusing to overwrite queue status")
    if not script.is_file() or not (ROOT / config).is_file():
        raise FileNotFoundError("follow-up script or configuration missing")
    start = time.monotonic()
    try:
        parents = {"review_retry": "review", "cluster": "projection", "weak_supervision": "cluster", "attribution": "weak_supervision", "directions": "weak_supervision",
                   "intervention": "directions", "intervention_generation": "intervention",
                   "intervention_review": "intervention_generation"}
        prerequisites = [prerequisite]
        if args.flow == "intervention_generation":
            prerequisites.append(BASE / "task_development_generation/status.json")
        while True:
            states = [json.loads(path.read_text(encoding="utf-8")) if path.exists() else {} for path in prerequisites]
            current = [data.get("status", "not_yet_created") for data in states]
            atomic(status, {"status": "waiting_for_prerequisite", "flow": args.flow,
                    "prerequisite_statuses": current, "elapsed_seconds": round(time.monotonic() - start, 1),
                    "updated_utc": datetime.now(timezone.utc).isoformat()})
            if all(value == "complete" for value in current):
                break
            if any(value in ("failed_or_interrupted", "failed", "aborted") for value in current):
                raise RuntimeError("prerequisite failed: " + str(states))
            if args.flow in parents:
                parent_status = control / ("queue_" + parents[args.flow] + "_status.json")
                if parent_status.exists():
                    parent = json.loads(parent_status.read_text(encoding="utf-8"))
                    if parent.get("status") in ("failed_or_interrupted", "failed", "aborted"):
                        raise RuntimeError("parent queue failed: " + str(parent.get("error")))
            time.sleep(20)
        if needs_gpu:
            minimum_mib = float(json.loads((ROOT / config).read_text(encoding="utf-8"))["gpu_min_free_gib"]) * 1024
            while True:
                query = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, check=True)
                free_mib = float(query.stdout.strip().splitlines()[0])
                if free_mib >= minimum_mib:
                    break
                atomic(status, {"status": "waiting_for_gpu_memory", "flow": args.flow,
                        "free_mib": free_mib, "minimum_mib": minimum_mib,
                        "elapsed_seconds": round(time.monotonic() - start, 1),
                        "updated_utc": datetime.now(timezone.utc).isoformat()})
                time.sleep(20)
        logpath = control / (args.flow + "_stage.log")
        env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false"}
        with logpath.open("xb", buffering=0) as log:
            child = subprocess.Popen([sys.executable, "-u", str(script), "--config", config], cwd=ROOT,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
            atomic(status, {"status": "running", "flow": args.flow, "child_pid": child.pid,
                            "elapsed_seconds": round(time.monotonic() - start, 1)})
            code = child.wait()
        if code:
            raise RuntimeError("follow-up exited " + str(code) + "; see " + str(logpath))
        stage_result = json.loads((BASE / final_status).read_text(encoding="utf-8"))
        if stage_result.get("status") != "complete":
            raise RuntimeError("follow-up exited without complete stage status")
        atomic(status, {"status": "complete", "flow": args.flow,
                        "elapsed_seconds": round(time.monotonic() - start, 1)})
    except BaseException as exc:
        atomic(status, {"status": "failed_or_interrupted", "flow": args.flow, "error": str(exc),
                        "traceback": traceback.format_exc(), "elapsed_seconds": round(time.monotonic() - start, 1)})
        raise


if __name__ == "__main__":
    main()

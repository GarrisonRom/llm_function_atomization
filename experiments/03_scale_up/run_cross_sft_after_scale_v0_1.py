#!/usr/bin/env python3
"""Wait for mixed evaluation, then run cross-function SFT evaluations."""
import fcntl
import json
import os
import time
import traceback

import resume_scale_validation_v0_2 as resume

OUTPUT = resume.OUTPUT
CONTROL = OUTPUT / "cross_sft_control_v0_1"
MIXED = OUTPUT / "mixed_run_control_v0_1/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("CROSS_CONTROL", json.dumps(value), flush=True)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A cross-function supervisor already holds the lock")
    stage = "waiting_for_mixed"
    try:
        state("waiting", stage)
        while True:
            value = json.loads(MIXED.read_text(encoding="utf8")) if MIXED.exists() else {}
            if value.get("status") == "complete":
                break
            if value.get("status") == "failed":
                raise RuntimeError(f"Mixed run failed: {value.get('detail')}")
            time.sleep(30)
        for split in ("candidate_validation", "final_test"):
            root = OUTPUT if split == "candidate_validation" else OUTPUT / "final_results"
            for op in resume.OPS:
                for trained in resume.OPS:
                    if op == trained:
                        continue
                    stage = f"{split}_{trained}_to_{op}"
                    state("running", stage)
                    dest = root / "evaluation" / op / f"cross_{trained}_sft"
                    resume.run(op, stage, "eval_cross_sft_v0_1.py", ["--split", split, "--operation", op,
                        "--adapter-operation", trained], dest / "metrics.json", dest)
            stage = f"{split}_summary"
            state("running", stage)
            resume.run("all", stage, "summarize_cross_sft_v0_1.py", ["--split", split],
                       OUTPUT / f"cross_sft_matrix_{split}_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error)); traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Queue the prompt parity study after the other GPU evaluations."""
import fcntl
import json
import os
import time
import traceback

import resume_scale_validation_v0_2 as resume

OUTPUT = resume.OUTPUT
CONTROL = OUTPUT / "prompt_parity_control_v0_1"
PREVIOUS = OUTPUT / "cross_sft_control_v0_1/state.json"


def state(status, stage, detail=None):
    value = {"status": status, "stage": stage, "detail": detail, "pid": os.getpid(),
             "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    tmp = CONTROL / f"state.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, CONTROL / "state.json")
    print("PROMPT_PARITY_CONTROL", json.dumps(value), flush=True)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "supervisor.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A prompt-parity supervisor already holds the lock")
    stage = "waiting_for_cross_sft"
    try:
        state("waiting", stage)
        while True:
            previous = json.loads(PREVIOUS.read_text(encoding="utf8")) if PREVIOUS.exists() else {}
            if previous.get("status") == "complete":
                break
            if previous.get("status") == "failed":
                raise RuntimeError(f"Cross-function evaluation failed: {previous.get('detail')}")
            time.sleep(30)
        for split in ("candidate_validation", "final_test"):
            result_root = OUTPUT if split == "candidate_validation" else OUTPUT / "final_results"
            for op in resume.OPS:
                stage = f"{split}_{op}"
                state("running", stage)
                dest = result_root / "evaluation" / op / "base_guidance_prompt"
                resume.run(op, stage, "eval_prompt_parity_v0_1.py", ["--split", split, "--operation", op],
                           dest / "first_call_comparison.json", dest)
            stage = f"{split}_summary"
            state("running", stage)
            resume.run("all", stage, "summarize_prompt_parity_v0_1.py", ["--split", split],
                       OUTPUT / f"prompt_parity_{split}_v0_1.json")
        state("complete", "all")
    except Exception as error:
        state("failed", stage, str(error)); traceback.print_exc(); raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()

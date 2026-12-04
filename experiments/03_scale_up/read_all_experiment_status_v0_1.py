#!/usr/bin/env python3
"""Print the single-GPU queue and 8B checkpoint download status."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "outputs/experiments"
CONTROLS = (
    ("primary", E / "scale_four_operations_v0_1/run_control_v0_2"),
    ("larger_v0_2", E / "scale_four_operations_v0_2/run_control_v0_2"),
    ("shared_adapter", E / "scale_four_operations_v0_1/mixed_run_control_v0_1"),
    ("cross_function", E / "scale_four_operations_v0_1/cross_sft_control_v0_1"),
    ("prompt_parity", E / "scale_four_operations_v0_1/prompt_parity_control_v0_1"),
    ("balanced_nlft", E / "balanced_synthetic_nlft_v0_1/run_control_v0_1"),
    ("balanced_ai", E / "balanced_synthetic_ai_feedback_v0_1/run_control_v0_1"),
    ("author_style_nlft", E / "nlft_upstream_objective_qwen_v0_1/run_control_v0_1"),
    ("strong_ai", E / "strong_ai_feedback_qwen3_8b_v0_1/run_control_v0_1"),
    ("paired_judges", E / "strong_ai_feedback_qwen3_8b_v0_1/paired_judge_comparison_v0_1/run_control_v0_1"),
    ("continued_dpo", E / "continued_dpo_from_sft_v0_1/run_control_v0_1"),
    ("expanded_skill", E / "expanded_skill_composition_v0_1/run_control_v0_1"),
    ("qwen3_8b_download", ROOT / "models/base/qwen3_8b_download_control_v0_1"),
)


def main():
    for name, control in CONTROLS:
        path = control / "state.json"
        if not path.exists():
            print("STATUS", name, "missing", flush=True)
            continue
        state = json.loads(path.read_text(encoding="utf8"))
        pid = state.get("pid")
        proc = Path(f"/proc/{pid}/cmdline")
        command = proc.read_bytes().replace(b"\0", b" ").decode("utf8", "replace").strip() if proc.exists() else None
        state["process_present"] = bool(command)
        state["stale_active_state"] = state.get("status") in ("waiting", "running") and not bool(command)
        print("STATUS", name, json.dumps(state, ensure_ascii=False), flush=True)
        if state.get("status") == "failed" or state["stale_active_state"]:
            logs = sorted(control.glob("run_*.log"), key=lambda x: x.stat().st_mtime)
            if logs:
                print("ERROR_TAIL", name, json.dumps(logs[-1].read_text(encoding="utf8", errors="replace").splitlines()[-8:],
                                                      ensure_ascii=False), flush=True)
    results = E / "scale_four_operations_v0_1/final_results/evaluation"
    for op in ("produce", "judge", "choose", "change"):
        folder = results / op
        done = sorted(x.name for x in folder.iterdir() if (x / "metrics.json").is_file()) if folder.exists() else []
        print("PRIMARY_FINAL_COMPLETED_CONDITIONS", op, json.dumps(done), flush=True)
    model = ROOT / "models/base/qwen3_8b_judge"
    if model.exists():
        print("QWEN8B_LOCAL_BYTES_INCLUDING_PARTIALS", sum(x.stat().st_size for x in model.rglob("*") if x.is_file()), flush=True)
    for cmd in (["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
                ["df", "-h", str(ROOT)]):
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        print("SYSTEM", " ".join(cmd[:1]), result.stdout.strip(), result.stderr.strip(), flush=True)


if __name__ == "__main__":
    main()

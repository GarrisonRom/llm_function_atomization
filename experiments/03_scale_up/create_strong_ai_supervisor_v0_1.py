#!/usr/bin/env python3
"""Generate an isolated 8B supervisor from the existing gated AI runner."""
from pathlib import Path

here = Path(__file__).resolve().parent
source = here / "run_balanced_synthetic_ai_feedback_v0_1.py"
destination = here / "run_strong_ai_after_nlft_v0_1.py"
if destination.exists():
    raise FileExistsError(destination)
text = source.read_text(encoding="utf8")
changes = [
    ('"outputs/experiments/balanced_synthetic_ai_feedback_v0_1"',
     '"outputs/experiments/strong_ai_feedback_qwen3_8b_v0_1"', 1),
    ('PREVIOUS = BALANCED / "run_control_v0_1/state.json"',
     'PREVIOUS = ROOT / "outputs/experiments/nlft_upstream_objective_qwen_v0_1/run_control_v0_1/state.json"', 1),
    ('PROTOCOL = HERE / "balanced_synthetic_ai_feedback_protocol_v0_1.json"',
     'PROTOCOL = HERE / "strong_ai_feedback_protocol_v0_1.json"', 1),
    ('"run_balanced_ai_job_v0_1.py"', '"run_strong_ai_job_v0_1.py"', 4),
    ('"balanced_ai_judge_gate_v0_1.py"', '"strong_ai_judge_gate_v0_1.py"', 1),
    ('"summarize_balanced_ai_feedback_v0_1.py"', '"summarize_strong_ai_feedback_v0_1.py"', 1),
    ('BALANCED_AI_', 'STRONG_AI_', 4),
]
for before, after, expected in changes:
    if text.count(before) != expected:
        raise ValueError(f"Expected {expected} occurrences of {before!r}, got {text.count(before)}")
    text = text.replace(before, after)
needle = '        setup()\n        for op in OPS:\n'
replacement = '''        setup()
        download = ROOT / "models/base/qwen3_8b_download_control_v0_1/state.json"
        stage = "waiting_for_checkpoint"
        state("waiting", stage)
        while True:
            value = json.loads(download.read_text(encoding="utf8")) if download.exists() else {}
            if value.get("status") == "complete":
                break
            if value.get("status") == "failed":
                raise RuntimeError(f"Qwen3-8B download failed: {value.get('detail')}")
            pid = value.get("pid")
            if value.get("status") == "running" and isinstance(pid, int) and not Path(f"/proc/{pid}").exists():
                raise RuntimeError(f"Download process {pid} disappeared with stale state")
            time.sleep(30)
        manifest = ROOT / "models/base/qwen3_8b_download_control_v0_1/manifest.json"
        value = json.loads(manifest.read_text(encoding="utf8"))
        if value.get("status") != "complete" or value.get("revision") != "b968826d9c46dd6066d109eabc6255188de91218":
            raise ValueError("Qwen3-8B checkpoint manifest is incomplete or has the wrong revision")
        link_directory(OUTPUT / "natural/nlft_data", ROOT / "outputs/experiments/scale_four_operations_v0_1/nlft_data")
        for op in OPS:
            stage = f"{op}_natural_judge"
            dest = OUTPUT / "natural" / f"local_ai_judge_{op}"
            run(stage, "run_strong_ai_job_v0_1.py", ["judge", "--operation", op, "--scope", "natural"],
                dest / "metrics.json", dest)
            stage = f"{op}_natural_compare"
            run(stage, "compare_strong_natural_judges_v0_1.py", ["--operation", op], dest / "comparison_v0_1.json")
        for op in OPS:
'''
if text.count(needle) != 1:
    raise ValueError("Supervisor setup location changed")
text = text.replace(needle, replacement)
destination.write_text(text, encoding="utf8", newline="\n")
print("CREATED_STRONG_AI_SUPERVISOR", destination)

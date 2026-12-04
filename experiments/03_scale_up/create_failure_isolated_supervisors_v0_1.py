#!/usr/bin/env python3
"""Build separately named supervisors that isolate independent branch failures.

The original supervisors, experiment protocols, training implementations, and
model outputs are not modified. Generated supervisors preserve the original
basenames for existing process checks and retain the original control locks.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE / "failure_isolation_v0_1"

SPECS = (
    {
        "name": "run_nlft_upstream_after_ai_v0_1.py",
        "predecessor": "run_balanced_synthetic_ai_feedback_v0_1.py",
        "prefix": "AI",
        "old": '''            if prior.get("status") == "complete":
                break
            if prior.get("status") == "failed":
                raise RuntimeError(f"The preceding AI-feedback experiment failed: {prior.get('detail')}")
''',
    },
    {
        "name": "run_strong_ai_after_nlft_v0_1.py",
        "predecessor": "run_nlft_upstream_after_ai_v0_1.py",
        "prefix": "AUTHOR_NLFT",
        "old": '''            if prior.get("status") == "complete":
                break
            if prior.get("status") == "failed":
                raise RuntimeError(f"The previous experiment failed: {prior.get('detail')}")
''',
    },
)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one matching block, got {text.count(old)}")
    return text.replace(old, new)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        source = HERE / spec["name"]
        target = DEST / spec["name"]
        text = source.read_text(encoding="utf8")
        text = replace_once(text, "ROOT = Path(__file__).resolve().parents[2]", "ROOT = Path(__file__).resolve().parents[3]")
        text = replace_once(text, "HERE = Path(__file__).parent", 'HERE = ROOT / "experiments/03_scale_up"')
        text = replace_once(text, "fcntl.LOCK_EX | fcntl.LOCK_NB", "fcntl.LOCK_EX")
        replacement = '''            if prior.get("status") in ("complete", "failed"):
                previous_pid = prior.get("pid")
                previous_cmd = Path(f"/proc/{previous_pid}/cmdline") if isinstance(previous_pid, int) else None
                try:
                    command = previous_cmd.read_bytes().replace(b"\\0", b" ").decode("utf8", "replace") if previous_cmd else ""
                except (FileNotFoundError, ProcessLookupError):
                    command = ""
                if __PREDECESSOR__ in command:
                    time.sleep(1)
                    continue
                print("INDEPENDENT_PREDECESSOR_TERMINATED", __PREFIX__, json.dumps(prior, ensure_ascii=False), flush=True)
                break
'''.replace("__PREDECESSOR__", repr(spec["predecessor"])).replace("__PREFIX__", repr(spec["prefix"]))
        text = replace_once(text, spec["old"], replacement)
        if target.exists():
            if target.read_text(encoding="utf8") != text:
                raise FileExistsError(f"Existing generated supervisor differs: {target}")
        else:
            with target.open("x", encoding="utf8", newline="\n") as handle:
                handle.write(text)
        print("FAILURE_ISOLATED_SUPERVISOR_READY", target)


if __name__ == "__main__":
    main()

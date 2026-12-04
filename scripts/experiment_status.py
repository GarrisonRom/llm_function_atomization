#!/usr/bin/env python3
"""Read the current A1 queues and SCM record counts without changing them."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def read_object(path: Path) -> tuple[dict | None, str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return None, "JSON value is not an object"
        return value, None
    except FileNotFoundError:
        return None, "file not found"
    except (OSError, UnicodeError, ValueError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def process_status(pid: object, expected_script: str) -> str:
    # A copied state file can contain a PID from another machine or an older run.
    # /proc lets us check for the expected script on the current Linux host only.
    if sys.platform != "linux" or not Path("/proc").is_dir():
        return "unavailable_on_this_host"
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return "no_valid_pid"
    proc = Path("/proc") / str(pid)
    try:
        command = (proc / "cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return "pid_not_found"
    except OSError:
        return "pid_command_unavailable"
    if any(Path(part.decode("utf-8", errors="replace")).name == expected_script for part in command if part):
        try:
            fields = (proc / "stat").read_text(encoding="ascii").rsplit(")", 1)[1].strip().split()
            if fields and fields[0] in ("T", "t"):
                return "expected_supervisor_suspended_on_this_host"
        except (OSError, UnicodeError, IndexError):
            return "expected_supervisor_command_present_state_unavailable"
        return "expected_supervisor_command_present"
    return "pid_exists_but_command_differs_or_is_empty"


def queue_state(path: Path, supervisor: str) -> dict:
    state, error = read_object(path)
    if error:
        return {"state_file": str(path), "state_read_error": error}
    assert state is not None
    visible = {key: state.get(key) for key in ("status", "stage", "detail", "pid", "timestamp_utc")}
    visible["state_file"] = str(path)
    visible["process_on_this_host"] = process_status(state.get("pid"), supervisor)
    if visible["process_on_this_host"] == "expected_supervisor_suspended_on_this_host":
        visible["live_observation"] = "paused: process suspended; state file may still say running"
    return visible


def intervention_counts(path: Path) -> tuple[dict, set[tuple[str, str, str]]]:
    """Count distinct recorded pair keys; a trailing partial line is excluded."""
    keys: set[tuple[str, str, str]] = set()
    counts: Counter[str] = Counter()
    duplicates = invalid_lines = invalid_records = 0
    partial_line = False
    try:
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    partial_line = bool(line.strip())
                    break
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except (UnicodeError, ValueError):
                    invalid_lines += 1
                    continue
                if not isinstance(row, dict) or not isinstance(row.get("selection"), dict):
                    invalid_records += 1
                    continue
                operation = row.get("operation")
                selection = row["selection"]
                train = selection.get("train_pair_id")
                probe = selection.get("probe_pair_id")
                if not all(isinstance(item, str) and item for item in (operation, train, probe)):
                    invalid_records += 1
                    continue
                key = (operation, train, probe)
                if key in keys:
                    duplicates += 1
                    continue
                keys.add(key)
                counts[operation] += 1
    except FileNotFoundError:
        return {"path": str(path), "read_error": "file not found"}, set()
    except OSError as exc:
        return {"path": str(path), "read_error": f"{type(exc).__name__}: {exc}"}, set()
    return ({"path": str(path), "unique_recorded_pairs": len(keys), "by_operation": dict(sorted(counts.items())),
             "duplicate_rows": duplicates, "invalid_json_lines": invalid_lines,
             "invalid_records": invalid_records, "trailing_partial_line_excluded": partial_line}, keys)


def collect(root: Path) -> dict:
    outputs = root / "outputs" / "experiments"
    original = outputs / "a1_scm_local_intervention_v0_2"
    expansion = outputs / "a1_scm_expansion_v0_1"
    scaled = outputs / "a1_scaled_experiment_v0_1"
    old, old_keys = intervention_counts(original / "main" / "interventions.jsonl")
    added, added_keys = intervention_counts(expansion / "additional" / "interventions.jsonl")
    combined, combined_error = read_object(expansion / "combined" / "result.json")
    both_available = "read_error" not in old and "read_error" not in added
    return {
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "notes": [
            "State timestamps are stage transitions, not necessarily heartbeats; a suspended process cannot update its state file.",
            "Process checks concern this host only and do not establish progress or rule out PID reuse.",
            "Pair counts are observed record keys, not verified outcomes; files may change during reading.",
            "Micro runs and the combined copy are excluded from the 256 + 544 progress count.",
        ],
        "queues": {
            "scm_original": queue_state(original / "run_control" / "state.json", "supervise_scm_local_v0_2.py"),
            "scm_additional": queue_state(expansion / "run_control" / "state.json", "supervise_scm_expansion_v0_1.py"),
            "multi_seed_training": queue_state(scaled / "run_control_v0_1" / "state.json", "run_scaled_after_expanded_v0_1.py"),
        },
        "scm_original_main": {"planned_pairs": 256, **old},
        "scm_additional": {"planned_pairs": 544, **added},
        "scm_combined_progress": {
            "planned_pairs": 800,
            "unique_recorded_pairs_across_parts": len(old_keys | added_keys) if both_available else None,
            "duplicate_keys_across_parts": len(old_keys & added_keys) if both_available else None,
            "combined_result_status": combined.get("status") if combined else None,
            "combined_result_read_error": combined_error,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="project root containing outputs/ (default: script's project)")
    args = parser.parse_args()
    print(json.dumps(collect(args.root.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

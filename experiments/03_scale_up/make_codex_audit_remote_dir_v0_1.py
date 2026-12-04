#!/usr/bin/env python3
"""Prepare a destination for non-human assistant review records."""
from pathlib import Path

for operation in ("produce", "judge", "choose", "change"):
    path = Path("outputs/experiments/scale_four_operations_v0_1/codex_blind_audit") / operation
    path.mkdir(parents=True, exist_ok=True)
    print("AUDIT_DESTINATION_READY", path, flush=True)

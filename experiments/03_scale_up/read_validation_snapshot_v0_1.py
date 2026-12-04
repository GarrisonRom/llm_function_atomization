#!/usr/bin/env python3
"""Print completed validation metrics without reading the project test set."""
import json
from pathlib import Path

root = Path("outputs/experiments/scale_four_operations_v0_1")
for op in ("produce", "judge", "choose", "change"):
    values = {}
    for path in sorted((root / "evaluation" / op).glob("*/metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf8"))
        overall = metrics["groups"]["overall"]
        values[path.parent.name] = {"n": metrics["n"], "proxy_success": overall["proxy_success"],
                                    "format_valid": overall["format_valid"], "model_generations": metrics["model_generations"]}
    print("VALIDATION_SNAPSHOT", op, json.dumps(values), flush=True)

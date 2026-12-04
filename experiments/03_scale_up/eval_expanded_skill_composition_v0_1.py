#!/usr/bin/env python3
"""Run the existing fixed composition on the expanded validation view."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import eval_scale_composition_v0_1 as composition
import eval_scale_v0_1 as evaluation

LARGER = ROOT / "outputs/experiments/scale_four_operations_v0_2"
OUTPUT = ROOT / "outputs/experiments/expanded_skill_composition_v0_1"
CONFIG = ROOT / "configs/training/scale_four_operations_v0_2.json"
PROTOCOL = ROOT / "experiments/03_scale_up/expanded_skill_composition_protocol_v0_1.json"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    source = OUTPUT / "data/choose_candidate_validation.jsonl"
    manifest = json.loads((OUTPUT / "data/manifest.json").read_text(encoding="utf8"))
    if (manifest["status"] != "complete" or manifest["config_sha256"] != sha(CONFIG) or
            manifest["protocol_sha256"] != sha(PROTOCOL) or manifest["files"][source.name]["sha256"] != sha(source)):
        raise ValueError("Composition data/config/protocol mismatch")
    audit = json.loads((OUTPUT / "data/independent_audit_v0_1.json").read_text(encoding="utf8"))
    if (audit.get("status") != "complete" or not audit.get("passed") or
            audit["data_manifest_sha256"] != sha(OUTPUT / "data/manifest.json") or audit["source_sha256"] != sha(source)):
        raise ValueError("Expanded Skill audit is missing, failed or stale")
    inputs = {}
    for op in ("judge", "choose"):
        folder = LARGER / "adapters" / op / "sft"
        result = json.loads((folder / "result.json").read_text(encoding="utf8"))
        if result.get("status") != "complete" or result.get("operation") != op or result.get("config_sha256") != sha(CONFIG):
            raise ValueError(f"Specialist SFT adapter is incomplete or mismatched: {op}")
        inputs[op] = {"result_sha256": sha(folder / "result.json"),
                      "adapter_sha256": sha(folder / "adapter/adapter_model.safetensors")}
    link = OUTPUT / "adapters"
    target = LARGER / "adapters"
    if link.is_symlink():
        if link.resolve(strict=True) != target.resolve(strict=True):
            raise ValueError("Existing adapters link points elsewhere")
    elif link.exists():
        raise FileExistsError(link)
    else:
        link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
    composition.OUTPUT = OUTPUT
    composition.DEST = OUTPUT / "skill_composition"
    evaluation.CONFIG = CONFIG
    composition.main()
    info = {"status": "complete", "protocol_sha256": sha(PROTOCOL), "config_sha256": sha(CONFIG),
            "data_manifest_sha256": sha(OUTPUT / "data/manifest.json"), "starting_adapters": inputs,
            "data_audit_sha256": sha(OUTPUT / "data/independent_audit_v0_1.json"),
            "workflow_sha256": sha(Path(composition.__file__)), "wrapper_sha256": sha(Path(__file__)),
            "note": "The adapter symlink is used for reading but does not enforce read-only access."}
    marker = OUTPUT / "skill_composition/run_provenance.json"
    with marker.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(info, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("EXPANDED_SKILL_EVALUATION_COMPLETE", str(marker), flush=True)


if __name__ == "__main__":
    main()

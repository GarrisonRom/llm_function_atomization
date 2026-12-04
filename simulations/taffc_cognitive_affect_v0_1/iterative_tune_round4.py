#!/usr/bin/env python3
"""Fourth round: tune temperature on the normalized policy-score scale."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import iterative_tune_round1 as r1
import iterative_tune_round2 as r2


original_grid = r2.param_grid
original_write = r1.write_json


def grid(method: str) -> list[dict]:
    if method in ("hybrid_fixed", "shuffled_history"):
        return [{"weight": w, "temperature": w * tau} for w in (1., 4., 16.)
                for tau in (.001, .003125, .00625, .0125, .025, .05, .1, .2)]
    if method == "adaptive_temperature":
        return [{"weight": w, "temperature": w * tau, "kappa": kappa}
                for w in (1., 4., 16.) for tau in (.003125, .03125)
                for kappa in (-2., -1., 1., 2.)]
    if method in ("ema_only", "immediate_q"):
        return [{"temperature": float(t)} for t in np.geomspace(.001, .4, 24)]
    return original_grid(method)


def tracked_write(path: Path, obj) -> None:
    if path.name == "metadata.json":
        obj = dict(obj)
        obj["code_sha256"] = dict(obj["code_sha256"])
        obj["code_sha256"][Path(__file__).name] = r1.file_hash(Path(__file__))
        obj["driver"] = "round 4 driver tunes normalized temperature; engine is iterative_tune_round2.py"
        obj["grid_design_document"] = "ITERATIVE_TUNING_DESIGN.md, section 8"
    original_write(path, obj)


if __name__ == "__main__":
    r2.param_grid = grid
    r1.write_json = tracked_write
    r2.main()

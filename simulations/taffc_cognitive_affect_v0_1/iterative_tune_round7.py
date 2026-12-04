#!/usr/bin/env python3
"""Round 7: expand sixth-round memory-rate boundaries with fresh worlds."""
from __future__ import annotations

from pathlib import Path

import iterative_tune_round1 as r1
import iterative_tune_round6 as r6


old_grid = r6.grid
old_write = r1.write_json
old_main = r6.main


def grid(method: str) -> list[dict]:
    if method in ("signed_rate", "dynamic_rate"):
        return [{"eta0": e, "kappa": k, "temperature": t} for e in (.05, .2, .5)
                for k in (.5, 2., 4., 8.) for t in (.003125, .0125)]
    if method == "fixed_rate":
        return [{"eta": e, "temperature": t} for e in (.1, .35, .5, .75, .9, .95)
                for t in (.003125, .00625, .0125, .025)]
    return old_grid(method)


def main():
    """Run the original engine with stage seeds explicitly mapped by name."""
    # The engine stores stage seeds in sim.Config; replace only Config's seed
    # at construction, retaining the original horizon, episode count and fields.
    original_config = r6.sim.Config
    seed_map = {2026112721: 2026112725, 2026112722: 2026112726,
                2026112723: 2026112727, 2026112724: 2026112728}

    def mapped_config(*args, **kwargs):
        if "seed" in kwargs and kwargs["seed"] in seed_map:
            kwargs["seed"] = seed_map[kwargs["seed"]]
        return original_config(*args, **kwargs)

    def tracked_write(path, obj):
        if path.name == "metadata.json":
            obj = dict(obj)
            obj["code_sha256"] = dict(obj["code_sha256"])
            obj["code_sha256"][Path(__file__).name] = r1.file_hash(Path(__file__))
            obj["code_sha256"][Path(r6.__file__).name] = r1.file_hash(Path(r6.__file__))
            obj["driver"] = "round 7 uses round 6 engine with expanded grids and explicit stage seed mapping"
            obj["stage_seed_mapping"] = seed_map
            obj["grid_design_document"] = "ITERATIVE_TUNING_DESIGN.md, section 11"
        old_write(path, obj)

    r6.grid = grid
    r6.sim.Config = mapped_config
    r1.write_json = tracked_write
    old_main()


if __name__ == "__main__":
    main()

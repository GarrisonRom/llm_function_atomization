#!/usr/bin/env python3
"""Descriptive source-group bootstrap for matched development predictions."""
from __future__ import annotations

import collections
import hashlib
import random


def _seed(seed, label):
    return int(hashlib.sha256(f"{seed}|{label}".encode()).hexdigest()[:16], 16)


def _interval(group_sums, seed, replicates):
    if len(group_sums) < 30:
        return None
    rng = random.Random(seed)
    count = len(group_sums)
    values = []
    for _ in range(replicates):
        numerator = denominator = 0
        for _ in range(count):
            n, value = group_sums[rng.randrange(count)]
            numerator += value
            denominator += n
        values.append(numerator / denominator)
    values.sort()
    return [values[int(0.025 * (replicates - 1))], values[int(0.975 * (replicates - 1))]]


def rate(records, seed, label, replicates):
    grouped = collections.defaultdict(lambda: [0, 0])
    for row in records:
        item = grouped[row["source_group_component"]]
        item[0] += 1
        item[1] += int(bool(row["proxy"]["proxy_success"]))
    groups = [grouped[name] for name in sorted(grouped)]
    n = sum(x[0] for x in groups)
    passed = sum(x[1] for x in groups)
    return {"n": n, "groups": len(groups), "proxy_success": passed, "rate": passed / n if n else None,
        "format_valid": sum(bool(x["proxy"].get("format_valid")) for x in records),
        "cluster_bootstrap_95_percentile": _interval(groups, _seed(seed, label), replicates),
        "interval_missing_reason": "fewer than 30 known source groups" if len(groups) < 30 else None}


def paired(left, right, seed, label, replicates):
    a = {x["sample_id"]: x for x in left}
    b = {x["sample_id"]: x for x in right}
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError(f"Mismatched sample identities for {label}")
    grouped = collections.defaultdict(lambda: [0, 0])
    left_only = right_only = both = neither = 0
    for sid in sorted(a):
        x, y = a[sid], b[sid]
        if x["source_group_component"] != y["source_group_component"]:
            raise ValueError(f"Mismatched source component: {sid}")
        xa = bool(x["proxy"]["proxy_success"])
        yb = bool(y["proxy"]["proxy_success"])
        left_only += int(xa and not yb)
        right_only += int(yb and not xa)
        both += int(xa and yb)
        neither += int(not xa and not yb)
        group = grouped[x["source_group_component"]]
        group[0] += 1
        group[1] += int(yb) - int(xa)
    groups = [grouped[name] for name in sorted(grouped)]
    n = len(a)
    return {"n": n, "groups": len(groups), "delta_right_minus_left": (right_only-left_only)/n if n else None,
        "left_only": left_only, "right_only": right_only, "both": both, "neither": neither,
        "cluster_bootstrap_95_percentile": _interval(groups, _seed(seed, label), replicates),
        "interval_missing_reason": "fewer than 30 known source groups" if len(groups) < 30 else None}

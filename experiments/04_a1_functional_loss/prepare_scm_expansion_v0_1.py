#!/usr/bin/env python3
"""Freeze a source-disjoint extension around an existing SCM selection."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/04_a1_functional_loss"
sys.path.insert(0, str(HERE))
from build_data_v0_1 import sha
from prepare_scm_local_v0_1 import config as parent_config
from scaled_common_v0_1 import config as scaled_config, load_scaled
from train_v0_1 import CONFIG as PILOT_CONFIG, load_pairs

CONFIG = ROOT / "configs/training/a1_scm_expansion_v0_1.json"


def rank(seed, domain, pair_id):
    return hashlib.sha256(f"{seed}|{domain}|{pair_id}".encode("utf8")).hexdigest()


def balanced_selection(groups, components, operations, target, seed, domain, used_components, blocked_components):
    """Assign each operation the target number of mutually distinct components via maximum flow."""
    best = {}
    for operation in operations:
        best[operation] = {}
        for row in groups[operation]:
            component = components[row["pair_id"]]
            if component in used_components or component in blocked_components:
                continue
            key = rank(seed, domain, row["pair_id"])
            old = best[operation].get(component)
            if old is None or key < old[0]:
                best[operation][component] = (key, row)
    component_names = sorted(set().union(*(set(best[op]) for op in operations)))
    source, op_start, comp_start = 0, 1, 1 + len(operations)
    sink = comp_start + len(component_names)
    graph = [[] for _ in range(sink + 1)]

    def add_edge(a, b, capacity):
        graph[a].append([b, len(graph[b]), capacity])
        graph[b].append([a, len(graph[a]) - 1, 0])

    component_node = {name: comp_start + index for index, name in enumerate(component_names)}
    for component in component_names:
        add_edge(component_node[component], sink, 1)
    for index, operation in enumerate(operations):
        node = op_start + index
        add_edge(source, node, target)
        ordered = sorted(best[operation], key=lambda name: best[operation][name][0])
        for component in ordered:
            add_edge(node, component_node[component], 1)

    flow = 0
    while True:
        parent = [None] * len(graph)
        parent[source] = (-1, -1)
        queue = deque([source])
        while queue and parent[sink] is None:
            node = queue.popleft()
            for edge_index, edge in enumerate(graph[node]):
                neighbour, _, capacity = edge
                if capacity and parent[neighbour] is None:
                    parent[neighbour] = (node, edge_index)
                    queue.append(neighbour)
        if parent[sink] is None:
            break
        amount = target * len(operations) - flow
        cursor = sink
        while cursor != source:
            previous, edge_index = parent[cursor]
            amount = min(amount, graph[previous][edge_index][2])
            cursor = previous
        cursor = sink
        while cursor != source:
            previous, edge_index = parent[cursor]
            edge = graph[previous][edge_index]
            edge[2] -= amount
            graph[cursor][edge[1]][2] += amount
            cursor = previous
        flow += amount
    if flow != target * len(operations):
        raise ValueError(f"Insufficient unique components for {domain}: allocated {flow}, need {target * len(operations)}")
    assigned = {}
    for index, operation in enumerate(operations):
        assigned_components = [component_names[edge[0] - comp_start] for edge in graph[op_start + index]
                               if comp_start <= edge[0] < sink and edge[2] == 0]
        rows = [best[operation][component][1] for component in assigned_components]
        assigned[operation] = sorted(rows, key=lambda row: rank(seed, domain, row["pair_id"]))
        if len(rows) != target:
            raise ValueError("Unequal matching result")
    return assigned


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf8"))
    parent = parent_config()
    if (cfg["existing_pairs_per_operation"] != parent["pairs_per_operation"]
            or cfg["target_pairs_per_operation"] <= cfg["existing_pairs_per_operation"]
            or not 0 <= cfg["generation_pairs_per_operation_in_addition"] <=
                cfg["target_pairs_per_operation"] - cfg["existing_pairs_per_operation"]
            or cfg["selection_seed"] != parent["selection_seed"]):
        raise ValueError("Expansion configuration is inconsistent with the original")
    destination = ROOT / cfg["output_dir"] / "selection.json"
    if destination.exists():
        raise FileExistsError(destination)
    original_path = ROOT / cfg["parent_selection"]
    original = json.loads(original_path.read_text(encoding="utf8"))
    if original["status"] != "complete" or original["config_sha256"] != sha(ROOT / cfg["parent_local_config"]):
        raise ValueError("Original frozen selection is missing or mismatched")
    train, train_map, train_meta = load_scaled(scaled_config(), "candidate_train")
    dev, dev_map, dev_meta = load_scaled(scaled_config(), "candidate_validation")
    if (original["train_data"] != train_meta or original["probe_data"] != dev_meta
            or original["scaled_config_sha256"] != sha(ROOT / parent["scaled_experiment_config"])):
        raise ValueError("Data changed after original selection")
    pilot_cfg = json.loads(PILOT_CONFIG.read_text(encoding="utf8"))
    pilot = load_pairs(pilot_cfg, "candidate_train")
    pilot_keys = {key for rows in pilot.values() for row in rows for key in row["source_group_keys"]}
    train_keys = {key for rows in train.values() for row in rows for key in row["source_group_keys"]}
    dev_keys = {key for rows in dev.values() for row in rows for key in row["source_group_keys"]}
    if train_keys & dev_keys or pilot_keys & dev_keys:
        raise ValueError("Known training and development source overlap")
    blocked_train = {train_map[row["pair_id"]] for rows in train.values() for row in rows
                     if pilot_keys.intersection(row["source_group_keys"])}
    old_train = {item["train_source_component"] for op in parent["operations"] for item in original["items"][op]}
    old_dev = {item["probe_source_component"] for op in parent["operations"] for item in original["items"][op]}
    expected_old = cfg["existing_pairs_per_operation"] * len(parent["operations"])
    if len(old_train) != expected_old or len(old_dev) != expected_old or blocked_train & old_train:
        raise ValueError("Original selection has repeated or pilot-connected components")
    additional = cfg["target_pairs_per_operation"] - cfg["existing_pairs_per_operation"]
    new_train = balanced_selection(train, train_map, parent["operations"], additional, cfg["selection_seed"],
                                   "expansion-train", old_train, blocked_train)
    new_dev = balanced_selection(dev, dev_map, parent["operations"], additional, cfg["selection_seed"],
                                 "expansion-probe", old_dev, set())
    selections = {}
    for op in parent["operations"]:
        additions = [{"train_pair_id": a["pair_id"], "probe_pair_id": b["pair_id"],
            "train_source_component": train_map[a["pair_id"]], "probe_source_component": dev_map[b["pair_id"]],
            "generate_outputs": index < cfg["generation_pairs_per_operation_in_addition"]}
            for index, (a, b) in enumerate(zip(new_train[op], new_dev[op], strict=True))]
        selections[op] = original["items"][op] + additions
    metadata = {"status": "complete", "config_sha256": sha(CONFIG),
        "parent_selection_sha256": sha(original_path), "parent_local_config_sha256": sha(ROOT / cfg["parent_local_config"]),
        "parent_precision_config_sha256": sha(ROOT / cfg["parent_precision_config"]),
        "train_data": train_meta, "probe_data": dev_meta,
        "checkpoint_result_sha256": original["checkpoint_result_sha256"],
        "checkpoint_adapter_sha256": original["checkpoint_adapter_sha256"],
        "existing_pairs_per_operation": cfg["existing_pairs_per_operation"],
        "additional_pairs_per_operation": additional, "target_pairs_per_operation": cfg["target_pairs_per_operation"],
        "known_train_probe_key_overlap": 0, "known_pilot_probe_key_overlap": 0,
        "original_training_components_touching_pilot_keys": 0,
        "selection_policy": cfg["selection_policy"], "items": selections, "limitations": cfg["limitations"]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print("A1_SCM_EXPANSION_SELECTED", json.dumps({"existing_per_operation": cfg["existing_pairs_per_operation"],
        "additional_per_operation": additional, "target_per_operation": cfg["target_pairs_per_operation"],
        "total": cfg["target_pairs_per_operation"] * len(parent["operations"])}), flush=True)


if __name__ == "__main__":
    main()

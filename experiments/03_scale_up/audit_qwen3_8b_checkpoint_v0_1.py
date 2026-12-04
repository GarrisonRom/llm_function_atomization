#!/usr/bin/env python3
"""Inspect the downloaded model config, tokenizer, and safetensor index on CPU."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/base/qwen3_8b_judge"
CONTROL = ROOT / "models/base/qwen3_8b_download_control_v0_1"
DEST = CONTROL / "checkpoint_structure_audit_v0_1.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest_path = CONTROL / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if manifest["status"] != "complete" or manifest["revision"] != "b968826d9c46dd6066d109eabc6255188de91218":
        raise ValueError("Checkpoint manifest is incomplete or has wrong revision")
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text(encoding="utf8"))
    indexed = index["weight_map"]
    shards = collections.defaultdict(set)
    for key, filename in indexed.items():
        shards[filename].add(key)
    if len(shards) != 5:
        raise ValueError("Expected five indexed weight shards")
    for filename, keys in shards.items():
        with safe_open(MODEL / filename, framework="pt", device="cpu") as handle:
            actual = set(handle.keys())
        if actual != keys:
            raise ValueError(f"Safetensors index/header mismatch: {filename}")
    text = "Check the English answer and 核对中文回答。"
    chat = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    tokens = tokenizer.encode(chat, add_special_tokens=False)
    if not tokens or config.model_type != "qwen3":
        raise ValueError("Tokenizer or model type does not match the planned judge")
    result = {"status": "complete", "model_type": config.model_type, "architectures": config.architectures,
              "hidden_size": config.hidden_size, "num_hidden_layers": config.num_hidden_layers,
              "indexed_tensors": len(indexed), "shard_tensor_counts": {name: len(keys) for name, keys in sorted(shards.items())},
              "tokenizer_chat_example_tokens": len(tokens), "manifest_sha256": sha(manifest_path),
              "script_sha256": sha(Path(__file__)),
              "limitations": ["Safetensor headers and index were inspected; no model forward pass or GPU loading was run.",
                              "The complete download manifest separately records checkpoint file hashes."]}
    with DEST.open("x", encoding="utf8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("QWEN8B_CHECKPOINT_STRUCTURE_AUDIT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

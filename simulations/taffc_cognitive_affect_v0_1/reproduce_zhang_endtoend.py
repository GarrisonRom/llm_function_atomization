#!/usr/bin/env python3
"""Run seven unmodified original MDP scripts followed by the original SVM.

Downloaded authors' files are used in a temporary directory, pinned to a commit.
The local wrapper only fixes RNG seeds and selects this Python interpreter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import io
import subprocess
import sys
import tempfile
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np

import reproduce_zhang_inference as inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_zhang_full")
    args = ap.parse_args()
    if args.bootstrap < 100:
        raise ValueError("bootstrap must be >= 100")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    source_paths = dict(inf.PATHS)
    source_paths["agent"] = "Exp1_2/02_mdp_model/agent.py"
    for story in inf.EMOTIONS:
        source_paths["mdp_" + story.lower()] = f"Exp1_2/02_mdp_model/mdp_{story.lower()}.py"
    # A single pinned archive avoids GitHub's unauthenticated per-file API limit.
    archive_url = f"https://codeload.github.com/Eurus-J-Zhang/Appraisal_RL/zip/{inf.COMMIT}"
    request = urllib.request.Request(archive_url, headers={"User-Agent": "local-research-comparison/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        prefix = f"Appraisal_RL-{inf.COMMIT}/"
        blobs = {key: zf.read(prefix + path) for key, path in source_paths.items()}
    logs = []
    with tempfile.TemporaryDirectory(prefix="taffc_zhang_full_") as td:
        root = Path(td)
        (root / "data").mkdir()
        (root / "02_mdp_model").mkdir()
        (root / "data" / "classifier_train.csv").write_bytes(blobs["train"])
        (root / "02_mdp_model" / "agent.py").write_bytes(blobs["agent"])
        (root / "svm_infer.py").write_bytes(blobs["source"])
        with (root / "data" / "model_result.csv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerow(["Emotion", *inf.FEATURES])
        for idx, story in enumerate(inf.EMOTIONS):
            name = "mdp_" + story.lower() + ".py"
            (root / "02_mdp_model" / name).write_bytes(blobs["mdp_" + story.lower()])
            seed = args.seed + idx
            wrapper = ("import random,numpy as np,runpy,sys; "
                       f"random.seed({seed}); np.random.seed({seed}); "
                       "sys.path.insert(0,'02_mdp_model'); "
                       f"runpy.run_path('02_mdp_model/{name}',run_name='__main__')")
            proc = subprocess.run([sys.executable, "-c", wrapper], cwd=root, text=True,
                                  capture_output=True, timeout=900)
            logs.append({"story": story, "seed": seed, "returncode": proc.returncode,
                         "stdout": proc.stdout, "stderr": proc.stderr})
            if proc.returncode:
                raise RuntimeError(f"original MDP {story} failed: {proc.stderr[-3000:]}")
            print(f"original MDP completed: {story}", flush=True)
        generated_raw = (root / "data" / "model_result.csv").read_bytes()
        generated = inf.table(generated_raw)
        if list(generated["Emotion"]) != inf.EMOTIONS:
            raise ValueError("unexpected author-generated scenario order")
        wrapper = ("import warnings,numpy as np,runpy; "
                   "warnings.filterwarnings('ignore',category=FutureWarning); "
                   f"np.random.seed({args.seed}); runpy.run_path('svm_infer.py')")
        proc = subprocess.run([sys.executable, "-c", wrapper], cwd=root, text=True,
                              capture_output=True, timeout=900)
        logs.append({"story": "original_svm", "seed": args.seed, "returncode": proc.returncode,
                     "stdout": proc.stdout, "stderr": proc.stderr})
        if proc.returncode:
            raise RuntimeError(f"original SVM failed: {proc.stderr[-3000:]}")
        output = {"free": inf.table((root / "data" / "svm_free_0.0032_var.csv").read_bytes()),
                  "limit": inf.table((root / "data" / "svm_limit_0.014_var.csv").read_bytes())}
    train = inf.table(blobs["train"])
    original = inf.table(blobs["scenarios"])
    if list(original["Emotion"]) != inf.EMOTIONS or list(dict.fromkeys(train["Emotion"])) != inf.EMOTIONS:
        raise ValueError("author's class order changed")
    metrics, per_story = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        for kind in ("free", "limit"):
            human = inf.table(blobs["human_" + kind], sep=";")
            people = inf.response_tensor(human, kind)
            # A participant ID appears in more than one Group in the free data.
            # Keep both response groups in the original mean, but bootstrap all
            # groups belonging to the same ID as one cluster.
            group_ids = [key[0] for key, _ in human.groupby(["ID", "Group"], sort=True, dropna=False)]
            unique_ids = sorted(set(group_ids))
            cluster_sum = np.stack([people[[i for i, x in enumerate(group_ids) if x == pid]].sum(axis=0)
                                    for pid in unique_ids])
            cluster_size = np.array([sum(x == pid for x in group_ids) for pid in unique_ids])
            target = people.mean(axis=0)
            author = inf.author_probabilities(output[kind]).mean(axis=0)
            cs = output[kind]["C"].drop_duplicates().to_numpy(dtype=float)
            candidate = inf.candidate_predictions(train, generated, cs, args.seed + (0 if kind == "free" else 1000)).mean(axis=0)
            uniform = np.full((7, 7), 1 / 7)
            models = {"zhang_original_mdp_and_svm": author,
                      "candidate_one_step_shared_svm": candidate,
                      "uniform": uniform}
            rng = np.random.default_rng(args.seed + (20 if kind == "free" else 21))
            idx = rng.integers(0, len(unique_ids), size=(args.bootstrap, len(unique_ids)))
            sampled = cluster_sum[idx].sum(axis=1) / cluster_size[idx].sum(axis=1)[:, None, None]
            tv_author = np.abs(sampled - author[None]).sum(axis=2).mean(axis=1) / 2
            for name, pred in models.items():
                dist = inf.mean_tv(pred, target)
                tv = np.abs(sampled - pred[None]).sum(axis=2).mean(axis=1) / 2
                diff = tv - tv_author
                metrics.append({"condition": kind, "model": name, "response_groups": len(people),
                                "unique_id_clusters": len(unique_ids), "stories": 7,
                                "macro_tv": dist, "diff_vs_author": dist - inf.mean_tv(author, target),
                                "bootstrap_diff_low": float(np.quantile(diff, .025)),
                                "bootstrap_diff_high": float(np.quantile(diff, .975)),
                                "top_emotion_matches": int((pred.argmax(axis=1) == target.argmax(axis=1)).sum())})
            for i, story in enumerate(inf.EMOTIONS):
                for j, emotion in enumerate(inf.EMOTIONS):
                    per_story.append({"condition": kind, "story": story, "emotion": emotion,
                                      "human_average": float(target[i, j]),
                                      **{name: float(pred[i, j]) for name, pred in models.items()}})
    generated.to_csv(args.out / "reproduced_appraisal.csv", index=False)
    diff = generated.copy()
    for feature in inf.FEATURES:
        diff[feature] = generated[feature] - original[feature]
    diff.to_csv(args.out / "appraisal_minus_published.csv", index=False)
    inf.save_csv(args.out / "metrics.csv", metrics)
    inf.save_csv(args.out / "per_story_emotion.csv", per_story)
    (args.out / "execution_log.json").write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {"author_repo": "https://github.com/Eurus-J-Zhang/Appraisal_RL", "commit": inf.COMMIT,
                "archive_url": archive_url, "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
                "license": "not specified in repository", "source_paths": source_paths,
                "source_sha256": {key: hashlib.sha256(val).hexdigest() for key, val in blobs.items()},
                "seed": args.seed, "mdp_seeds": {story: args.seed + i for i, story in enumerate(inf.EMOTIONS)},
                "mdp_training": "seven original scripts, 20,000 episodes each",
                "output_source_sha256": hashlib.sha256(generated_raw).hexdigest(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "bootstrap_unit": "participant ID cluster; preserve all of its (ID,Group) response groups",
                "bootstrap_reps": args.bootstrap,
                "independence": "C distributions were selected by author using same human data; exploratory only",
                "candidate": "one-step state projection plus new SVM; not full dynamic model"}
    (args.out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"finished {args.out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the authors' exact SVM inference script locally with a seeded wrapper.

Downloads public source/data from a pinned commit to temporary local memory and
disk; no local project data is uploaded. The repository has no explicit license;
only aggregate-derived outputs and source hashes are retained in this project.
The complete Q-learning paper is *not* reproduced by this inference-only run.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.svm import SVC


COMMIT = "a6700855281be20e7e4f2bcbc23eb0b098f2e59b"
REPO = "https://api.github.com/repos/Eurus-J-Zhang/Appraisal_RL/contents/"
PATHS = {
    "source": "Exp1_2/03_model_infer/01_svm_infer.py",
    "train": "Exp1_2/data/classifier_train.csv",
    "scenarios": "Exp1_2/data/model_result.csv",
    "human_free": "Exp1_2/data/human_free.csv",
    "human_limit": "Exp1_2/data/human_limit.csv",
    "published_free": "Exp1_2/data/svm_free_0.0032_var.csv",
    "published_limit": "Exp1_2/data/svm_limit_0.014_var.csv",
}
FEATURES = ["Suddenness", "Goal_relevance", "Conduciveness", "Power"]
EMOTIONS = ["Boredom", "Fear", "Happiness", "Joy", "Pride", "Sadness", "Shame"]


def fetch(path: str) -> bytes:
    url = REPO + path + "?ref=" + COMMIT
    last_error = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "local-research-comparison/1.0"})
            with urllib.request.urlopen(req, timeout=35) as resp:
                obj = json.load(resp)
            if obj.get("encoding") != "base64":
                raise ValueError(f"unexpected GitHub response for {path}")
            return base64.b64decode(obj["content"])
        except (OSError, ValueError, KeyError, urllib.error.URLError) as ex:
            last_error = ex
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"could not fetch {path}") from last_error


def table(raw: bytes, sep: str = ",") -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(raw), sep=sep)


def response_tensor(human: pd.DataFrame, kind: str) -> np.ndarray:
    prefix = "Emo." if kind == "free" else "Em."
    columns = [prefix + name for name in EMOTIONS]
    # (ID, Group) disambiguates an ID reused in two groups in the public file.
    people = list(human.groupby(["ID", "Group"], sort=True, dropna=False))
    result = np.empty((len(people), len(EMOTIONS), len(EMOTIONS)))
    for p, (_, data) in enumerate(people):
        for j, story in enumerate(EMOTIONS):
            rows = data.loc[data["Story"] == story, columns]
            if len(rows) != 1:
                raise ValueError(f"expected one response for each person and story: {kind}/{story}")
            vector = rows.iloc[0].to_numpy(dtype=float)
            if not np.isfinite(vector).all() or (vector < 0).any() or not np.isclose(vector.sum(), 1, atol=1e-7):
                raise ValueError(f"invalid human response in {kind}/{story}")
            result[p, j] = vector
    return result


def author_probabilities(frame: pd.DataFrame) -> np.ndarray:
    # Each C draw corresponds to exactly one 7x7 story/emotion matrix.
    result = []
    for c in frame["C"].drop_duplicates():
        rows = frame.loc[frame["C"] == c]
        pivot = rows.pivot(index="Story", columns="Emotion", values="Val").reindex(index=EMOTIONS, columns=EMOTIONS)
        result.append(pivot.to_numpy(dtype=float))
    array = np.stack(result)
    if not np.isfinite(array).all() or not np.allclose(array.sum(axis=2), 1, atol=1e-7):
        raise ValueError("author output is not a valid distribution")
    return array


def one_step_affect(x: np.ndarray) -> np.ndarray:
    # Candidate's v_1/rho and u_1/rho, assuming v_0=u_0=0. Rescaling is
    # recorded explicitly: otherwise identical C has an arbitrary scale handicap.
    sudden, relevance, conduc = x[:, 0], x[:, 1], x[:, 2]
    valence = 2.0 * conduc - 1.0
    arousal = sudden * np.clip(relevance / 0.2, 0.0, 1.0)
    return np.column_stack([valence, arousal])


def mean_tv(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.abs(pred - target).sum(axis=1).mean() / 2.0)


def candidate_predictions(train: pd.DataFrame, examples: pd.DataFrame,
                          c_values: np.ndarray, seed: int) -> np.ndarray:
    x = one_step_affect(train[FEATURES].to_numpy(dtype=float))
    xt = one_step_affect(examples[FEATURES].to_numpy(dtype=float))
    labels = train["Emotion"].astype(str).to_numpy()
    predictions = []
    for i, c in enumerate(c_values):
        model = SVC(kernel="linear", C=float(c), probability=True, random_state=seed + i)
        model.fit(x, labels)
        if list(model.classes_) != EMOTIONS:
            raise ValueError("SVC class order differs from expected author order")
        predictions.append(model.predict_proba(xt))
        if (i + 1) % 10 == 0 or i + 1 == len(c_values):
            print(f"candidate fits {i + 1}/{len(c_values)}", flush=True)
    return np.stack(predictions)


def save_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "run_20261127_zhang_inference")
    args = parser.parse_args()
    if args.bootstrap < 100:
        raise ValueError("bootstrap must be >= 100")
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f"refusing to overwrite {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    blob = {key: fetch(path) for key, path in PATHS.items()}
    train, examples = table(blob["train"]), table(blob["scenarios"])
    if list(dict.fromkeys(train["Emotion"])) != EMOTIONS or list(examples["Emotion"]) != EMOTIONS:
        raise ValueError("author SVM source assumes emotion and story orders match")
    with tempfile.TemporaryDirectory(prefix="taffc_zhang_") as tmp:
        work = Path(tmp)
        (work / "data").mkdir()
        (work / "data" / "classifier_train.csv").write_bytes(blob["train"])
        (work / "data" / "model_result.csv").write_bytes(blob["scenarios"])
        (work / "author_script.py").write_bytes(blob["source"])
        # Executes the author's source unmodified; original random calls are seeded.
        wrapper = f"import numpy as np, runpy; np.random.seed({args.seed}); runpy.run_path('author_script.py')"
        print("running unmodified author SVM inference in temporary local directory", flush=True)
        proc = subprocess.run([sys.executable, "-c", wrapper], cwd=work,
                              text=True, capture_output=True, timeout=900)
        if proc.returncode:
            raise RuntimeError(f"author script failed: {proc.stderr[-3000:]}")
        paper_outputs = {
            "free": table((work / "data" / "svm_free_0.0032_var.csv").read_bytes()),
            "limit": table((work / "data" / "svm_limit_0.014_var.csv").read_bytes()),
        }
    summary, detail = [], []
    for kind in ("free", "limit"):
        human = response_tensor(table(blob["human_" + kind], sep=";"), kind)
        human_mean = human.mean(axis=0)
        paper = author_probabilities(paper_outputs[kind])
        published = author_probabilities(table(blob["published_" + kind]))
        cs = paper_outputs[kind]["C"].drop_duplicates().to_numpy(dtype=float)
        candidate = candidate_predictions(train, examples, cs, args.seed + (0 if kind == "free" else 1000))
        models = {"zhang_author_script": paper.mean(axis=0),
                  "candidate_single_step_two_state_shared_svm": candidate.mean(axis=0),
                  "author_published_output": published.mean(axis=0),
                  "uniform": np.full((7, 7), 1.0 / 7.0)}
        rng = np.random.default_rng(args.seed + (20 if kind == "free" else 21))
        idx = rng.integers(0, len(human), size=(args.bootstrap, len(human)))
        boot_means = human[idx].mean(axis=1)
        author_dist = models["zhang_author_script"]
        author_tv_boot = np.abs(boot_means - author_dist[None, :, :]).sum(axis=2).mean(axis=1) / 2
        for name, prediction in models.items():
            tv = mean_tv(prediction, human_mean)
            boot_tv = np.abs(boot_means - prediction[None, :, :]).sum(axis=2).mean(axis=1) / 2
            boot_diff = boot_tv - author_tv_boot
            summary.append({"condition": kind, "model": name, "n_people_groups": len(human),
                            "n_stories": 7, "n_model_draws": len(cs) if name.startswith("candidate") or name == "zhang_author_script" else len(published) if name == "author_published_output" else 0,
                            "macro_total_variation": tv,
                            "bootstrap_tv_low": float(np.quantile(boot_tv, .025)),
                            "bootstrap_tv_high": float(np.quantile(boot_tv, .975)),
                            "diff_vs_author": tv - mean_tv(author_dist, human_mean),
                            "bootstrap_diff_low": float(np.quantile(boot_diff, .025)),
                            "bootstrap_diff_high": float(np.quantile(boot_diff, .975)),
                            "top_emotion_matches": int((prediction.argmax(axis=1) == human_mean.argmax(axis=1)).sum())})
        for i, story in enumerate(EMOTIONS):
            source = examples.loc[examples["Emotion"] == story].iloc[0]
            for j, emotion in enumerate(EMOTIONS):
                detail.append({"condition": kind, "story": story, "emotion": emotion,
                               **{f"input_{feature}": float(source[feature]) for feature in FEATURES},
                               "human_average": float(human_mean[i, j]),
                               **{name: float(p[i, j]) for name, p in models.items()}})
    save_csv(args.out / "metrics.csv", summary)
    save_csv(args.out / "per_story_emotion.csv", detail)
    metadata = {"author_repo": "https://github.com/Eurus-J-Zhang/Appraisal_RL", "pinned_commit": COMMIT,
                "repo_license_at_inspection": "not specified", "paths": PATHS,
                "source_sha256": {key: hashlib.sha256(value).hexdigest() for key, value in blob.items()},
                "local_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "seed": args.seed, "bootstrap": args.bootstrap, "bootstrap_unit": "(ID, Group) participant cluster",
                "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                "python": sys.version,
                "scope": "Author unmodified SVM inference only; upstream MDP model and story design not rerun.",
                "candidate_scope": "One-step zero-state projection of candidate v,u with a newly trained shared SVM; not complete dynamic model.",
                "important_limit": "Original C distributions were selected using these human datasets; no independent final test."}
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "summary_rows": len(summary), "detail_rows": len(detail)}))


if __name__ == "__main__":
    main()

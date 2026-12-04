#!/usr/bin/env python3
"""Freeze a review-quarantined test view without modifying either source version."""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "data/processed/functional_atoms/v0.9.1"
SUPPLEMENT = ROOT / "data/processed/functional_atoms/v0.10.1"
OUTPUT = ROOT / "data/processed/functional_atoms/v0.10.2"
POLICY = ROOT / "configs/data/test_reference_quarantine_v0_10_2.json"
REVIEW = ROOT / "outputs/data_audits/functional_atoms_v0_10_1/test_reference_review.json"
SAMPLE = ROOT / "outputs/data_audits/functional_atoms_v0_10_1/test_sample.jsonl"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pairs(folder):
    with (folder / "final_test/requests.jsonl").open(encoding="utf-8") as q, \
         (folder / "final_test/references.jsonl").open(encoding="utf-8") as a:
        for qline, aline in zip(q, a, strict=True):
            request, reference = json.loads(qline), json.loads(aline)
            if request["sample_id"] != reference["sample_id"]:
                raise ValueError("test request/reference mismatch")
            yield request, reference


def write(out, record):
    out.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    review = json.loads(REVIEW.read_text(encoding="utf-8"))
    if digest(SAMPLE) != review["sample_sha256"]:
        raise ValueError("Sample and review do not match")
    parent_manifest = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    supplement_manifest = json.loads((SUPPLEMENT / "manifest.json").read_text(encoding="utf-8"))
    if digest(PARENT / "manifest.json") != supplement_manifest["parent_manifest_sha256"]:
        raise ValueError("Supplement parent mismatch")
    for folder, manifest in ((PARENT,parent_manifest),(SUPPLEMENT,supplement_manifest)):
        for rel in ("final_test/requests.jsonl", "final_test/references.jsonl"):
            if digest(folder / rel) != manifest["artifacts_sha256"][rel]:
                raise ValueError(f"Test input hash mismatch: {folder}/{rel}")
    requested_parent = set(policy["parent_sample_ids"])
    requested_supplement = set(policy["supplement_sample_ids"])
    source_rows = {(x["dataset_id"],x["source_file"],x["source_row_index"]) for x in policy["parent_source_records"]}
    hit_parent, hit_supplement, hit_source = set(), set(), set()
    excluded_parent, excluded, counts, ids = set(), [], collections.Counter(), set()
    stage = Path(tempfile.mkdtemp(prefix=".v0.10.2-staging-",dir=OUTPUT.parent))
    (stage / "final_test").mkdir(); (stage / "review").mkdir()
    with (stage / "final_test/requests.jsonl").open("w",encoding="utf-8",newline="\n") as qout, \
         (stage / "final_test/references.jsonl").open("w",encoding="utf-8",newline="\n") as aout:
        for folder, name in ((PARENT,"parent"),(SUPPLEMENT,"supplement")):
            print("CURATE_TEST",name,flush=True)
            for request, reference in pairs(folder):
                sid = request["sample_id"]
                source = reference.get("source",{})
                source_key = (source.get("dataset_id"),source.get("source_file"),source.get("source_row_index"))
                why = []
                if name == "parent" and sid in requested_parent:
                    why.append("sample_id_in_review_quarantine"); hit_parent.add(sid)
                if name == "parent" and source_key in source_rows:
                    why.append("source_record_in_review_quarantine"); hit_source.add(source_key)
                if name == "supplement" and sid in requested_supplement:
                    why.append("sample_id_in_review_quarantine"); hit_supplement.add(sid)
                parents = set(reference.get("construction",{}).get("parent_sample_ids",[]))
                if name == "supplement" and parents.intersection(excluded_parent):
                    why.append("derived_from_quarantined_parent")
                if why:
                    if name == "parent": excluded_parent.add(sid)
                    excluded.append({"sample_id":sid,"input_version":name,"reasons":why})
                    continue
                if sid in ids: raise ValueError(f"Duplicate test id: {sid}")
                ids.add(sid)
                counts[(name,request["operation"],request["function_id"],request["language"])] += 1
                write(qout,request);write(aout,reference)
    if hit_parent != requested_parent or hit_supplement != requested_supplement or hit_source != source_rows:
        raise ValueError("Not all explicitly quarantined test items or source rows were found")
    stats = {"by_origin_operation":{}, "by_origin_function":{}, "by_origin_language":{}}
    for (origin,operation,function,language),n in sorted(counts.items()):
        for key,k in (("by_origin_operation",f"{origin}/{operation}"),("by_origin_function",f"{origin}/{function}"),
                      ("by_origin_language",f"{origin}/{language}")):
            stats[key][k] = stats[key].get(k,0)+n
    stats.update(test_records=len(ids),excluded_records=len(excluded), excluded_by_origin=dict(collections.Counter(x["input_version"] for x in excluded)))
    (stage / "review/counts.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (stage / "review/quarantine.json").write_text(json.dumps(excluded,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    artifacts = {p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    training = []
    for folder,manifest in ((PARENT,parent_manifest),(SUPPLEMENT,supplement_manifest)):
        for split in ("candidate_train","candidate_validation"):
            rel=f"master/{split}.jsonl"
            training.append({"version":manifest["version"],"split":split,"path":str((folder/rel).relative_to(ROOT)).replace("\\","/"),
                             "sha256":manifest["artifacts_sha256"][rel]})
    result = {"dataset_id":"functional_atoms","version":"v0.10.2","kind":"curated_test_with_training_overlay",
        "status":"assistant_sample_curated_not_independent_human_validated", "created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "parent_manifest_sha256":digest(PARENT/"manifest.json"),"supplement_manifest_sha256":digest(SUPPLEMENT/"manifest.json"),
        "review_sha256":digest(REVIEW),"quarantine_policy_sha256":digest(POLICY),"generator_sha256":digest(Path(__file__)),
        "train_and_validation_components":training,"test_records":len(ids),"quarantined_test_records":len(excluded),
        "test_artifacts_sha256":artifacts,
        "limits":["The review was performed by an assistant, not an independent human rater. Remaining labels and rights are unreviewed.",
                  "The review inspected a small non-proportional sample; exclusions do not prove that all remaining references are valid.",
                  "Synthetic constraints, code and exact-span redactions are narrow tasks; natural coverage and multilingual instruction coverage are incomplete.",
                  "Known source groups are held out; unmeasured paraphrases, translations and model pretraining exposure remain possible.",
                  "No model has been trained or evaluated on this version; do not mix older versions or auxiliary pools."]}
    (stage / "manifest.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    stage.rename(OUTPUT)
    print("CURATED",len(ids),"QUARANTINED",len(excluded),dict(collections.Counter(x["input_version"] for x in excluded)),flush=True)


if __name__ == "__main__":
    main()

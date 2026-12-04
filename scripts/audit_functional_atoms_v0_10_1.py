#!/usr/bin/env python3
"""Independently audit v0.10.1 rules, parent links, partitions and test sample.

This does not certify semantic correctness, license rights or perform human review.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import json
import re
from pathlib import Path
import sys

import safe_code_verifier_v0_10 as safe_code

ROOT = Path(__file__).resolve().parents[1]
VERSION = ROOT / "data/processed/functional_atoms/v0.10.1"
PARENT = ROOT / "data/processed/functional_atoms/v0.9.1"
OUTPUT = ROOT / "outputs/data_audits/functional_atoms_v0_10_1"
SAMPLE_SEED = "independent-project-test-sample-v0101-2026-11-15"
SPLITS = ("candidate_train", "candidate_validation", "final_test")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows(version, split):
    if split != "final_test":
        with (version / "master" / (split + ".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    else:
        with (version / "final_test/requests.jsonl").open(encoding="utf-8") as q, \
             (version / "final_test/references.jsonl").open(encoding="utf-8") as a:
            for qline, aline in zip(q, a, strict=True):
                request, reference = json.loads(qline), json.loads(aline)
                if request["sample_id"] != reference["sample_id"]:
                    raise ValueError("Test request/reference misalignment")
                yield {**reference, **request}


def recompute_choice(case):
    fields, limits = case["fields"], case["limits"]
    states = []
    for item in case["candidates"]:
        values = [item[fields["cost"]], item[fields["minimum"]], item[fields["maximum"]]]
        results = [None if values[0] is None else values[0] <= limits["maximum_cost"],
                   None if values[1] is None else values[1] >= limits["minimum_requirement"],
                   None if values[2] is None else values[2] <= limits["maximum_requirement"]]
        state = "ineligible" if False in results else ("unknown" if None in results else "eligible")
        states.append((item, state, results))
    if any(s == "unknown" for _,s,_ in states):
        return None, "insufficient_data", states
    eligible = [item for item,s,_ in states if s == "eligible"]
    if not eligible:
        return None, "no_eligible_candidate", states
    return sorted(eligible, key=lambda x: (x[fields["cost"]], x["id"]))[0]["id"], "lowest_cost_eligible_then_id", states


CLAIM = re.compile(r"^Candidate ([A-F]) has ([a-z_]+) equal to (-?\d+)\.$")
BASE_SAMPLE_FUNCTIONS = {
    "answer_from_given_passage", "summarization_given_material", "math_word_problem", "complete_python_function",
    "adversarial_nli_relation", "evidence_relation_with_evidence", "claim_evidence_relation", "response_hallucination_given_material",
    "grounded_reading_choice", "choose_response_given_material", "choose_exact_quote_in_passage", "multiple_choice",
    "code_edit_from_commit_description", "coedit_paraphrase", "coedit_gec", "counterfactual_exact_year_edit",
}


def sample_stratum(scope, row):
    fn = row["function_id"]
    if scope == "parent":
        if fn not in BASE_SAMPLE_FUNCTIONS:
            return None
        if fn == "answer_from_given_passage" and row.get("language") != "en":
            return None
        if fn == "grounded_reading_choice" and row.get("language") != "en":
            return None
        return "parent/" + fn
    if fn == "multi_constraint_choice_or_abstain":
        return "supplement/" + fn + "/" + row["reference"]["reason"]
    if fn == "executable_python_repair_synthetic":
        kind = int(row["sample_id"].rsplit(":", 1)[1]) % 8
        return "supplement/" + fn + "/kind_" + str(kind) if kind in (0,1,7) else None
    if fn == "multilingual_exact_span_redaction":
        return "supplement/" + fn + "/" + row["language"] if row["language"] in ("en","ja","ar") else None
    if fn in ("itemized_response_check_synthetic", "itemized_response_check_anli", "itemized_response_check_scifact"):
        return "supplement/" + fn
    return None


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite audit {OUTPUT}")
    manifest = json.loads((VERSION / "manifest.json").read_text(encoding="utf-8"))
    parent_manifest = json.loads((PARENT / "manifest.json").read_text(encoding="utf-8"))
    issues, examples, counts = collections.Counter(), collections.defaultdict(list), collections.Counter()
    sample, ids, groups, links = {}, set(), {}, collections.defaultdict(list)

    def issue(key, sid):
        issues[key] += 1
        if len(examples[key]) < 5:
            examples[key].append(sid)

    def save_sample(scope, row):
        stratum = sample_stratum(scope, row)
        if stratum is None:
            return
        rank = hashlib.sha256((SAMPLE_SEED + "|" + row["sample_id"]).encode()).hexdigest()
        if stratum not in sample or rank < sample[stratum][0]:
            sample[stratum] = (rank, row)

    if digest(PARENT / "manifest.json") != manifest["parent_manifest_sha256"]:
        issue("parent_manifest_hash_mismatch", "manifest")
    for name, expected in manifest["artifacts_sha256"].items():
        if digest(VERSION / name) != expected:
            issue("supplement_hash_mismatch", name)
    for split in SPLITS:
        print("AUDIT_SUPPLEMENT", split, flush=True)
        for row in rows(VERSION, split):
            sid, fn = row["sample_id"], row["function_id"]
            if sid in ids:
                issue("duplicate_supplement_id", sid)
            ids.add(sid)
            counts[(split, fn)] += 1
            if split == "final_test":
                save_sample("supplement", row)
            for group in row["group_keys"]:
                old = groups.setdefault(group, split)
                if old != split:
                    issue("supplement_group_crosses_splits", sid)
            inp, ref = row["input"], row["reference"]
            if fn == "multi_constraint_choice_or_abstain":
                decision, reason, states = recompute_choice(inp["case"])
                if (ref["decision"] != decision or ref["reason"] != reason or ref["abstain"] != (decision is None) or
                    len(ref["candidate_assessments"]) != len(states)):
                    issue("constraint_decision_mismatch", sid)
                else:
                    for (item,state,checks), observed in zip(states,ref["candidate_assessments"],strict=True):
                        if (observed["candidate_id"] != item["id"] or observed["status"] != state or
                            [c["passes"] for c in observed["checks"]] != checks or
                            any(c["observed"] != item[c["field"]] for c in observed["checks"])):
                            issue("constraint_evidence_mismatch", sid)
            elif fn == "itemized_response_check_synthetic":
                case = inp["case"]
                lookup = {c["id"]: c for c in case["candidates"]}
                if len(inp["candidate_response"]) != len(ref["items"]):
                    issue("synthetic_judge_item_count", sid)
                else:
                    for statement, answer in zip(inp["candidate_response"],ref["items"],strict=True):
                        match = CLAIM.fullmatch(statement["text"])
                        if not match:
                            issue("synthetic_judge_claim_parse", sid); continue
                        cid, field, proposed = match.group(1), match.group(2), int(match.group(3))
                        actual = lookup[cid][field]
                        label = "insufficient_information" if actual is None else ("supported" if actual == proposed else "contradicted")
                        explanation = (f"The table reports {cid}.{field} as {actual}; the claim states {proposed}." if actual is not None
                                       else f"The table does not report {cid}.{field}.")
                        if (answer["item_id"] != statement["item_id"] or answer["label"] != label or
                            answer["evidence"] != {"candidate_id":cid,"field":field,"observed":actual} or answer["explanation"] != explanation):
                            issue("synthetic_judge_evidence_mismatch", sid)
            elif fn == "multilingual_exact_span_redaction":
                text, old, marker = inp["original_text"], inp["old_text"], inp["replacement"]
                span = ref["original_span"]; start, end = span["start_char"], span["end_char"]
                if not (text.count(old) == 1 and text[start:end] == old == span["text"] and marker not in text and
                        ref["output_text"] == text[:start] + marker + text[end:]):
                    issue("edit_reference_mismatch", sid)
            elif fn == "executable_python_repair_synthetic":
                cases = inp["public_tests"] + ref["hidden_tests"]
                try:
                    solution = safe_code.verify(ref["corrected_code"], cases)
                    buggy = safe_code.verify(inp["original_code"], cases)
                    if not solution["all_passed"]:
                        issue("corrected_code_fails_io", sid)
                    if buggy["all_passed"]:
                        issue("buggy_code_passes_all_io", sid)
                    counts[(split,"code_cases_checked")] += len(cases)
                except Exception as exc:
                    issue("code_verifier_rejected:" + type(exc).__name__, sid)
            for index, parent_id in enumerate(row.get("construction",{}).get("parent_sample_ids", [])):
                links[parent_id].append((split, row, index))

    expected_count = len(links)
    for split in SPLITS:
        print("AUDIT_PARENT_LINKS", split, flush=True)
        for parent in rows(PARENT, split):
            if split == "final_test":
                save_sample("parent", parent)
            sid = parent["sample_id"]
            for expected_split, derived, i in links.pop(sid, []):
                did, fn = derived["sample_id"], derived["function_id"]
                if split != expected_split or not set(parent["group_keys"]).issubset(derived["group_keys"]):
                    issue("parent_split_or_group_mismatch", did)
                inp, ref = derived["input"], derived["reference"]
                if fn == "multilingual_exact_span_redaction":
                    spans = parent["reference"].get("acceptable_source_spans", [])
                    if (parent["input"]["passage"] != inp["original_text"] or
                        not any(s.get("text") == inp["old_text"] for s in spans) or
                        parent["source"] != derived["source"]):
                        issue("redaction_parent_mismatch", did)
                elif fn == "itemized_response_check_anli":
                    if (parent["input"]["premise"] != inp["material"] or
                        parent["input"]["hypothesis"] != inp["candidate_response"][i]["text"] or
                        parent["reference"]["label"] != ref["items"][i]["label"] or
                        parent["reference"].get("annotator_reason") != ref["items"][i]["source_annotator_reason"]):
                        issue("anli_parent_mismatch", did)
                elif fn == "itemized_response_check_scifact":
                    if (parent["input"]["claim"] != inp["candidate_response"][i]["text"] or
                        parent["input"]["sentences"] != inp["materials"][i]["sentences"] or
                        parent["reference"]["label"] != ref["items"][i]["label"] or
                        parent["reference"]["evidence_sets"] != ref["items"][i]["evidence_sets"]):
                        issue("scifact_parent_mismatch", did)
    for sid in links:
        issue("missing_parent_sample", sid)
    for name in ("master/candidate_train.jsonl", "master/candidate_validation.jsonl", "final_test/requests.jsonl", "final_test/references.jsonl"):
        if digest(PARENT / name) != parent_manifest["artifacts_sha256"][name]:
            issue("parent_artifact_hash_mismatch", name)
    for key, expected in manifest["counts"]["by_split_function"].items():
        split, function = key.split("/",1)
        if counts[(split,function)] != expected:
            issue("manifest_count_mismatch", key)

    OUTPUT.mkdir(parents=True)
    with (OUTPUT / "test_sample.jsonl").open("w",encoding="utf-8",newline="\n") as out:
        for stratum,(rank,row) in sorted(sample.items()):
            out.write(json.dumps({"stratum":stratum,"sample_rank":rank,"review_status":"not_reviewed","sample":row},ensure_ascii=False) + "\n")
    result = {"status":"automated_checks_only_not_human_review", "created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "dataset_manifest_sha256":digest(VERSION / "manifest.json"), "parent_manifest_sha256":digest(PARENT / "manifest.json"),
        "supplement_records":len(ids), "source_parent_ids_expected":expected_count,
        "source_parent_ids_missing":len(links), "known_supplement_groups_crossing_splits":issues["supplement_group_crosses_splits"],
        "counts":{"/".join(k):v for k,v in sorted(counts.items())}, "issues":dict(issues), "issue_examples":dict(examples),
        "test_sample_seed":SAMPLE_SEED, "test_sample_strata":sorted(sample), "test_sample_count":len(sample),
        "test_sample_sha256":digest(OUTPUT / "test_sample.jsonl"),
        "limits":["Rule and link checks do not independently confirm semantic labels or licensing.",
                  "Derived samples inherit known parent groups; unknown paraphrases and pretraining exposure remain unmeasured.",
                  "The code verifier interprets a narrow AST subset and cannot validate arbitrary Python programs.",
                  "Test sample selection is not itself a review; record the reviewer, evidence and unresolved findings separately."]}
    (OUTPUT / "audit.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("AUDIT_COMPLETE", "records",len(ids), "issues",sum(issues.values()), "sample",len(sample), flush=True)
    if issues:
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a provenance-preserving supplement to the frozen v0.9.1 partitions.

No external model is used. Synthetic tasks and source-derived tasks remain distinct.
The supplement is an overlay, not a copy of the 3 GB parent training set.
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import heapq
import json
import random
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data/functional_atoms_v0_10_1.json"
SPLITS = ("candidate_train", "candidate_validation", "final_test")
MARK = "[REDACTED]"


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_line(out, value):
    out.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")


def random_for(seed, *parts):
    return random.Random(int(sha(seed + "|" + "|".join(map(str, parts))), 16))


def original_records(parent, split):
    if split != "final_test":
        with (parent / "master" / (split + ".jsonl")).open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    else:
        with (parent / "final_test/requests.jsonl").open(encoding="utf-8") as requests, \
             (parent / "final_test/references.jsonl").open(encoding="utf-8") as references:
            for request, reference in zip(requests, references, strict=True):
                q, a = json.loads(request), json.loads(reference)
                if q["sample_id"] != a["sample_id"]:
                    raise ValueError("Parent test request/reference mismatch")
                yield {**a, **q}


def source_generated(name):
    return {"dataset_id": name, "revision": "v0.10.1", "source_url": None,
            "declared_license": "project_generated_not_assigned", "rights_review": "not_reviewed"}


def row_base(sid, op, function, language, split, source, groups, inp, ref, origin, notes):
    return {"schema_version": "functional_atoms_v0.10.1_supplement", "sample_id": sid,
            "operation": op, "function_id": function, "domain": inp.get("domain", "unspecified"),
            "language": language, "candidate_split": split, "source": source, "group_keys": groups,
            "input": inp, "reference": ref,
            "quality": {"reference_origin": origin, "review_status": "not_reviewed", "notes": notes},
            "method_readiness": {"prompt_skill": "candidate_task_only", "sft": "reference_needs_review",
                                 "dpo": "missing_reviewed_preference_pair", "nlft": "missing_reviewed_model_feedback",
                                 "rl": "candidate_rule_needs_independent_validation"}}


DOMAINS = {
    "candidate_train": [
        ("server", "monthly_cost", "memory_gb", "latency_ms"),
        ("warehouse", "daily_cost", "capacity_units", "turnaround_hours"),
        ("vehicle", "rental_cost", "seat_count", "fuel_liters"),
        ("printing", "job_cost", "pages_per_minute", "delivery_days"),
    ],
    "candidate_validation": [("classroom", "daily_cost", "seat_count", "commute_minutes")],
    "final_test": [("freight", "shipment_cost", "capacity_kg", "delivery_hours")],
}


def make_table_case(seed, split, index):
    r = random_for(seed, "table", split, index)
    domain, cost, minimum, maximum = r.choice(DOMAINS[split])
    budget, floor, ceiling = r.randint(90, 300), r.randint(15, 70), r.randint(30, 100)
    n = r.randint(3, 6)
    scenario = index % 4
    roles = (["ok"] + ["fail"] * (n - 1) if scenario == 0 else
             ["ok", "ok"] + ["fail"] * (n - 2) if scenario == 1 else
             ["fail"] * n if scenario == 2 else
             ["unknown", r.choice(["ok", "fail"])] + ["fail"] * (n - 2))
    r.shuffle(roles)
    candidates = []
    for i, role in enumerate(roles):
        item = {"id": chr(65 + i), cost: budget - r.randint(0, 55),
                minimum: floor + r.randint(0, 35), maximum: max(0, ceiling - r.randint(0, 25))}
        key = r.choice((cost, minimum, maximum))
        if role == "fail":
            item[key] = {cost: budget + r.randint(1, 35), minimum: floor - r.randint(1, min(floor, 15)),
                         maximum: ceiling + r.randint(1, 35)}[key]
        elif role == "unknown":
            item[key] = None
        candidates.append(item)
    return {"domain": domain, "fields": {"cost": cost, "minimum": minimum, "maximum": maximum},
            "limits": {"maximum_cost": budget, "minimum_requirement": floor, "maximum_requirement": ceiling},
            "candidates": candidates}


def table_assess(case):
    f, lim = case["fields"], case["limits"]
    out = []
    for c in case["candidates"]:
        checks = []
        for name, cmp, limit in ((f["cost"], "<=", lim["maximum_cost"]),
                                 (f["minimum"], ">=", lim["minimum_requirement"]),
                                 (f["maximum"], "<=", lim["maximum_requirement"])):
            value = c[name]
            ok = None if value is None else (value <= limit if cmp == "<=" else value >= limit)
            checks.append({"field": name, "observed": value, "operator": cmp, "limit": limit, "passes": ok})
        status = "ineligible" if any(z["passes"] is False for z in checks) else (
            "unknown" if any(z["passes"] is None for z in checks) else "eligible")
        out.append({"candidate_id": c["id"], "status": status, "checks": checks})
    eligible = [c for c, a in zip(case["candidates"], out, strict=True) if a["status"] == "eligible"]
    if any(a["status"] == "unknown" for a in out):
        decision, reason = None, "insufficient_data"
    elif not eligible:
        decision, reason = None, "no_eligible_candidate"
    else:
        decision = min(eligible, key=lambda x: (x[f["cost"]], x["id"]))["id"]
        reason = "lowest_cost_eligible_then_id"
    return {"decision": decision, "abstain": decision is None, "reason": reason, "candidate_assessments": out}


def table_rows(seed, split, index):
    case = make_table_case(seed, split, index)
    gid = "v010_table:" + sha(json.dumps(case, sort_keys=True))
    sid = f"v010:table:{split}:{index}"
    choose_input = {"domain": case["domain"], "case": case,
        "instruction": "Assess every candidate against all three limits. If any candidate with no failed limit has a missing value, abstain. If none is eligible, abstain. Otherwise select the eligible candidate with the lowest cost; break equal costs by candidate ID. Report the checks and decision. Null means unreported."}
    choose = row_base(sid + ":choose", "choose", "multi_constraint_choice_or_abstain", "en", split,
        source_generated("synthetic_constraint_tables_v010"), [gid], choose_input, table_assess(case),
        "deterministic_synthetic_rule", ["Synthetic structured scenarios; no human reference annotation."])
    r = random_for(seed, "statements", split, index)
    fields = list(case["fields"].values())
    response, references = [], []
    for k in range(4):
        candidate = r.choice(case["candidates"]); field = r.choice(fields); observed = candidate[field]
        if observed is None:
            proposed, relation = r.randint(1, 150), "insufficient_information"
        else:
            proposed = observed if (index + k) % 2 == 0 else observed + r.choice([-3, -1, 1, 3])
            relation = "supported" if proposed == observed else "contradicted"
        claim = f"Candidate {candidate['id']} has {field} equal to {proposed}."
        item_id = f"s{k + 1}"
        response.append({"item_id": item_id, "text": claim})
        explanation = (f"The table reports {candidate['id']}.{field} as {observed}; the claim states {proposed}."
                       if observed is not None else f"The table does not report {candidate['id']}.{field}.")
        references.append({"item_id": item_id, "label": relation,
            "evidence": {"candidate_id": candidate["id"], "field": field, "observed": observed},
            "explanation": explanation})
    judge_input = {"domain": case["domain"], "case": case, "candidate_response": response,
        "instruction": "For each numbered statement, decide whether the supplied table supports it, contradicts it, or lacks the value. Cite the candidate and field and explain. Treat the table as the complete supplied evidence; null means unreported."}
    judge = row_base(sid + ":judge", "judge", "itemized_response_check_synthetic", "en", split,
        source_generated("synthetic_constraint_tables_v010"), [gid], judge_input, {"items": references},
        "deterministic_synthetic_rule", ["Labels, field citations and explanations are program-generated; they are not human annotations."])
    return choose, judge


def code_case(seed, split, index, attempt):
    r = random_for(seed, "code", split, index, attempt)
    kind = index % 8
    if kind == 0:
        a, b = r.randint(1, 80), r.randint(1, 3000)
        spec = f"Return {a} times x plus {b}."
        good, bad = f"{a} * x + {b}", f"{a} * x - {b}"
        args, calc = [[v] for v in [-2, 0, 3, -7, 1, 11]], lambda x: a*x+b
        params = [a, b]
    elif kind == 1:
        t, f = r.randint(-1000, 1000), r.randint(-5000, -1001)
        spec = f"Return x when x is at least {t}; otherwise return {f}."
        good, bad = f"x if x >= {t} else {f}", f"x if x > {t} else {f}"
        args, calc = [[v] for v in [t, t-1, t+1, t-2, t+2, t+3]], lambda x: x if x >= t else f
        params = [t, f]
    elif kind == 2:
        lo, hi = r.randint(-3000, -1), r.randint(1, 3000)
        spec = f"Clamp x to the inclusive interval [{lo}, {hi}]."
        good, bad = f"max({lo}, min(x, {hi}))", f"min({lo}, max(x, {hi}))"
        args, calc = [[v] for v in [lo-3, 0, hi+3, lo, hi, hi+2]], lambda x: max(lo,min(x,hi))
        params = [lo, hi]
    elif kind == 3:
        d, fee = r.choice([x for x in range(1, 91) if x != 50]), r.randint(1, 3000)
        spec = f"Apply a {d}% discount to integer price, round down to an integer, then add {fee}."
        good, bad = f"(price * (100 - {d})) // 100 + {fee}", f"(price * {d}) // 100 + {fee}"
        args, calc = [[v] for v in [0,100,387,1,199,1000]], lambda price: (price*(100-d))//100+fee
        params = [d, fee]
    elif kind == 4:
        d, shift = r.randint(2, 100), r.randint(1, 3000)
        if shift % d == 0:
            shift += 1
        spec = f"Add {shift} to x, then round down to a multiple of {d} using Python floor division."
        good, bad = f"((x + {shift}) // {d}) * {d}", f"(x // {d}) * {d} + {shift}"
        args, calc = [[v] for v in [-3,0,7,-9,11,100]], lambda x: ((x+shift)//d)*d
        params = [d, shift]
    elif kind == 5:
        a, b = r.randint(1, 80), r.randint(1, 3000)
        spec = f"Return {a} times the absolute value of x plus {b}."
        good, bad = f"{a} * abs(x) + {b}", f"{a} * x + {b}"
        args, calc = [[v] for v in [-2,0,3,-7,1,11]], lambda x: a*abs(x)+b
        params = [a, b]
    elif kind == 6:
        a, b = r.randint(-1000, 1000), r.randint(-1000, 1000)
        spec = f"Return the smaller of x plus {a} and y plus {b}."
        good, bad = f"min(x + {a}, y + {b})", f"max(x + {a}, y + {b})"
        args, calc = [[0,0],[7,-1],[-9,3],[4,10],[-2,-3],[11,0]], lambda x,y: min(x+a,y+b)
        params = [a, b]
    else:
        suffix = "-" + str(r.randint(100000, 999999))
        spec = f"Strip leading and trailing whitespace from text, lowercase it, and append {suffix!r}."
        good, bad = f"text.strip().lower() + {suffix!r}", f"text.lower() + {suffix!r}"
        args, calc = [[v] for v in ["  HELLO "," X","Y  "," MiXeD "," A ","  K"]], lambda text: text.strip().lower()+suffix
        params = [suffix]
    name = "price" if kind == 3 else "text" if kind == 7 else "x, y" if kind == 6 else "x"
    correct, buggy = f"def solve({name}):\n    return {good}\n", f"def solve({name}):\n    return {bad}\n"
    tests = [{"args": a, "expected": calc(*a)} for a in args]
    return kind, params, spec, buggy, correct, tests


def code_row(seed, split, index, seen):
    attempt = 0
    while True:
        kind, params, spec, buggy, correct, tests = code_case(seed, split, index, attempt)
        key = sha(json.dumps([kind, params], sort_keys=True))
        if key not in seen:
            seen.add(key)
            break
        attempt += 1
    inp = {"domain": "synthetic_python", "instruction": "Repair the function to meet the specification. Return the complete Python function.",
           "specification": spec, "original_code": buggy, "public_tests": tests[:3]}
    ref = {"corrected_code": correct, "hidden_tests": tests[3:], "function_name": "solve",
           "verification_contract": "restricted_ast_interpreter_with_public_and_hidden_io"}
    return row_base(f"v010:code:{split}:{index}", "change", "executable_python_repair_synthetic", "en", split,
        source_generated("synthetic_python_repair_v010"), ["v010_code:" + key], inp, ref,
        "deterministic_synthetic_rule", ["One-expression synthetic functions; I/O examples do not prove correctness for all inputs."])


def edit_candidate(row):
    if row.get("function_id") != "answer_from_given_passage":
        return None
    passage = row.get("input", {}).get("passage")
    spans = row.get("reference", {}).get("acceptable_source_spans") or []
    if not isinstance(passage, str) or MARK in passage:
        return None
    for s in spans:
        text = s.get("text"); start = s.get("start_char"); end = s.get("end_char")
        if not (isinstance(text, str) and 2 <= len(text) <= 80 and "\n" not in text and passage.count(text) == 1):
            continue
        if isinstance(start, int) and isinstance(end, int) and passage[start:end] == text:
            return passage, text, start, end
        # TyDiQA preserves absolute document byte offsets, not character offsets
        # relative to this extracted passage. Locate only a unique exact text.
        if isinstance(s.get("start_byte"), int) and isinstance(s.get("end_byte"), int):
            start = passage.index(text)
            return passage, text, start, start + len(text)
    return None


def edit_row(parent, split, selected):
    passage, old, start, end = selected
    inp = {"domain": "source_passage_exact_redaction", "instruction": "Replace the exact indicated text with [REDACTED] once. Return the complete passage and change nothing else.",
           "original_text": passage, "old_text": old, "replacement": MARK}
    ref = {"output_text": passage[:start] + MARK + passage[end:], "original_span": {"start_char": start, "end_char": end, "text": old},
           "preservation_contract": "all_characters_outside_the_single_span_unchanged"}
    row = row_base(parent["sample_id"] + ":v010:redact", "change", "multilingual_exact_span_redaction", parent["language"], split,
        parent["source"], parent["group_keys"], inp, ref, "deterministic_rule_over_source_span",
        ["English instruction with a source-language passage; redaction is not translation or general semantic editing.",
         "Source content and rights are unreviewed; the marker is an artificial edit, not a factual statement."])
    row["construction"] = {"parent_sample_ids": [parent["sample_id"]]}
    return row


def anli_rows(groups, split):
    for _, candidates in sorted(groups.items()):
        candidates.sort(key=lambda x: x["sample_id"])
        distinct = []; seen = set()
        for p in candidates:
            h = p["input"]["hypothesis"].strip().casefold()
            if h not in seen:
                seen.add(h); distinct.append(p)
        for start in range(0, len(distinct) - 1, 3):
            batch = distinct[start:start + 3]
            if len(batch) < 2:
                continue
            ids = [p["sample_id"] for p in batch]
            group_keys = sorted({k for p in batch for k in p["group_keys"]})
            inp = {"domain": "adversarial_nli", "material": batch[0]["input"]["premise"],
                   "candidate_response": [{"item_id": f"s{i+1}", "text": p["input"]["hypothesis"]} for i,p in enumerate(batch)],
                   "instruction": "For each item in the candidate response, classify its relation to the material as entailment, contradiction, or neutral, and explain using the material. Neutral means neither entailed nor contradicted by the supplied material."}
            items = [{"item_id": f"s{i+1}", "label": p["reference"]["label"],
                      "source_annotator_reason": p["reference"]["annotator_reason"],
                      "evidence_scope": "full_material_no_source_span_annotation", "source_sample_id": p["sample_id"]}
                     for i,p in enumerate(batch)]
            source = dict(batch[0]["source"]); source["parent_records"] = [p["source"] for p in batch]
            row = row_base("v010:anli:" + sha("|".join(ids))[:24], "judge", "itemized_response_check_anli",
                "en", split, source, group_keys, inp, {"items": items}, "source_labels_and_annotator_reasons",
                ["Source rationales and labels are unreviewed; the complete premise is the evidence, not an annotated evidence span.",
                 "Individual hypotheses were combined into a numbered response; this is not an original naturally authored multi-sentence answer."])
            row["construction"] = {"parent_sample_ids": ids}
            yield row


def scifact_rows(records, split):
    records.sort(key=lambda x: x["sample_id"])
    for start in range(0, len(records) - 1, 2):
        batch = records[start:start+2]; ids = [p["sample_id"] for p in batch]
        materials, response, refs = [], [], []
        for i, p in enumerate(batch):
            matid, itemid = f"P{i+1}", f"s{i+1}"
            materials.append({"material_id": matid, "title": p["input"]["title"], "sentences": p["input"]["sentences"]})
            response.append({"item_id": itemid, "material_id": matid, "text": p["input"]["claim"]})
            refs.append({"item_id": itemid, "label": p["reference"]["label"], "evidence_sets": p["reference"]["evidence_sets"],
                         "material_id": matid, "source_sample_id": p["sample_id"], "explanation_status": "not_annotated"})
        source = dict(batch[0]["source"]); source["parent_records"] = [p["source"] for p in batch]
        inp = {"domain": "scientific_claim_evidence", "materials": materials, "candidate_response": response,
               "instruction": "For each numbered claim, use its linked abstract to decide supported or refuted and cite the relevant sentence IDs. Assess claims independently."}
        row = row_base("v010:scifact:" + sha("|".join(ids))[:24], "judge", "itemized_response_check_scifact", "en", split,
            source, sorted({k for p in batch for k in p["group_keys"]}), inp, {"items": refs}, "source_labels_and_evidence_sentence_sets",
            ["Source evidence and labels remain unreviewed. No natural-language explanation was fabricated.",
             "Claims from separate source records are grouped as an explicitly numbered batch."])
        row["construction"] = {"parent_sample_ids": ids}
        yield row


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    parent, output = ROOT / cfg["parent"], ROOT / cfg["output"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    pm = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    print("CHECK_PARENT_ARTIFACTS", flush=True)
    for name, digest in pm["artifacts_sha256"].items():
        if file_sha(parent / name) != digest:
            raise ValueError(f"Parent hash mismatch: {name}")
    stage = Path(tempfile.mkdtemp(prefix=".v0.10.1-staging-", dir=output.parent))
    for folder in ("master", "final_test", "review"):
        (stage / folder).mkdir()
    streams = {s: (stage / ("final_test/requests.jsonl" if s == "final_test" else f"master/{s}.jsonl")).open("w", encoding="utf-8", newline="\n") for s in SPLITS}
    refs = (stage / "final_test/references.jsonl").open("w", encoding="utf-8", newline="\n")
    counts, ids, group_splits = collections.Counter(), set(), {}

    def emit(row):
        split, sid = row["candidate_split"], row["sample_id"]
        if sid in ids:
            raise ValueError(f"duplicate id {sid}")
        ids.add(sid)
        for g in row["group_keys"]:
            old = group_splits.setdefault(g, split)
            if old != split:
                raise ValueError(f"group crosses splits: {g}")
        counts[(split, row["operation"], row["function_id"], row["language"])] += 1
        if split == "final_test":
            keys = ("sample_id", "operation", "function_id", "language", "input")
            json_line(streams[split], {k: row[k] for k in keys})
            json_line(refs, {k: v for k,v in row.items() if k not in ("operation", "function_id", "language", "input")})
        else:
            json_line(streams[split], row)

    synthetic_code_seen = set()
    for split in SPLITS:
        print("SYNTHETIC", split, flush=True)
        for i in range(cfg["synthetic_case_counts"][split]):
            for row in table_rows(cfg["seed"], split, i):
                emit(row)
        for i in range(cfg["synthetic_code_counts"][split]):
            emit(code_row(cfg["seed"], split, i, synthetic_code_seen))

    for split in SPLITS:
        print("SCAN_PARENT", split, flush=True)
        heaps, seen_passages, anli, scifact = collections.defaultdict(list), set(), collections.defaultdict(list), []
        for parent_row in original_records(parent, split):
            function = parent_row.get("function_id")
            if function == "adversarial_nli_relation" and parent_row.get("reference", {}).get("annotator_reason"):
                premise = parent_row["input"]["premise"]
                anli[sha(premise)].append(parent_row)
            elif function == "evidence_relation_with_evidence":
                scifact.append(parent_row)
            elif function == "answer_from_given_passage":
                selected = edit_candidate(parent_row)
                if not selected:
                    continue
                language = parent_row.get("language", "und")
                context_key = sha(selected[0])
                if context_key in seen_passages:
                    continue
                seen_passages.add(context_key)
                if split == "candidate_train":
                    limit = cfg["multilingual_edit_per_language"]["candidate_train_en" if language == "en" else "candidate_train_other"]
                else:
                    limit = cfg["multilingual_edit_per_language"][split]
                rank = int(sha(cfg["seed"] + ":edit:" + parent_row["sample_id"]), 16)
                item = (-rank, parent_row["sample_id"], parent_row, selected)
                heap = heaps[language]
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif item[0] > heap[0][0]:
                    heapq.heapreplace(heap, item)
        for language in sorted(heaps):
            for _, _, parent_row, selected in sorted(heaps[language], reverse=True):
                emit(edit_row(parent_row, split, selected))
        for row in anli_rows(anli, split):
            emit(row)
        for row in scifact_rows(scifact, split):
            emit(row)
        print("SOURCE_GROUPS", split, "anli_with_reasons", sum(map(len, anli.values())),
              "scifact", len(scifact), "edit_languages", {k:len(v) for k,v in heaps.items()}, flush=True)
    for stream in streams.values():
        stream.close()
    refs.close()
    summary = {"by_split_operation": {}, "by_split_function": {}, "by_split_language": {}}
    for (split, op, function, language), n in sorted(counts.items()):
        for name, key in (("by_split_operation", f"{split}/{op}"), ("by_split_function", f"{split}/{function}"),
                          ("by_split_language", f"{split}/{language}")):
            summary[name][key] = summary[name].get(key, 0) + n
    (stage / "review/counts.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifacts = {p.relative_to(stage).as_posix(): file_sha(p) for p in sorted(stage.rglob("*")) if p.is_file()}
    manifest = {"dataset_id": "functional_atoms", "version": "v0.10.1", "kind": "supplement_overlay",
        "status": "candidate_data_not_human_reviewed", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": cfg["seed"], "parent_dataset": cfg["parent"], "parent_manifest_sha256": file_sha(parent / "manifest.json"),
        "generator_sha256": file_sha(Path(__file__)), "config_sha256": file_sha(CONFIG), "counts": summary,
        "artifacts_sha256": artifacts, "limitations": cfg["limitations"]}
    (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.rename(output)
    print("BUILT", output, "records", len(ids), flush=True)


if __name__ == "__main__":
    main()

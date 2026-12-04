#!/usr/bin/env python3
"""Compare CountSketch dimensionality with label-blind, group-level spans."""
from __future__ import annotations

from collections import defaultdict
import itertools
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from cluster_anonymous_spans import digest, keyhash
from project_blind_gradients import build_map
from recheck_anonymous_structure_multiseed_20261124 import agreement, atomic, fit

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/experiments/paper_pipeline_exploratory_20261123_v0_1"
CAP = BASE / "gradient_capture/capture_fp32_v0_2"
COORD = BASE / "sft/parameter_coordinates.json"
CFG = ROOT / "configs/training/paper_pipeline_structure_20261123.json"
OUT = BASE / "anonymous_sketch_sensitivity_20261124_v1"
SALT = "sketch-sensitivity-one-span-per-material-20261124-v1"
SEEDS = (20261127, 20261128, 20261129)
DIMS = (4096, 8192, 16384)


def one_per_group(bags, partition):
    selected = {}
    for bag in bags:
        if bag["partition"] != partition:
            continue
        aid, group = bag["anonymous_answer_id"], bag["anonymous_group_id"]
        index = CAP / "sequences" / aid / "span_index.npz"
        meta = json.loads((index.parent / "metadata.json").read_text(encoding="utf-8"))
        if meta["status"] != "batch_reconstruction_verified" or digest(index) != meta["span_index_sha256"]:
            raise ValueError("unverified candidate index")
        with np.load(index, allow_pickle=False) as a:
            starts, ends = a["start"], a["end"]
            for s, e in zip(starts, ends, strict=True):
                s, e = int(s), int(e)
                if not (0 <= s < e <= bag["answer_length"] and 5 <= e-s <= 15):
                    raise ValueError("invalid candidate")
                key = (keyhash(SALT, aid, s, e), aid, s, e)
                if group not in selected or key < selected[group][0]:
                    selected[group] = (key, {"answer":aid, "start":s, "end":e,
                                              "group":group, "partition":partition})
    return [selected[g][1] for g in sorted(selected)]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    status, start = OUT / "status.json", time.monotonic()
    try:
        prov = json.loads((CAP / "provenance.json").read_text(encoding="utf-8"))
        cap_status = json.loads((CAP / "status.json").read_text(encoding="utf-8"))
        cfg = json.loads(CFG.read_text(encoding="utf-8"))
        coords = json.loads(COORD.read_text(encoding="utf-8"))
        if (cap_status["status"] != "complete" or digest(COORD) != prov["coordinate_sha256"] or
            digest(CAP / "anonymous_answers.jsonl") != cap_status["anonymous_answers_sha256"] or
            coords["selected_count"] != 57344):
            raise ValueError("capture/coordinate provenance mismatch")
        bags = [json.loads(line) for line in (CAP / "anonymous_answers.jsonl").open(encoding="utf-8")]
        if any(set(b)!={"anonymous_answer_id", "anonymous_group_id", "partition", "answer_length"} for b in bags):
            raise ValueError("unexpected data in anonymous manifest")
        by_group = defaultdict(set)
        for b in bags:by_group[b["anonymous_group_id"]].add(b["partition"])
        if any(len(x)>1 for x in by_group.values()):
            raise ValueError("material group crosses partitions")
        train, dev = one_per_group(bags,"gradient_discovery"), one_per_group(bags,"gradient_development")
        records = train + dev
        if len(train)<16 or not dev:
            raise ValueError("insufficient independent material groups")
        raw = np.empty((len(records),57344),dtype=np.float32)
        for i,r in enumerate(records):
            seq = CAP/"sequences"/r["answer"]
            m = json.loads((seq/"metadata.json").read_text(encoding="utf-8"))
            path = seq/"token_gradients.npy"
            if digest(path)!=m["gradient_sha256"]:
                raise ValueError("captured raw token gradients changed")
            arr=np.load(path,mmap_mode="r",allow_pickle=False)
            if arr.ndim!=2 or arr.shape[1]!=57344 or r["end"]>len(arr)-1:
                raise ValueError("invalid raw gradient shape or bounds")
            g=np.sum(arr[r["start"]:r["end"]],axis=0,dtype=np.float64).astype(np.float32)
            if not np.isfinite(g).all() or not float(np.linalg.norm(g))>0:
                raise ValueError("nonfinite/zero raw span gradient")
            raw[i]=g
            if i%50==0:
                atomic(status,{"status":"reading_verified_raw_gradients","completed":i+1,"total":len(records),
                               "elapsed_seconds":round(time.monotonic()-start,1)})
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0]<12*1024**3:
            raise RuntimeError("less than 12 GiB free GPU memory")
        torch.cuda.set_per_process_memory_fraction(.3)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        src=torch.tensor(raw,device="cuda")
        del raw
        rawdev=src[len(train):]
        rawdev=rawdev/torch.linalg.vector_norm(rawdev,dim=1,keepdim=True)
        true_cos=(rawdev @ rawdev.T).cpu().numpy()
        mask=~np.eye(len(dev),dtype=bool)
        raw_order=np.argsort(-true_cos,axis=1,kind="stable")
        raw_order=np.asarray([[j for j in row if j!=i][:10] for i,row in enumerate(raw_order)])
        meta=[{"answer":r["answer"],"start":r["start"],"end":r["end"]} for r in train]
        atomic(OUT/"input_manifest.json",{"status":"inputs_verified", "training_material_groups":len(train),
            "development_material_groups":len(dev), "coordinates":57344,"k":16,"dimension_candidates":list(DIMS),
            "seeds":list(SEEDS),"candidate_rule":SALT+": min hash(answer,start,end) per group",
            "countsketch_seed":cfg["seed"],"gradient_provenance_sha256":digest(CAP/"provenance.json"),
            "parameter_coordinates_sha256":digest(COORD),"script_sha256":digest(Path(__file__)),
            "label_policy":"anonymous IDs/groups and gradients only; no function/source/language labels",
            "limits":["one selected span per material group; not all candidates", "previously explored data", "three initialization seeds; separate fit for each dimension"]})
        assignments, audits, runinfo = {}, {}, []
        for dim in DIMS:
            bucket, sign=build_map(coords,dim,cfg["seed"])
            b=torch.as_tensor(bucket,device="cuda",dtype=torch.long)
            sign_t=torch.as_tensor(sign,device="cuda",dtype=torch.float32)
            proj=torch.empty((len(records),dim),device="cuda",dtype=torch.float32)
            for s in range(0,len(records),64):
                e=min(s+64,len(records))
                tmp=torch.zeros((e-s,dim),device="cuda",dtype=torch.float32)
                tmp.scatter_add_(1,b.unsqueeze(0).expand(e-s,-1),src[s:e]*sign_t.unsqueeze(0))
                norm=torch.linalg.vector_norm(tmp,dim=1,keepdim=True)
                if not bool(torch.isfinite(norm).all()) or bool((norm==0).any()):raise ValueError("invalid projected span")
                proj[s:e]=tmp/norm
            projected_cos=(proj[len(train):] @ proj[len(train):].T).cpu().numpy()
            absolute=np.abs(projected_cos-true_cos)[mask]
            projected_order=np.argsort(-projected_cos,axis=1,kind="stable")
            projected_order=np.asarray([[j for j in row if j!=i][:10] for i,row in enumerate(projected_order)])
            recall=float(np.mean([len(set(a)&set(b))/10 for a,b in zip(raw_order,projected_order,strict=True)]))
            audits[str(dim)]={"development_material_groups":len(dev),"ordered_nonself_pairs":int(mask.sum()),
                "absolute_cosine_error_median":float(np.median(absolute)),"absolute_cosine_error_p95":float(np.quantile(absolute,.95)),
                "mean_top10_neighbor_recall":recall}
            weights=torch.full((len(train),),1.0/len(train),device="cuda",dtype=torch.float32)
            for seed in SEEDS:
                def progress(it):
                    atomic(status,{"status":"fitting","dimension":dim,"seed":seed,"iteration":it,
                                   "elapsed_seconds":round(time.monotonic()-start,1)})
                progress(0)
                c,info=fit(proj[:len(train)],weights,meta,16,seed,progress)
                assigned=torch.argmax(proj[len(train):]@c.T,dim=1).cpu().numpy()
                assignments[(dim,seed)]=assigned
                info.update({"dimension":dim,"seed":seed})
                runinfo.append(info)
                del c
            del proj,b,sign_t,weights
            torch.cuda.empty_cache()
        comparisons=[]
        for a,b in itertools.combinations(DIMS,2):
            for seed in SEEDS:
                ar,nmi=agreement(assignments[(a,seed)],assignments[(b,seed)])
                comparisons.append({"dimension_a":a,"dimension_b":b,"same_seed":seed,"ari":ar,"nmi":nmi,"material_groups":len(dev)})
        atomic(OUT/"summary.json",{"status":"complete_exploratory", "projection_audits":audits,"runs":runinfo,
            "same_seed_dimension_comparisons":comparisons,
            "limits":["single span per material group and one K", "assignment differences mix projection, optimization and sampling effects",
                      "same seed does not guarantee corresponding local optimum", "no function labels read", "not independent final test"]})
        atomic(status,{"status":"complete","elapsed_seconds":round(time.monotonic()-start,1)})
    except BaseException as exc:
        atomic(status,{"status":"failed_or_interrupted","error":str(exc),"traceback":traceback.format_exc(),
                       "elapsed_seconds":round(time.monotonic()-start,1)})
        raise


if __name__=="__main__":main()

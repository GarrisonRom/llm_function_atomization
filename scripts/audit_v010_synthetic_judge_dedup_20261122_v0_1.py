#!/usr/bin/env python3
"""Mechanically verify an unapplied duplicate-claim overlay against its input."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re
import tempfile

ROOT=Path(__file__).resolve().parents[1]
ORDER=ROOT/'data/processed/v010_contract_risk_repair_proposals_20261122_v0_1'
DEDUP=ROOT/'data/processed/v010_synthetic_judge_dedup_proposals_20261122_v0_1'
OUT=ROOT/'outputs/data_audits/v010_synthetic_judge_dedup_check_20261122_v0_1'
SOURCE=ROOT/'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl'
KEY=('source_path','source_sha256','source_line_one_based','sample_id')


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def load(path):
    rows={}
    with path.open(encoding='utf-8') as f:
        for line in f:
            z=json.loads(line);k=tuple(z[x] for x in KEY)
            if k in rows:raise ValueError('duplicate identity in '+str(path))
            rows[k]=z
    return rows


def sans_id(item):return {k:v for k,v in item.items() if k!='item_id'}


def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    ompath, dmpath=ORDER/'manifest.json', DEDUP/'manifest.json'
    om=json.loads(ompath.read_text(encoding='utf-8'))
    dm=json.loads(dmpath.read_text(encoding='utf-8'))
    require(digest(ompath)==dm['prior_order_manifest_sha256'],'upstream manifest hash mismatch')
    require(digest(SOURCE)==om['source_sha256'],'source hash mismatch')
    for directory,manifest in ((ORDER,om),(DEDUP,dm)):
        for name,meta in manifest['outputs'].items():
            require(digest(directory/name)==meta['sha256'],'file hash mismatch '+name)
    orders=load(ORDER/'judge_order_overlays.jsonl')
    proposals=load(DEDUP/'dedup_overlays.jsonl')
    conflicts=load(DEDUP/'conflicts.jsonl')
    require(not (set(proposals)&set(conflicts)),'proposal/conflict keys overlap')
    counts=Counter();seen=set();instructions=Counter()
    with SOURCE.open(encoding='utf-8') as f:
        for line_number,line in enumerate(f,1):
            src=json.loads(line)
            if src.get('function_id')!='itemized_response_check_synthetic':continue
            key=(str(SOURCE.relative_to(ROOT)).replace('\\','/'),om['source_sha256'],line_number,src['sample_id'])
            require(key in orders,'missing ordered row '+str(line_number))
            order=orders[key];seen.add(key);counts['ordered_rows_checked']+=1
            claims=order['candidate_response'];refs={r['item_id']:r for r in order['reference_items']}
            require(len(claims)==len(refs)==4 and len({c['item_id'] for c in claims})==4,
                    'invalid upstream cardinality '+str(line_number))
            require(set(refs)=={c['item_id'] for c in claims},'upstream IDs differ '+str(line_number))
            groups={}
            for c in claims:groups.setdefault(c['text'],[]).append(c)
            duplicated=len(groups)<len(claims)
            if not duplicated:
                require(key not in proposals and key not in conflicts,'unexpected overlay '+str(line_number))
                counts['nonduplicate_rows_without_overlay']+=1;continue
            counts['duplicate_rows']+=1
            inconsistent=any(any(sans_id(refs[c['item_id']])!=sans_id(refs[group[0]['item_id']])
                                 for c in group) for group in groups.values())
            if inconsistent:
                require(key in conflicts and key not in proposals,'unmarked reference conflict '+str(line_number))
                counts['conflict_rows_checked']+=1;continue
            require(key in proposals and key not in conflicts,'missing proposal '+str(line_number))
            p=proposals[key]
            require(p['prior_order_manifest_sha256']==digest(ompath),'prior manifest link differs')
            newc=p['candidate_response'];newr={r['item_id']:r for r in p['reference_items']}
            expected_ids=[f's{i}' for i in range(1,len(groups)+1)]
            require([c['item_id'] for c in newc]==expected_ids and set(newr)==set(expected_ids),
                    'new IDs differ '+str(line_number))
            mapping=p['prior_to_new_item_id_map']
            require(len(mapping)==4 and len({m['old_item_id'] for m in mapping})==4,
                    'mapping old IDs not one-to-one '+str(line_number))
            mapping={m['old_item_id']:m['new_item_id'] for m in mapping}
            require(set(mapping)=={c['item_id'] for c in claims},'missing old mapping '+str(line_number))
            for i,(text,group) in enumerate(groups.items(),1):
                nid=f's{i}'; first=group[0]
                require(sans_id(newc[i-1])==sans_id(first),'retained claim changed '+str(line_number))
                require(sans_id(newr[nid])==sans_id(refs[first['item_id']]),'retained reference changed '+str(line_number))
                for c in group:
                    require(sans_id(c)==sans_id(first),'same text but other claim fields differ '+str(line_number))
                    require(mapping[c['item_id']]==nid,'wrong dedup map '+str(line_number))
                    require(sans_id(refs[c['item_id']])==sans_id(newr[nid]),'duplicate reference differs '+str(line_number))
                    counts['old_claim_reference_occurrences_checked']+=1
                counts['retained_unique_claim_reference_pairs']+=1
            counts['proposals_checked']+=1
            counts['removed_duplicate_occurrences']+=4-len(newc)
            counts['final_claim_count_'+str(len(newc))]+=1
            instruction=src.get('input',{}).get('instruction','')
            if re.search(r'(?i)\bfour\b|\b4\b|\bs4\b|四',instruction):
                instructions['mentions_four_or_s4']+=1
            else:instructions['no_literal_four_or_s4']+=1
    require(seen==set(orders),'unseen ordered overlays')
    require(set(proposals)|set(conflicts)<=seen,'orphan dedup records')
    require(digest(SOURCE)==om['source_sha256'],'source changed during scan')
    for directory,manifest in ((ORDER,om),(DEDUP,dm)):
        for name,meta in manifest['outputs'].items():
            require(digest(directory/name)==meta['sha256'],'file changed during scan '+name)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),
            'status':'same_assistant_mechanical_mapping_check_only',
            'source_sha256':om['source_sha256'],'order_manifest_sha256':digest(ompath),
            'dedup_manifest_sha256':digest(dmpath),'script_sha256':digest(Path(__file__)),
            'counts':dict(counts),'literal_instruction_scan':dict(instructions),
            'limits':['Byte-identical claim texts only, no semantic near-duplicate check.',
                      'Checks preservation against the order overlay, not whether either label is semantically correct.',
                      'Literal instruction scan does not validate downstream schema, prompt renderers or scoring contract.',
                      'Same assistant, not independent review; proposals remain unapplied and unapproved.',
                      'Source rights, privacy and split isolation remain unresolved.']}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.dedup_check_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        (stage/'check_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(counts),'literal_instruction_scan':dict(instructions)},ensure_ascii=False))


if __name__=='__main__':main()

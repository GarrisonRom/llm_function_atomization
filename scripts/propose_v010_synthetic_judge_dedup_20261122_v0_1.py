#!/usr/bin/env python3
"""Stage duplicate-claim removal after the frozen order proposal, without applying it."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json,tempfile

ROOT=Path(__file__).resolve().parents[1]
ORDER=ROOT/'data/processed/v010_contract_risk_repair_proposals_20261122_v0_1'
OUT=ROOT/'data/processed/v010_synthetic_judge_dedup_proposals_20261122_v0_1'


def digest(path):
 h=sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()


def without_id(record):return {k:v for k,v in record.items() if k!='item_id'}


def main():
 if OUT.exists():raise FileExistsError(OUT)
 manifest_path=ORDER/'manifest.json';manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
 source=ORDER/'judge_order_overlays.jsonl'
 if digest(source)!=manifest['outputs'][source.name]['sha256']:raise ValueError('order overlay hash mismatch')
 OUT.parent.mkdir(parents=True,exist_ok=True);counts=Counter()
 with tempfile.TemporaryDirectory(prefix='.judge_dedup_',dir=OUT.parent) as tmp:
  stage=Path(tmp)
  with source.open('r',encoding='utf-8') as stream, (stage/'dedup_overlays.jsonl').open('w',encoding='utf-8',newline='\n') as proposed, (stage/'conflicts.jsonl').open('w',encoding='utf-8',newline='\n') as conflicts:
   for line in stream:
    z=json.loads(line);counts['input_rows']+=1
    claims=z['candidate_response'];refs={r['item_id']:r for r in z['reference_items']}
    if len(claims)!=4 or len(refs)!=4 or set(refs)!={c['item_id'] for c in claims}:raise ValueError('unexpected input structure')
    if len({c['text'] for c in claims})==len(claims):continue
    counts['rows_with_duplicates']+=1
    # First appearance in the previously shuffled list is the canonical claim.
    groups={};order=[]
    for claim in claims:
     text=claim['text'];cid=claim['item_id']
     if text not in groups:groups[text]=[];order.append(text)
     groups[text].append((claim,refs[cid]))
    disagreement=[text for text in order if any(without_id(r)!=without_id(groups[text][0][1]) for _,r in groups[text])]
    key={k:z[k] for k in ('source_path','source_sha256','source_line_one_based','sample_id')}
    if disagreement:
     counts['reference_conflict_rows']+=1
     conflicts.write(json.dumps({**key,'conflicting_claims':disagreement,'status':'hold_no_auto_dedup'},ensure_ascii=False)+'\n')
     continue
    new_claims=[];new_refs=[];mapping=[]
    for i,text in enumerate(order,1):
     new_id=f's{i}';first_claim,first_ref=groups[text][0]
     new_claims.append({**first_claim,'item_id':new_id});new_refs.append({**first_ref,'item_id':new_id})
     for old_claim,_ in groups[text]:
      mapping.append({'old_item_id':old_claim['item_id'],'new_item_id':new_id})
    counts['proposal_rows']+=1;counts['removed_duplicate_occurrences']+=len(claims)-len(new_claims)
    proposed.write(json.dumps({**key,'prior_order_manifest_sha256':digest(manifest_path),'candidate_response':new_claims,
     'reference_items':new_refs,'prior_to_new_item_id_map':mapping,'status':'proposal_not_applied_or_approved'},ensure_ascii=False)+'\n')
  if digest(source)!=manifest['outputs'][source.name]['sha256']:raise ValueError('order overlay changed during scan')
  summary={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'proposal_not_applied_not_training_approved',
   'prior_order_manifest_sha256':digest(manifest_path),'script_sha256':digest(Path(__file__)),'counts':dict(counts),
   'limits':['Duplicate means byte-identical claim text within one record, not semantic near-duplicate.',
             'A record with inconsistent duplicate references is held and not automatically changed.',
             'These overlays depend on the prior order proposal and do not modify source data.',
             'Rights, train/test group isolation, semantic review and actual training integration remain unresolved.'],
   'outputs':{n:{'sha256':digest(stage/n),'bytes':(stage/n).stat().st_size} for n in ('dedup_overlays.jsonl','conflicts.jsonl')}}
  (stage/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'counts':dict(counts)},ensure_ascii=False))


if __name__=='__main__':main()

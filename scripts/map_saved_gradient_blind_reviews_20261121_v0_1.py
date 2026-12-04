#!/usr/bin/env python3
"""Join frozen blind observations to method labels; never change judgments."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'outputs/data_audits/saved_gradient_experiment_blind_ai_review_20261121_v0_1'
KEY=ROOT/'outputs/experiments/research_reset_v0_1/unlabeled_span_mil_v0_1_cross_source/blind_review_key.jsonl'
DEST=ROOT/'outputs/data_audits/saved_gradient_experiment_mapped_ai_review_20261121_v0_1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x]
def main():
 if DEST.exists():raise FileExistsError(DEST)
 manifest=json.loads((AUDIT/'manifest.json').read_text(encoding='utf8'))
 if sha(AUDIT/'blind_reviews.jsonl')!=manifest['review_sha256']:raise ValueError('blind review changed')
 review=rows(AUDIT/'blind_reviews.jsonl');keys=rows(KEY)
 mapping={r['review_id']:r for r in keys}
 if len(mapping)!=len(keys):raise ValueError('duplicate key ID')
 out=[]
 for r in review:
  key=mapping[r['review_id']]
  out.append({**r,'source_sample_id':key['sample_id'],'method':key['candidate_methods'][r['candidate']]})
 if len(out)!=64 or len({(r['review_id'],r['method']) for r in out})!=64:
  raise ValueError('unexpected case-method mapping')
 DEST.mkdir(parents=True,exist_ok=False)
 path=DEST/'mapped_reviews.jsonl'
 path.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in out),encoding='utf8',newline='\n')
 meta={'created_utc':datetime.now(timezone.utc).isoformat(),
       'status':'development_review_joined_after_recording_not_a_method_ranking',
       'blind_review_sha256':sha(AUDIT/'blind_reviews.jsonl'),'mapping_sha256':sha(KEY),
       'mapped_sha256':sha(path),'script_sha256':sha(Path(__file__)),
       'cases':16,'outputs':len(out),
       'limitations':['Only four cases per operation; selection is not a representative random sample.',
                      'Same AI assistant reviewed previously seen development materials; no independent review.',
                      'Do not infer population performance or compare method quality from these cases.']}
 (DEST/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'cases':16,'mapped_outputs':len(out)}))
if __name__=='__main__':main()

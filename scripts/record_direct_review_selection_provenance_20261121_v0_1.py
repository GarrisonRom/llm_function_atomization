#!/usr/bin/env python3
"""Record and reproduce the deterministic selection for two direct-review batches."""
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AUDITS=ROOT/'outputs/data_audits'
HIST=AUDITS/'full_corpus_direct_ai_review_20261121_v0_1'
BROAD=AUDITS/'full_corpus_broad_direct_ai_review_20261121_v0_1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rank(seed,sid):return hashlib.sha256((seed+'|'+sid).encode()).hexdigest()
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]


def main():
 source=ROOT/'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz'
 if not source.is_file():
  source=ROOT/'tmp/semantic_audit_remote_inputs_20261120/data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz'
 prior=sorted(AUDITS.glob('sft_training_assistant_review_20261120_v0_*/reviews.jsonl'))
 prior += [AUDITS/'sft_training_extended_direct_ai_review_20261121_v0_1/reviews.jsonl']
 seen={r['sample_id'] for p in prior for r in rows(p)}
 with gzip.open(source,'rt',encoding='utf8') as f:items=[json.loads(x) for x in f if x.strip()]
 selected=[];seed='all-data-direct-review-20261121-v1'
 for op in ('produce','judge','choose','change'):
  for lang in ('english','chinese'):
   cand=[x for x in items if x['sample_id'] not in seen and x['operation']==op
         and x.get('source_language_field')==lang and 150<=len(x.get('prompt',''))<=4000
         and 40<=len(x.get('target',''))<=1200]
   cand.sort(key=lambda x:rank(seed,x['sample_id']));selected.extend(x['sample_id'] for x in cand[:2])
 existing=rows(HIST/'selected_records.jsonl')
 if selected!=[x['sample_id'] for x in existing]:raise ValueError('historical selection does not reproduce')
 hist={'seed':seed,'population':'v0.6 historical candidate_train',
  'source_path':source.relative_to(ROOT).as_posix(),'source_sha256':sha(source),
  'prior_direct_review_files_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in prior},
  'selection_rule':'exclude previously reviewed sample_id; for each operation and declared english/chinese select first 2 by sha256(seed|sample_id), after prompt 150..4000 chars and target 40..1200 chars',
  'selected':len(selected),'selected_sha256':sha(HIST/'selected_records.jsonl')}
 bsource=ROOT/'data/processed/functional_atoms_review/v0.3/master/tasks.jsonl'
 items=rows(bsource);chosen=[];seed2='broad-direct-review-20261121-v1'
 groups=[('produce','dolly_15k',3),('judge','scifact',3),('judge','snli',2),
         ('choose','ai2_arc',3),('change','coedit',3),('change','wikipedia_zh_20231101',2)]
 for op,src,n in groups:
  cand=[x for x in items if x['candidate_split']=='candidate_train' and x['operation']==op
        and x['source']['dataset_id']==src and len(json.dumps([x['input'],x['reference']],ensure_ascii=False))<=2200]
  cand.sort(key=lambda x:rank(seed2,x['sample_id']));chosen.extend(x['sample_id'] for x in cand[:n])
 if chosen!=[x['sample_id'] for x in rows(BROAD/'selected_records.jsonl')]:
  raise ValueError('broad selection does not reproduce')
 broad={'seed':seed2,'population':'functional_atoms_review/v0.3/master/tasks.jsonl candidate_train',
  'source_path':bsource.relative_to(ROOT).as_posix(),'source_sha256':sha(bsource),
  'quotas':groups,'selection_rule':'within each operation/source take first quota by sha256(seed|sample_id) with JSON input+reference length <= 2200 chars',
  'selected':len(chosen),'selected_sha256':sha(BROAD/'selected_records.jsonl')}
 for directory,record in [(HIST,hist),(BROAD,broad)]:
  record.update(created_utc=datetime.now(timezone.utc).isoformat(),
   selection_script_sha256=sha(Path(__file__)),
   limits=['Quota and length filtered; not population-proportionate.',
           'Declared labels and language are not independently validated.',
           'Selection does not establish semantic quality or rights.'])
  path=directory/'selection_manifest.json'
  if path.exists():raise FileExistsError(path)
  path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'historical_selected':len(selected),'broad_selected':len(chosen)}))


if __name__=='__main__':main()

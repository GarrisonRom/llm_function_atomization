#!/usr/bin/env python3
"""Join every historical v0.6 train/dev record to existing direct AI observations.

This is an index, not a cleaned SFT release, a semantic acceptance decision, or
an independent test. The complete original rows and every observation remain
where they are. A source-language field is not an independently checked label.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
LOCAL_COPY = ROOT / 'tmp/semantic_audit_remote_inputs_20261120/data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
AUDITS = ROOT / 'outputs/data_audits'
OUT = AUDITS / 'historical_sft_quality_index_20261121_v0_1'


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):
   h.update(b)
 return h.hexdigest()


def digest_text(value):
 return hashlib.sha256(value.encode('utf8')).hexdigest() if isinstance(value,str) else None


def main():
 if OUT.exists(): raise FileExistsError(OUT)
 manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
 review_paths=sorted(AUDITS.glob('sft_training_assistant_review_20261120_v0_*/reviews.jsonl'))
 review_paths += [AUDITS/'sft_training_extended_direct_ai_review_20261121_v0_1/reviews.jsonl',
                  AUDITS/'full_corpus_direct_ai_review_20261121_v0_1/reviews.jsonl']
 review_paths=[p for p in review_paths if p.is_file()]
 if not review_paths: raise RuntimeError('No existing direct-review records found')
 by_id=defaultdict(list)
 sources=[]
 for p in review_paths:
  source={'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),
          'has_correction_document':(p.parent/'CORRECTION.md').is_file()}
  sources.append(source)
  for n,line in enumerate(p.read_text(encoding='utf8').splitlines(),1):
   if not line.strip(): continue
   record=json.loads(line)
   sid=record.get('sample_id')
   if not isinstance(sid,str): raise ValueError('missing sample_id in '+str(p))
   by_id[sid].append({'review_file':source['path'],'review_line':n,
                      'review_file_sha256':source['sha256'],
                      'has_correction_document':source['has_correction_document'],
                      'finding':record.get('finding') or record.get('finding_within_visible_scope') or record.get('disposition'),
                      'input_quote':record.get('input_quote'),
                      'target_quote':record.get('target_quote'),
                      'observation':record.get('observation')})
 OUT.mkdir(parents=True,exist_ok=False)
 splits={}; all_ids=set(); groups={}; findings=Counter(); missing_reviews=set(by_id)
 with (OUT/'records.jsonl').open('w',encoding='utf8',newline='\n') as out:
  for split in ('candidate_train','candidate_validation'):
   info=manifest['selection'][split]
   path=DATA/info['file']
   if not path.is_file(): path=LOCAL_COPY/info['file']
   if not path.is_file() or sha(path)!=info['sha256']:
    raise ValueError('missing source or source hash mismatch: '+split)
   counts=Counter(); ids=set(); group_set=set()
   with gzip.open(path,'rt',encoding='utf8') as f:
    for n,line in enumerate(f,1):
     r=json.loads(line); sid=r['sample_id']; group=r['context_group']
     if sid in all_ids: raise ValueError('sample ID duplicated or crosses split: '+sid)
     all_ids.add(sid);ids.add(sid);group_set.add(group);missing_reviews.discard(sid)
     linked=by_id.get(sid,[])
     for review in linked:
      # Quote matching is a traceability cue only, not semantic validation.
      for key,text in [('input_quote',r.get('prompt','')),('target_quote',r.get('target',''))]:
       quote=review.get(key)
       review[key+'_exact_match']=quote in text if isinstance(quote,str) and quote else None
      findings[str(review.get('finding'))]+=1
     x={'sample_id':sid,'split':split,'operation_as_used':r.get('operation'),
        'source_language_as_declared':r.get('source_language_field'),'context_group':group,
        'source':r.get('source'),'source_file':info['file'],'source_file_sha256':info['sha256'],
        'source_line':n,'input_sha256':digest_text(r.get('prompt')),'target_sha256':digest_text(r.get('target')),
        'direct_ai_review_status':'assistant_observation_available' if linked else 'not_directly_reviewed',
        'direct_ai_observations':linked,'semantic_approval':'not_granted',
        'rights_privacy':'not_cleared','independent_final_test_eligible':False,
        'training_release_ready':False}
     out.write(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
     counts['records']+=1;counts['with_direct_ai_observation']+=int(bool(linked))
     counts['without_direct_ai_observation']+=int(not linked)
     counts['operation/'+str(r.get('operation'))]+=1
     counts['declared_language/'+str(r.get('source_language_field'))]+=1
   if counts['records']!=info['rows']: raise ValueError('source row count mismatch: '+split)
   splits[split]={'source_path':path.relative_to(ROOT).as_posix(), 'source_sha256':sha(path),
                  'counts':dict(counts),'unique_context_groups':len(group_set)}
   groups[split]=group_set
 overlap=groups['candidate_train'] & groups['candidate_validation']
 report={'status':'indexed_direct_observations_not_dataset_quality_approval',
   'created_utc':datetime.now(timezone.utc).isoformat(), 'splits':splits,
   'train_dev_exact_recorded_group_overlap':len(overlap), 'direct_review_files':sources,
   'review_sample_ids_not_in_this_population':len(missing_reviews),
   'linked_observation_findings':dict(findings),'records_sha256':sha(OUT/'records.jsonl'),
   'script_sha256':sha(Path(__file__)),
   'limits':['Historical exploration train and development data, not final test.',
     'An available review is a single assistant observation, not proof of correctness.',
     'Flags, declared language and source licenses are not independently verified.',
     'Review documents with a CORRECTION.md must be read alongside their correction.',
     'No source was modified, no target was repaired, and no sample was approved automatically.',
     'Different sample IDs, versions or group keys can still be duplicates or paraphrases.']}
 (OUT/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'splits':{k:v['counts'] for k,v in splits.items()},
                   'train_dev_recorded_group_overlap':len(overlap)},ensure_ascii=False))


if __name__=='__main__': main()

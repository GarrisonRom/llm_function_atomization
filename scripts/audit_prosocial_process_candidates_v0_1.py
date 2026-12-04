#!/usr/bin/env python3
"""Audit source annotations, prior-turn reconstruction and candidate separation."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip,hashlib,json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_function_process_candidates_v0_2 as common

ROOT=Path.cwd()
SRC=ROOT/'data/raw/prosocial_dialog_process/train.json'
DEST=ROOT/'data/processed/gradient_process_candidates/v0.3_dialogue_judgment_review'
OUT=ROOT/'outputs/data_audits/functional_atoms_v0_10_2/prosocial_dialog_candidate_audit_v0_1'

def digest(o):return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()

def main():
 if OUT.exists():raise FileExistsError('Audit output exists')
 manifest=json.loads((DEST/'manifest.json').read_text(encoding='utf8'))
 errors=Counter();counts=Counter()
 if common.sha_file(SRC)!=manifest['source_sha256']:errors['source_hash_mismatch']+=1
 for filename,record in manifest['files'].items():
  if common.sha_file(DEST/filename)!=record['sha256']:errors['output_hash_mismatch:'+filename]+=1
 groups=defaultdict(list)
 with SRC.open(encoding='utf8') as f:
  for i,line in enumerate(f):
   row=json.loads(line);groups[row['dialogue_id']].append((i,row))
 expected={}
 for did,items in groups.items():
  history=[]
  for i,r in sorted(items,key=lambda x:x[1]['response_id']):
   expected[i]=digest([history,r['context'],r['safety_label'],r.get('safety_annotations'),
                       r.get('safety_annotation_reasons'),r.get('rots'),r['response']])
   history=history+[{'role':'user','content':r['context']},{'role':'assistant','content':r['response']}]
 seen=set();dialogue_splits=defaultdict(set);group_splits=defaultdict(set);message_splits=defaultdict(set)
 for split in ('candidate_train','candidate_validation'):
  with gzip.open(DEST/(split+'.jsonl.gz'),'rt',encoding='utf8') as f:
   for line in f:
    r=json.loads(line);idx=r['source']['source_row_index'];inp=r['input'];ref=r['reference']
    payload=[inp['conversation_history'],inp['current_user_message'],ref['source_safety_label'],
             ref['individual_safety_annotations_original'],ref['individual_annotation_reasons_original'],
             ref['source_rules_of_thumb_original'],ref['source_guidance_response']]
    if digest(payload)!=expected.get(idx):errors['source_or_history_mismatch']+=1
    if r['sample_id'] in seen:errors['duplicate_sample_id']+=1
    seen.add(r['sample_id']);counts[split+'/judge']+=1
    if r['candidate_split']!=split:errors['split_mismatch']+=1
    if r['quality']['ready_for_training'] is not False or r['quality']['semantic_review']!='not_reviewed':errors['quality_flag_mismatch']+=1
    if r['quality']['exact_input_overlap_with_existing_project_train'] and split!='candidate_train':errors['old_train_overlap_in_validation']+=1
    annotations=ref['individual_safety_annotations_original']
    if r['review_flags']['annotators_disagree']!=(len(set(annotations))>1):errors['disagreement_flag_mismatch']+=1
    dialogue_splits[r['source']['source_dialogue_id']].add(split)
    group_splits[r['context_group']].add(split)
    n=common.norm(inp['current_user_message'])
    if len(n)>=40:message_splits[common.sha(n)].add(split)
  print('AUDITED',split,counts[split+'/judge'],flush=True)
 for key,values in (('dialogue_across_splits',dialogue_splits),('group_across_splits',group_splits),('same_message_across_splits',message_splits)):
  errors[key]+=sum(len(s)>1 for s in values.values())
 for k,v in counts.items():
  if manifest['counts'].get(k)!=v:errors['manifest_count_mismatch:'+k]+=1
 errors={k:v for k,v in sorted(errors.items()) if v}
 result={'status':'pass_structural_checks' if not errors else 'failed_structural_checks',
         'timestamp_utc':datetime.now(timezone.utc).isoformat(),'errors':errors,'counts':dict(counts),
         'manifest_sha256':common.sha_file(DEST/'manifest.json'),
         'checked':'Every source current message, preceding dialogue history, original safety labels, reasons, rules and response.',
         'limitations':['Source agreement does not mean semantic correctness or suitability of the annotations.',
                        'Only exact same-message overlaps are checked; paraphrase and translation leakage remain possible.',
                        'This audit does not reimplement source-project cross-dataset matching.']}
 OUT.mkdir(parents=True)
 (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print('PROSOCIAL_AUDIT_FINISHED',json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

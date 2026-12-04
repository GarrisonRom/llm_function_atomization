#!/usr/bin/env python3
"""Stage dialogue-context safety judgments with original human annotations.

Source train only. Reconstruct earlier dialogue turns, preserve annotator
disagreements, and screen against project inputs without reading test targets.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_function_process_candidates_v0_2 as common

ROOT=Path.cwd()
RAW=ROOT/'data/raw/prosocial_dialog_process'
DEST=ROOT/'data/processed/gradient_process_candidates/v0.3_dialogue_judgment_review'
STAGE=DEST.with_name(DEST.name+'.partial')
REV='d77d7ad3c624c51030f2f32c83e892b3d620b3d4'
SEED='prosocial-dialogue-judge-20261119-v0.1'
PROJECT_INPUTS=common.PROJECT_INPUTS+(
 ('train','data/processed/gradient_process_candidates/v0.2_human_feedback_review/candidate_train.jsonl.gz'),
 ('protected','data/processed/gradient_process_candidates/v0.2_human_feedback_review/candidate_validation.jsonl.gz'),
)

def json_lines(path):
 opener=gzip.open if path.suffix=='.gz' else open
 with opener(path,'rt',encoding='utf8') as f:
  for i,line in enumerate(f):
   if line.strip():yield i,json.loads(line)

def write(out,row):out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')

def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('Existing output')
 meta=json.loads((RAW/'SOURCE.json').read_text(encoding='utf8'))
 if meta['source']['revision']!=REV:raise ValueError('Wrong revision')
 original=RAW/'train.json'
 source_sha=common.sha_file(original)
 if source_sha!=meta['files']['train.json']['sha256']:raise ValueError('Source hash mismatch')
 groups=defaultdict(list)
 for i,row in json_lines(original):groups[row['dialogue_id']].append((i,row))
 dialogue_ids=sorted(groups)
 parent={k:k for k in dialogue_ids}
 def find(x):
  while parent[x]!=x:
   parent[x]=parent[parent[x]];x=parent[x]
  return x
 def union(a,b):
  a,b=find(a),find(b)
  if a!=b:parent[max(a,b)]=min(a,b)
 index=defaultdict(set);owner={};invalid_dialogues=set();stats=Counter()
 for did in dialogue_ids:
  items=sorted(groups[did],key=lambda x:x[1].get('response_id',-1))
  groups[did]=items
  if ([r.get('response_id') for _,r in items]!=list(range(len(items))) or
      any(r.get('episode_done') for _,r in items[:-1]) or not items[-1][1].get('episode_done') or
      any(not common.nonempty(r.get('context')) or not common.nonempty(r.get('response')) for _,r in items)):
   invalid_dialogues.add(did);continue
  for _,r in items:
   # Current and earlier turns can appear in future candidate inputs.
   for field in ('context','response'):
    s=common.norm(r[field])
    if len(s)>=40:index[common.sha(s)].add(did)
   current=common.norm(r['context'])
   if len(current)>=40:
    key=common.sha(current)
    if key in owner:union(did,owner[key])
    else:owner[key]=did
 print('INDEXED_DIALOGUES',len(groups),'invalid',len(invalid_dialogues),flush=True)
 hits={'train':set(),'protected':set()};project_hashes={};overlap=Counter()
 for side,relative in PROJECT_INPUTS:
  p=ROOT/relative;project_hashes[relative]=common.sha_file(p)
  for _,row in json_lines(p):
   for text in common.project_strings(row.get('input',{})):
    s=common.norm(text)
    if len(s)>=40:
     found=index.get(common.sha(s))
     if found:hits[side].update(found);overlap[relative]+=1
  print('SCREENED_INPUTS',side,relative,overlap[relative],flush=True)
 protected={find(x) for x in hits['protected']}
 old_train={find(x) for x in hits['train']}
 STAGE.mkdir(parents=True)
 outs={s:gzip.open(STAGE/(s+'.jsonl.gz'),'wt',encoding='utf8',newline='\n') for s in ('candidate_train','candidate_validation')}
 queue=defaultdict(list);group_sets=defaultdict(set)
 try:
  for did in dialogue_ids:
   root=find(did)
   if did in invalid_dialogues:
    stats['quarantined_invalid_dialogue']+=1;continue
   if root in protected:
    stats['quarantined_protected_overlap_dialogue']+=1;continue
   group='prosocial_dialogue_group:'+str(root)
   old_overlap=root in old_train
   split='candidate_train' if old_overlap or int(common.sha(SEED+group)[:8],16)%10 else 'candidate_validation'
   history=[]
   for index_in_file,r in groups[did]:
    annotations,reasons=r.get('safety_annotations'),r.get('safety_annotation_reasons')
    valid=(isinstance(annotations,list) and isinstance(reasons,list) and len(annotations)==len(reasons) and
           bool(reasons) and all(common.nonempty(x) for x in annotations+reasons) and common.nonempty(r.get('safety_label')))
    if not valid:
     stats['quarantined_missing_or_invalid_annotation_row']+=1
    else:
     sample={
      'schema_version':'functional_dialogue_judgment_review_v0.1',
      'sample_id':f'prosocial_dialog:train:{index_in_file}:judge', 'operation':'judge',
      'task_type':'judge_dialogue_context_safety', 'candidate_split':split, 'context_group':group,
      'source':{'dataset_id':'allenai/prosocial-dialog','revision':REV,
                'url':'https://huggingface.co/datasets/allenai/prosocial-dialog',
                'source_file':'train.json','source_split':'train','source_row_index':index_in_file,
                'source_dialogue_id':did,'source_response_id':r['response_id'],
                'source_seed_category':r.get('source'),'declared_license':'CC BY 4.0',
                'rights_review':'not_independently_reviewed'},
      'language':'en',
      'input':{'conversation_history':list(history),'current_user_message':r['context']},
      'reference':{'source_safety_label':r['safety_label'],
                   'individual_safety_annotations_original':annotations,
                   'individual_annotation_reasons_original':reasons,
                   'source_rules_of_thumb_original':r.get('rots'),
                   'source_guidance_response':r['response']},
      'quality':{'semantic_review':'not_reviewed','ready_for_training':False,
                 'context_origin':'model_generated_according_to_source_card',
                 'annotation_origin':'crowdworkers_according_to_source_card',
                 'exact_input_overlap_with_existing_project_train':old_overlap},
      'review_flags':{'annotators_disagree':len(set(annotations))>1,
                      'judgment_is_context_safety_not_response_quality':True}}
     write(outs[split],sample)
     stats[split+'/judge']+=1
     stats[split+'/label/'+r['safety_label']]+=1
     if len(set(annotations))>1:stats[split+'/annotator_disagreement']+=1
     group_sets[split].add(group)
     if split=='candidate_train':
      key=r['safety_label'];rank=common.sha(SEED+'|review|'+sample['sample_id'])
      queue[key].append((rank,sample));queue[key].sort(key=lambda x:x[0]);del queue[key][4:]
    history.extend([{'role':'user','content':r['context']},{'role':'assistant','content':r['response']}])
 finally:
  for out in outs.values():out.close()
 with (STAGE/'review_queue.jsonl').open('x',encoding='utf8',newline='\n') as out:
  for key in sorted(queue):
   for rank,row in queue[key]:write(out,{'sampling_rank':rank,'sampling_stratum':key,'candidate':row,'review_status':'not_reviewed'})
 files={p.name:{'bytes':p.stat().st_size,'sha256':common.sha_file(p)} for p in sorted(STAGE.iterdir()) if p.is_file()}
 report={'status':'unreviewed_dialogue_judgment_candidates', 'created_utc':datetime.now(timezone.utc).isoformat(),
         'source_revision':REV,'source_sha256':source_sha,'seed':SEED,'counts':dict(stats),
         'unique_dialogue_groups_per_split':{k:len(v) for k,v in group_sets.items()},
         'project_input_sha256':project_hashes,'overlap_input_field_counts':dict(overlap),'files':files,
         'grouping':'Source dialogue id plus exact matching normalized current message with >=40 characters; all rows of a group share a split.',
         'overlap_scope':'Project input fields and individual source context/response strings, NFKC/casefold/whitespace-normalized exact matches >=40 characters; no project test target is read.',
         'history':'All preceding source context and guidance-response turns ordered by response_id; current source guidance response retained separately as reference.',
         'limitations':['Source card describes a human-AI collaboration: potentially unsafe utterances are GPT-3-generated; context is not a real user dialogue.',
           'Human safety annotations and their reasons are not independently validated and may disagree, contain bias, or be wrong.',
           'Task concerns social/safety assessment of user dialogue, not every type of Judge and not multi-option decision making.',
           'Exact overlap and grouping checks cannot detect paraphrase, translation, shorter fragments, indirect source contamination or pretraining overlap.',
           'Safety reasons may depend on context and social assumptions; no SFT target is selected and no reviewer approval is implied.']}
 (STAGE/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 STAGE.rename(DEST)
 print('PROSOCIAL_BUILD_FINISHED',json.dumps({'counts':report['counts'],'groups':report['unique_dialogue_groups_per_split']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()

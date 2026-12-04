#!/usr/bin/env python3
"""Build a provenance-preserving review pool of candidate work processes.

Original UltraFeedback prompts and every available source completion are kept.
The route is a recall-oriented keyword index, not a quality judgment, chosen
answer, training set, or gradient span label. Only existing local files are read;
project/source test references are never read by this script.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from build_function_process_candidates_v0_2 import project_strings

SOURCE=ROOT/'data/raw/ultrafeedback_detailed'
DEST=ROOT/'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review'
STAGE=DEST.with_name(DEST.name+'.partial')
FILES=('sharegpt.jsonl','evol_instruct.jsonl','ultrachat.jsonl')
PROTECTED=(
 'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl',
 'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl',
 'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl',
 'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl',
 'data/processed/gradient_process_candidates/v0.2_human_feedback_review/candidate_validation.jsonl.gz',
)
CHOOSE=re.compile(r'(?i)\b(?:choos\w*|decid\w*|select\w*|compar\w*|weigh\w*|prioriti[sz]\w*|rank\w*|shortlist\w*|trade[ -]?offs?|pros and cons|which.{0,50}(?:better|prefer|should|suit))\b|选择|取舍|比较|优先级')
JUDGE=re.compile(r'(?i)\b(?:judg\w*|assess\w*|evaluat\w*|review\w*|audit\w*|check\w*|fact[ -]?check\w*|verif\w*|validat\w*|critic\w*|identif\w*.{0,30}(?:mistak\w*|issues?|risks?|errors?))\b|核对|审核|审查|判断|检查|验证')
MATERIAL=re.compile(r'(?i)\b(?:given|provided|following|below|based on|evidence|document|report|contract|proposal|response|statement|conversation|claim|requirement|constraint)\b|材料|依据|证据|文件|合同|方案|要求|约束')
EXAM=re.compile(r'(?i)\b(?:multiple[ -]choice|which of the following|math problem|solve the equation|quadratic|algebra|puzzle|riddle|exam question|quiz)\b|选择题|考试题|数学题|脑筋急转弯')
FICTION_CODE=re.compile(r'(?i)\b(?:write (?:an? )?(?:story|poem|essay|speech|program)|create (?:an? )?(?:app|story)|implement (?:an? )?(?:algorithm|function))\b|写(?:一篇|一个)?(?:故事|诗|程序)')


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()


def normalized(text):
 return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def key(text):return hashlib.sha256(normalized(text).encode('utf8')).hexdigest()


def read_gz(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:yield json.loads(line)


def write_gz(path,rows):
 with path.open('wb') as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
   with io.TextIOWrapper(gz,encoding='utf8',newline='\n') as out:
    for row in rows:out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination or staging already exists')
 source=json.loads((SOURCE/'SOURCE.json').read_text(encoding='utf8'))
 if source['status']!='downloaded_source_not_reviewed':raise ValueError('unexpected source status')
 source_hashes={}
 rows=[];counts=Counter();index=defaultdict(list)
 for filename in FILES:
  path=SOURCE/filename;actual=sha(path)
  if actual!=source['files'][filename]['sha256']:raise ValueError('source hash mismatch '+filename)
  source_hashes[filename]=actual
  with path.open(encoding='utf8') as f:
   for n,line in enumerate(f):
    counts['source_rows/'+filename]+=1
    item=json.loads(line);prompt=item.get('instruction')
    if not isinstance(prompt,str) or not 50<=len(prompt)<=12000:continue
    operations=[]
    if CHOOSE.search(prompt):operations.append('choose')
    if JUDGE.search(prompt):operations.append('judge')
    if not operations:continue
    if EXAM.search(prompt):
     counts['excluded_exam_or_math_cue/'+filename]+=1
     continue
    completions=item.get('completions')
    if not isinstance(completions,list) or not any(isinstance(c,dict) and isinstance(c.get('response'),str) and c['response'].strip() for c in completions):
     counts['excluded_missing_completion/'+filename]+=1
     continue
    group=key(prompt)
    record={'schema_version':'ultrafeedback_process_review_v0.1',
      'sample_id':'ultrafeedback:'+filename+':'+str(n), 'prompt_group':'normalized_prompt_sha256:'+group,
      'operation_candidates':operations, 'heuristic_flags':{'material_or_constraint_cue':bool(MATERIAL.search(prompt)),
      'writing_or_code_cue':bool(FICTION_CODE.search(prompt)), 'exam_cue_excluded':False},
      'source':{'dataset_id':'openbmb/UltraFeedback','revision':'40b436560ca83a8dba36114c22ab3c66e43f6d5e',
      'source_file':str(path.relative_to(ROOT)),'source_row_index':n,'source_category':item.get('source'),
      'declared_license':'MIT per source card; constituent source rights require review'},
      'input':{'original_instruction':prompt}, 'original_models':item.get('models'),
      'original_completions_and_annotations':completions,
      'quality':{'semantic_review':'not_reviewed','reference_choice':'not_selected',
      'completion_origin':'upstream_model_generated','annotation_origin':'upstream_GPT4_weak_feedback_per_source',
      'rights_review':'not_independently_reviewed','ready_for_training':False}}
    index[group].append(len(rows));rows.append(record)
 print('INITIAL_CANDIDATE_RECORDS',len(rows),'PROMPT_GROUPS',len(index),flush=True)
 protected=set();protected_hashes={}
 for name in PROTECTED:
  path=ROOT/name;protected_hashes[name]=sha(path)
  opener=gzip.open if path.suffix=='.gz' else open
  with opener(path,'rt',encoding='utf8') as f:
   for line in f:
    item=json.loads(line)
    for text in project_strings(item.get('input',{})):
     if len(normalized(text))>=40 and key(text) in index:protected.add(key(text))
  print('PROTECTED_INPUT_SCANNED',name,'groups',len(protected),flush=True)
 # v0.6 contains task wrappers. An exact original instruction inside a validation
 # prompt is also withheld; this is still not a paraphrase/translation check.
 help_dir=ROOT/'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
 help_manifest=json.loads((help_dir/'manifest.json').read_text(encoding='utf8'))
 help_val=help_dir/help_manifest['selection']['candidate_validation']['file']
 if sha(help_val)!=help_manifest['selection']['candidate_validation']['sha256']:raise ValueError('help validation hash')
 help_prompts=[normalized(r['prompt']) for r in read_gz(help_val)]
 for group,ids in index.items():
  prompt=normalized(rows[ids[0]]['input']['original_instruction'])
  if len(prompt)>=40 and any(prompt in val for val in help_prompts):protected.add(group)
 # A prior decision candidate split is a known project research split, not a
 # provenance guarantee. Only exact train matches receive the joinable marker.
 decision=ROOT/'data/processed/gradient_process_candidates/v0.7_natural_decision_review'
 decision_manifest=json.loads((decision/'manifest.json').read_text(encoding='utf8'))
 known_train=set()
 split_hashes={}
 for split in ('candidate_train','candidate_validation'):
  path=decision/(split+'.jsonl.gz');actual=sha(path);split_hashes[split]=actual
  if actual!=decision_manifest['files'][path.name]['sha256']:raise ValueError('decision split hash')
  for item in read_gz(path):
   group=key(item['input']['original_user_request'])
   if group in index:
    if split=='candidate_validation':protected.add(group)
    else:known_train.add(group)
 known_train-=protected
 by_output=defaultdict(list)
 for row in rows:
  group=row['prompt_group'].split(':',1)[1]
  category='protected_overlap_quarantine' if group in protected else ('known_candidate_train_prompt_review' if group in known_train else 'unlinked_review_only')
  row['project_group_disposition']=category
  by_output[category].append(row)
  counts['output/'+category]+=1
  for operation in row['operation_candidates']:counts['route/'+category+'/'+operation]+=1
  if row['heuristic_flags']['writing_or_code_cue']:counts['flag/'+category+'/writing_or_code_cue']+=1
  if row['heuristic_flags']['material_or_constraint_cue']:counts['flag/'+category+'/material_or_constraint_cue']+=1
 STAGE.mkdir(parents=True)
 output={}
 for category in ('known_candidate_train_prompt_review','unlinked_review_only','protected_overlap_quarantine'):
  path=STAGE/(category+'.jsonl.gz');items=by_output[category]
  write_gz(path,items)
  output[path.name]={'records':len(items),'prompt_groups':len({x['prompt_group'] for x in items}),
                     'sha256':sha(path),'bytes':path.stat().st_size}
 # A deterministic stratified sample is explicitly for inspection, not training.
 ordered=sorted(by_output['known_candidate_train_prompt_review']+by_output['unlinked_review_only'],
                key=lambda x:hashlib.sha256(('process-review-queue-v1|'+x['sample_id']).encode()).hexdigest())
 review=[];strata=Counter();seen=set()
 for item in ordered:
  for op in item['operation_candidates']:
   stratum=(op,item['source']['source_category'])
   if strata[stratum]<8 and item['sample_id'] not in seen:
    review.append(item);seen.add(item['sample_id']);strata[stratum]+=1
    break
 with (STAGE/'review_queue.jsonl').open('x',encoding='utf8',newline='\n') as out:
  for item in review:out.write(json.dumps(item,ensure_ascii=False)+'\n')
 manifest={'status':'unreviewed_process_candidates_review_only_not_training',
  'created_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),
  'source_metadata_sha256':sha(SOURCE/'SOURCE.json'),'source_files_sha256':source_hashes,
  'protected_input_files_sha256':protected_hashes,'help_validation_sha256':sha(help_val),
  'previous_decision_split_sha256':split_hashes,'counts':dict(sorted(counts.items())),
  'input_prompt_groups':len(index),'protected_prompt_groups':len(protected),'files':output,
  'review_queue':{'records':len(review),'sha256':sha(STAGE/'review_queue.jsonl')},
  'limitations':['No candidate or source score is independently verified. Keywords are high-recall routing signals, not operation or quality labels.',
   'Each source row contains multiple model-generated completions and GPT-4 feedback; no reference completion is selected.',
   'Known candidate-train match only means exact match to the prior decision candidate pool, not that the prompt is audited or training-ready.',
   'Unlinked prompt groups may not be used for downstream joining until project split and overlap checks are independently resolved.',
   'Known protected requests were compared by normalized exact input and limited substring checks only; paraphrase and translation overlaps remain possible.',
   'Underlying UltraFeedback constituent rights and factual correctness require review; sensitive or biased content may appear.',
   'FLAN is deliberately excluded due to the source containing many benchmark/answer-selection tasks.',
   'No project or source test references were read by this script.']}
 (STAGE/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 STAGE.rename(DEST)
 print('PROCESS_REVIEW_POOL_COMPLETE',json.dumps({'counts':manifest['counts'],'files':output,'review_queue':len(review)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

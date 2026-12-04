#!/usr/bin/env python3
"""Create a transparent review index; no record is declared training-ready."""
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re

ROOT=Path.cwd()
SOURCE=ROOT/'data/processed/gradient_process_candidates/v0.2_human_feedback_review'
DEST=ROOT/'outputs/data_audits/functional_atoms_v0_10_2/function_process_triage_v0_2'
STAGE=DEST.with_name(DEST.name+'.partial')

# Cues are intentionally imperfect and only direct reviewers to inspect a row.
PATTERNS={
 'explicit_math_terms':re.compile(r'(?i)\b(?:math(?:ematics)? problem|arithmetic|algebra|geometry|solve (?:the|for an?|for x|this) (?:equation|inequality)|quadratic equation)\b|数学题|算术题|方程|鸡兔同笼|长方体|求.{0,15}(?:面积|体积|容积)'),
 'numeric_expression':re.compile(r'\d\s*[+\-×÷*/=]\s*\d'),
 'classic_river_puzzle':re.compile(r'(?i)(?:wolf.{0,100}(?:goat|sheep).{0,100}(?:river|boat))|(?:狼.{0,100}羊.{0,100}(?:河|船))|(?:羊.{0,100}狼.{0,100}(?:河|船))'),
}

def file_sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def last_user(context):
 return next((m['content'] for m in reversed(context) if m.get('role')=='user'), '')

def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('Existing triage output')
 manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
 STAGE.mkdir(parents=True)
 counts=Counter()
 with gzip.open(STAGE/'review_index.jsonl.gz','wt',encoding='utf8',newline='\n') as out:
  for split in ('candidate_train','candidate_validation'):
   path=SOURCE/(split+'.jsonl.gz')
   if file_sha(path)!=manifest['files'][path.name]['sha256']:raise ValueError('Source hash mismatch: '+split)
   with gzip.open(path,'rt',encoding='utf8') as f:
    for line in f:
     row=json.loads(line)
     op=row['operation'];dom=str(row.get('source_domain','unknown'))
     prompt=last_user(row['input']['context'])
     cues=[key for key,pattern in PATTERNS.items() if pattern.search(prompt)]
     tie=(op=='choose' and row['reference']['tie_when_overall_zero'])
     human_disagreement=(op=='choose' and row['review_flags']['opposing_nonzero_annotator_preferences'])
     natural_scope_queue=(op in ('judge','choose') and dom in ('general','multilingual') and not cues and not tie)
     labels=[]
     if cues:labels.append('inspect_math_or_puzzle_cue')
     if dom=='stem':labels.append('source_stem_domain_inspect_task')
     if tie or human_disagreement:labels.append('preserve_preference_disagreement')
     if natural_scope_queue:labels.append('prioritize_natural_judgment_scope_review')
     if op=='choose':labels.append('two_response_comparison_not_multiple_plan_selection')
     if op=='judge':labels.append('feedback_on_response_not_full_judge_taxonomy')
     if op=='change':labels.append('feedback_guided_edit')
     counts[split+'/total']+=1
     counts[split+'/'+op+'/total']+=1
     for label in labels:counts[split+'/'+op+'/'+label]+=1
     record={'sample_id':row['sample_id'],'candidate_split':split,'operation':op,
             'context_group':row['context_group'],'source_domain':dom,
             'source_language_field':row['source_language_field'],
             'math_or_puzzle_cues_in_latest_user_message':cues,'review_routes':labels,
             'semantic_quality':'not_assessed','ready_for_training':False}
     out.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
 with (STAGE/'summary.json').open('x',encoding='utf8',newline='\n') as out:
  json.dump({'status':'routing_index_not_quality_acceptance',
    'created_utc':datetime.now(timezone.utc).isoformat(),
    'input_manifest_sha256':file_sha(SOURCE/'manifest.json'),'counts':dict(sorted(counts.items())),
    'limitations':['Routes overlap; they are counts of records, not independent contexts.',
      'Absence of a math cue is not proof of a natural task: keywords cover only some English and Chinese patterns and inspect only the latest user message.',
      'Priority based on source domain and cue absence does not evaluate whether the task, feedback, evidence, preference, or edited answer is correct.',
      'No route removes the record from the unreviewed pool, creates SFT targets, or overrides train/validation grouping.']},out,ensure_ascii=False,indent=2)
  out.write('\n')
 STAGE.rename(DEST)
 print('TRIAGE_FINISHED',json.dumps({'counts':dict(counts),'index_sha256':file_sha(DEST/'review_index.jsonl.gz')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()

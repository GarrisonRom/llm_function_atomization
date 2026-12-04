#!/usr/bin/env python3
"""Create a narrower, still-unreviewed queue from the recall-oriented source pool.

Records in this queue are not a train/test split, semantic labels, gold answers,
or references produced by the model to be trained. Original candidate responses
and their upstream weak feedback remain intact for later review.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,io,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/gradient_process_candidates/v0.9_ultrafeedback_process_review'
DEST=ROOT/'data/processed/gradient_process_candidates/v0.10_focused_process_review'
STAGE=DEST.with_name(DEST.name+'.partial')
OPERATOR=re.compile(r'(?i)\b(?:choos\w*|decid\w*|select\w*|recommend\w*|prefer\w*|which)\b|选择|取舍|推荐')
ALTERNATIVE=re.compile(r'(?i)\b(?:between|among|options?|alternatives?|candidates?|plans?|proposals?|strategies|approaches|solutions|versus|vs\.?|pros and cons|trade[ -]?offs?)\b|方案|选项|备选')
COMPARE=re.compile(r'(?i)\b(?:compar\w*|contrast\w*|pros and cons|trade[ -]?offs?|weigh\w*)\b|比较|对比|权衡')
JUDGE_START=re.compile(r'(?is)^\s*(?:(?:please|can you|could you|would you|i (?:want|need) you to)\s+)*(?:evaluat\w*|check\w*|review\w*|assess\w*|verif\w*|validat\w*|judg\w*|critique|identify (?:errors?|problems?|risks?))\b|^\s*(?:请)?(?:核对|审核|审查|判断|检查|验证)')
MATERIAL=re.compile(r'(?i)\b(?:given|provided|following|below|based on|evidence|document|report|contract|proposal|response|statement|conversation|claim|requirement|constraint|text)\b|材料|依据|证据|文件|合同|方案|要求|约束')
MATH=re.compile(r'(?i)\b(?:mathematic\w*|arithmet\w*|algebra|equations?|ternary|calculus|geometry|theorems?|numerical|calculate|calculat\w*)\b|数学|算术|方程|计算题')


def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()


def read(path):
 with gzip.open(path,'rt',encoding='utf8') as f:
  for line in f:yield json.loads(line)


def write(path,rows):
 with path.open('wb') as raw:
  with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
   with io.TextIOWrapper(gz,encoding='utf8',newline='\n') as out:
    for row in rows:out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('destination or staging already exists')
 manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
 if manifest['status']!='unreviewed_process_candidates_review_only_not_training':raise ValueError('unexpected source status')
 selected=[];math_index=[];other_index=[];counts=Counter();seen=set()
 for name in ('known_candidate_train_prompt_review.jsonl.gz','unlinked_review_only.jsonl.gz'):
  path=SOURCE/name
  if sha(path)!=manifest['files'][name]['sha256']:raise ValueError('source hash mismatch')
  for row in read(path):
   if row['sample_id'] in seen:raise ValueError('duplicate source sample id')
   seen.add(row['sample_id']);p=row['input']['original_instruction'];boundary=p[:300]+'\n'+p[-300:]
   routes=[]
   if OPERATOR.search(boundary) and ALTERNATIVE.search(p):routes.append('decision_candidate')
   if COMPARE.search(boundary) and (ALTERNATIVE.search(p) or ' and ' in p.lower() or ' or ' in p.lower()):routes.append('comparison_candidate')
   if len(p)>=180 and JUDGE_START.search(p) and MATERIAL.search(p):routes.append('judgment_candidate')
   math=bool(MATH.search(p));record_id={'sample_id':row['sample_id'],'prompt_group':row['prompt_group'],
        'source_disposition':row['project_group_disposition'],'focused_route_cues':routes}
   if math:
    record_id['reason']='math_or_calculation_keyword_requires_separate_scope_review'
    math_index.append(record_id);counts['math_cue_quarantine']+=1
   elif not routes or row['heuristic_flags']['writing_or_code_cue']:
    record_id['reason']='no_direct_route_cue_or_writing_code_flag'
    other_index.append(record_id);counts['other_review_only']+=1
   else:
    row['focused_route_cues']=routes
    row['project_review']={'status':'not_reviewed','operation_fit':None,'explicit_options_and_constraints':None,
          'reference_uses_supplied_evidence':None,'reference_completeness_and_uncertainty':None,
          'chosen_reference_index':None,'reviewer_identity':None,'notes':None}
    selected.append(row);counts['focused_review']+=1
    for route in routes:counts['route/'+route]+=1
    counts['focused_source/'+str(row['source']['source_category'])]+=1
 STAGE.mkdir(parents=True)
 outputs={}
 for name,rows in [('focused_review.jsonl.gz',selected),('math_cue_quarantine_index.jsonl.gz',math_index),
                   ('other_review_index.jsonl.gz',other_index)]:
  path=STAGE/name;write(path,rows);outputs[name]={'records':len(rows),'bytes':path.stat().st_size,'sha256':sha(path)}
 ranked=sorted(selected,key=lambda x:hashlib.sha256(('focused-process-review-v1|'+x['sample_id']).encode()).hexdigest())
 queue=[];strata=Counter();selected_ids=set()
 for item in ranked:
  for route in item['focused_route_cues']:
   stratum=(route,item['source']['source_category'])
   if strata[stratum]<4 and item['sample_id'] not in selected_ids:
    queue.append(item);selected_ids.add(item['sample_id']);strata[stratum]+=1;break
 with (STAGE/'review_queue.jsonl').open('x',encoding='utf8',newline='\n') as out:
  for item in queue:out.write(json.dumps(item,ensure_ascii=False)+'\n')
 out={'status':'focused_unreviewed_candidates_not_training',
      'created_utc':datetime.now(timezone.utc).isoformat(),'source_manifest_sha256':sha(SOURCE/'manifest.json'),
      'script_sha256':sha(Path(__file__)),'source_status':manifest['status'],'counts':dict(sorted(counts.items())),
      'unique_focused_prompt_groups':len({r['prompt_group'] for r in selected}),'files':outputs,
      'review_queue':{'records':len(queue),'sha256':sha(STAGE/'review_queue.jsonl')},
      'review_contract':['Identify whether the primary operation really is a judgment, comparison or decision.',
        'For decisions, record actual options, user constraints, supported elimination or tradeoffs and uncertainty.',
        'For judgments, check conclusion, claim-by-claim evidence, explanation and format separately.',
        'Do not select an answer until its claims have been checked against available material; record unavailable evidence and annotator disagreement.',
        'Inspect source license and component rights; assign disjoint project groups before any downstream training.'],
      'limitations':['All routing is keyword based; false positives and missed relevant samples remain.',
        'A mathematical keyword causes quarantine for scope review, not a claim that every numerical task is irrelevant.',
        'The queue retains upstream model-generated answers and upstream GPT-4 feedback without choosing a preferred answer.',
        'Every row is unreviewed and marked not training-ready; unlinked groups lack an approved project split.',
        'Source prompts, language, licenses, factual accuracy, and potential personal data remain to be reviewed.',
        'No test reference was read.']}
 (STAGE/'manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 STAGE.rename(DEST)
 print('FOCUSED_REVIEW_POOL_COMPLETE',json.dumps({'counts':out['counts'],'groups':out['unique_focused_prompt_groups'],
                                                'review_queue':len(queue)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Record three complete assistant draft reviews with field-anchored evidence.

These are complete within the stated task scope, not independent human reviews.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'data/processed/natural_function_holdout/multisource_calibration_drafts_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/multisource_full_calibration_assistant_review_20261121_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines() if line.strip()]


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('review output exists')
 manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
 for name in ('requests.jsonl','provisional_contracts.jsonl'):
  if sha(SOURCE/name)!=manifest['files_sha256'][name]:raise ValueError('source checksum mismatch')
 req={x['sample_id']:x for x in load(SOURCE/'requests.jsonl')}
 contracts={x['sample_id']:x for x in load(SOURCE/'provisional_contracts.jsonl')}
 reviews=[
  {'sample_id':'multisrc_cal_judge_cafe_02','operation':'judge',
   'task_fit':{'status':'provisionally_suitable','reason':'Explicit report, four atomic claims and a provided business/review source; project-created report, not source-user task.'},
   'reference_checks':[
    {'claim':'rating is 3.5','relation':'supported_by_material','evidence':[('source_context',"'business_stars': 3.5")]},
    {'claim':'outdoor seating is available in supplied data','relation':'supported_by_material','evidence':[('source_context',"'OutdoorSeating': True")]},
    {'claim':'Wi-Fi is confirmed available','relation':'insufficient_material','evidence':[('source_context',"'WiFi': None")]},
    {'claim':'all reviewers disliked food','relation':'contradicted_by_material','evidence':[('source_context','Blueberry pancakes rock. And the grits.')]},
   ],
   'format_rule':'No fixed JSON or fixed wording is required; prompt asks for each claim and specific field or text citations.',
   'conclusion_rule':'All four claims must be treated distinctly, including the two claims in the first sentence.',
   'evidence_rule':'Cite the two structured fields, the missing Wi-Fi field and at least one positive review; equivalent precise references are acceptable.',
   'reasoning_rule':'Explain why an unknown field does not prove absence and why one positive review refutes an all-negative claim.',
   'change_preservation_rule':'not_applicable',
   'uncertainty':'The real business, Wi-Fi and authenticity of reviews are not externally verified.',
   'remaining_review':'Independent reviewer should verify claim decomposition, alternative acceptable evidence and precise source coverage.'},
  {'sample_id':'multisrc_cal_choose_neighbor_04','operation':'choose',
   'task_fit':{'status':'provisionally_suitable','reason':'Two real source candidate replies to a concrete multi-turn conversation; comparative instruction was authored by the project.'},
   'reference_checks':[
    {'claim':'A repeats an earlier assistant reply','relation':'supported_by_material',
     'evidence':[('conversation','You have to decide whether you feel like they are actually doing something wrong.'),('candidate_a','You have to decide whether you feel like they are actually doing something wrong.')]},
    {'claim':'user wants to talk directly first','relation':'supported_by_material','evidence':[('conversation','talk to them about it myself before trying to get them in trouble')]},
    {'claim':'B promises a calm message will not be received negatively','relation':'supported_by_material','evidence':[('candidate_b','not going to be received negatively as long as you say it calmly')]},
   ],
   'format_rule':'No label or ranking format is mandatory; comparison must address both candidates.',
   'conclusion_rule':'Allow justified preference, tie or neither; no source preference is treated as unique truth.',
   'evidence_rule':'Point to the relevant prior reply, latest user intent, and B’s guarantee; equivalent citations are acceptable.',
   'reasoning_rule':'Contrast A’s repetition and B’s responsiveness, and account for B’s unjustified certainty; a preference for B does not endorse every statement.',
   'change_preservation_rule':'not_applicable',
   'uncertainty':'No evidence establishes how the neighbour will respond; relative priority of responsiveness and risk is a value choice.',
   'remaining_review':'Independent reviewer should check whether comparison criteria or acceptance of all alternatives are overly permissive.'},
  {'sample_id':'multisrc_cal_change_neutral_08','operation':'change',
   'task_fit':{'status':'provisionally_suitable_for_calibration_only','reason':'The original source requests a neutralizing edit of a concrete sentence; known project validation overlap excludes independent test use.'},
   'reference_checks':[
    {'claim':'source includes a positive assessment','relation':'present_in_source','evidence':[('source_request','other great pieces of work')]},
    {'claim':'source reference deletes great and retains the written categories','relation':'observed_in_reference',
     'evidence':[('source_edit_reference_unverified','write plays, novels and other pieces of work')]},
    {'claim':'notable remains an evaluative word','relation':'requires_contextual_human_judgment',
     'evidence':[('source_request','another notable author'),('source_edit_reference_unverified','another notable author')]},
   ],
   'format_rule':'A faithful sentence is sufficient; source request does not require a particular wrapper or exact source-reference wording.',
   'conclusion_rule':'A more neutral rendering that preserves the named author, plays, novels and other work can pass; removing or rephrasing notable is also permissible.',
   'evidence_rule':'For review, compare both the removed evaluative phrase and preserved facts to the supplied source; external biographical verification is outside this task.',
   'reasoning_rule':'An explanation is optional unless explicitly requested; an added explanation cannot substitute for performing the edit.',
   'change_preservation_rule':'Do not introduce new biographical claims, drop plays or novels, or alter the stated relation to the other works.',
   'uncertainty':'Whether every occurrence of notable must be removed is a contextual scoring question; the reference is not a unique gold answer.',
   'remaining_review':'Independent language review is needed for neutrality, temporal meaning and permissible alternatives.'},
 ]
 for review in reviews:
  sid=review['sample_id']; fields={**req[sid],**contracts[sid]}
  for check in review['reference_checks']:
   check['evidence']=[{'field':field,'quote':quote} for field,quote in check['evidence']]
   for e in check['evidence']:
    if e['quote'] not in fields[e['field']]:raise ValueError('evidence quote mismatch '+sid+': '+e['field'])
  review.update({'reviewer':'assistant_single_review','review_scope':'full_task_and_provisional_contract_within_stated_scope',
                 'independent_human_review':'pending','adjudication':'pending',
                 'source_rights_privacy':'pending','accept_as_final_test':False})
 STAGE.mkdir(parents=True,exist_ok=False)
 path=STAGE/'assistant_full_reviews.jsonl'
 with path.open('x',encoding='utf8') as f:
  for row in reviews:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
 out={'created_utc':datetime.now(timezone.utc).isoformat(),
      'status':'assistant_full_scoped_reviews_only_not_human_acceptance',
      'counts':{'judge':1,'choose':1,'change':1},'independent_human_reviews':0,
      'draft_manifest_sha256':sha(SOURCE/'manifest.json'),'script_sha256':sha(Path(__file__)),
      'reviews_sha256':sha(path),
      'caveats':['Full review means all named contract dimensions were considered; it does not mean the reviewer is correct.',
                 'Change is a known historical overlap and cannot be an independent test.',
                 'Quoted substrings are mechanically checked; interpretation, task suitability, and contract still need independent human review.']}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print(json.dumps({'assistant_full_scoped_reviews':3,'independent_human_reviews':0}))


if __name__=='__main__':main()

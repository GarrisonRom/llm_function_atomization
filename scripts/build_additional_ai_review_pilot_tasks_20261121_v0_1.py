#!/usr/bin/env python3
"""Package reviewed pilot inputs as calibration tasks, never final gold.

The Wiki editing tasks are project-authored: source revision intent is unknown.
"""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/data_audits/additional_ai_review_pilot_20261121_v0_1'
REV=ROOT/'outputs/data_audits/additional_ai_review_pilot_assistant_reviews_20261121_v0_1'
DEST=ROOT/'data/processed/natural_function_holdout/additional_ai_review_pilot_tasks_20261121_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')

# Explicit project-authored instructions; these do not infer the editor's intent.
CHANGE={
 '15120':{'input':'before','lang':'en',
  'prompt':'In this editing exercise, assume the foreign policy mentioned belongs to the British ministers. Correct the pronoun accordingly, preserving the dates, count, place, both sentences and all other text.',
  'required':['Change the relevant pronoun to agree with the plural ministers, under the stated assumption.','Preserve seven occasions, 1713–1728, Gibraltar, Parliament and the description of public opinion.'],
  'uncertain':'The assumption is part of this exercise; the historical referent is not independently verified.'},
 '4866':{'input':'after','lang':'en',
  'prompt':'Remove the quotation marks around the person’s name at the beginning of the paragraph. Keep all names, relationships, places, dates, titles and other text unchanged.',
  'required':['Remove only the quotation marks around the opening personal name.','Preserve the newspaper titles and their quotation marks, family relationships, place names and 1945.'],
  'uncertain':'The request is project-authored; the upstream reason for adding quotation marks is unknown.'},
 '12306':{'input':'after','lang':'en',
  'prompt':'Correct the split word “re calibrating” to standard continuous spelling. Preserve the acronym “G.P.J.” as written and otherwise retain the paragraph and its attribution.',
  'required':['Join re calibrating as recalibrating.','Preserve G.P.J. as given, the date, attribution, reporting claims and other content.'],
  'uncertain':'Do not infer that the source investigation or allegations were externally verified.'},
 '13622':{'input':'before','lang':'en',
  'prompt':'Rewrite this one-sentence biography as two clear sentences. Keep the full name, birth date, professions, both offices and the corresponding years. Do not add biographical facts.',
  'required':['Use two sentences.','Keep Martha M. Escutia, January 16 1957, politician and attorney.','Keep California State Senate 1998–2006 and California State Assembly 1992–1998 with correct office-year mapping.'],
  'uncertain':'The biographical details are retained from the supplied source and have not been independently fact-checked.'},
 '1180':{'input':'before','lang':'de',
  'prompt':'Formatiere den Text in drei Stichpunkten: (1) die beiden ProSieben-Serien mit den genannten Laufzeiten, (2) Shameless mit Ian und Debbie sowie den im Text genannten Aussagen, (3) How I Met Your Mother mit den im Text genannten Figuren und Darstellern. Bewahre die genannten Daten und Aussagen; erfinde keine zusätzlichen Fakten.',
  'required':['Use three German bullets organized according to the requested series groups.','Preserve both ProSieben series and the source-given date ranges.','Preserve the source’s statements about Ian and Debbie and the depiction of difficulties.','Preserve James, Barney, Wayne Brady, Neil Patrick Harris and the source’s stated relationship and actor claims.'],
  'uncertain':'This is restructuring supplied claims, not validation of biographical or broadcast facts; ambiguous or disputed assertions must not be presented as independently checked.'},
 '20147':{'input':'before','lang':'it',
  'prompt':'Correggi soltanto la punteggiatura del brano per renderlo più leggibile. Conserva esattamente la sequenza “HP 33sad” e tutte le altre informazioni; se il nome del modello è ambiguo, segnalalo senza inventarne uno.',
  'required':['Retain the exact sequence HP 33sad.','Preserve the anniversary, HP-35, Hewlett-Packard and the source’s stated relationship.','Change punctuation only and, if noting uncertainty, do not invent a corrected model name.'],
  'uncertain':'The sequence HP 33sad may contain a boundary or model typo; actual product history is not verified.'},
}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError(DEST)
 sm=json.loads((SRC/'extraction_manifest.json').read_text(encoding='utf8'))
 rm=json.loads((REV/'manifest.json').read_text(encoding='utf8'))
 if sha(SRC/'source_subset.jsonl')!=sm['source_subset_sha256']:raise ValueError('source hash mismatch')
 if sha(REV/'reviews.jsonl')!=rm['reviews_sha256']:raise ValueError('review hash mismatch')
 rows=[json.loads(x) for x in (SRC/'source_subset.jsonl').read_text(encoding='utf8').splitlines()]
 reviews={x['sample_id']:x for x in map(json.loads,(REV/'reviews.jsonl').read_text(encoding='utf8').splitlines())}
 requests=[];contracts=[]
 for row in rows:
  s=row['selection'];sid=s['sample_id'];r=reviews[sid];suffix=sid.rsplit(':',1)[-1]
  common={'sample_id':'pilot_task:'+sid,'source_sample_id':sid,'source_group':s['group'],
    'partition':'calibration_only_all_selected_source_groups_excluded_from_final_test',
    'rights_privacy':'pending','historical_independence':'not_established',
    'reviewer':'current_assistant_direct_single_review','independent_review':False}
  con={'sample_id':common['sample_id'],'status':'assistant_provisional_not_gold',
       'source_review_sample_id':sid,'source_review_sha256':rm['reviews_sha256']}
  if s['operation']=='judge':
   x=row['source_record']
   req={**common,'operation':'judge','source':x['source'],'language':'en',
    'source_context':x['source_context'],'original_user_query':x['original_user_query'],
    'object_to_assess':x['response_to_assess'],
    'project_prompt':'Assess the response against the supplied material. Separate substantive claims, identify material support, conflict or insufficient evidence, cite relevant passages, and distinguish source claims from externally verified facts.',
    'adaptation':'Project-authored Judge instruction around the source response and material.'}
   con.update({'claim_reviews':r['checks'],'acceptable_alternatives':r['acceptable_alternatives'],
    'warning':'Claim segmentation may be incomplete; evidence relation is relative to supplied material, not established external truth.'})
  elif s['operation']=='choose':
   x=row['source_record']
   req={**common,'operation':'choose','source':x['source'],'language':'en',
    'conversation':x['conversation'],'candidate_a':x['candidate_a'],'candidate_b':x['candidate_b'],
    'project_prompt':'Compare both candidates for the user’s latest request. Explain benefits, limitations and any unsafe or unsupported claims. You may choose either, prefer one conditionally, tie, or judge both inadequate; do not treat unverified facts as confirmed.',
    'adaptation':'Original source conversation and candidate pair with project-authored comparison instruction; upstream preference is not supplied as gold.'}
   con.update({'comparison':r['comparison'],'acceptable_decisions':r['acceptable_decisions'],
    'uncertainty':r['uncertainty'],'candidate_a_anchors':r['candidate_a_anchors'],
    'candidate_b_anchors':r['candidate_b_anchors'],
    'warning':'HH data card cautions against direct dialogue SFT; this is only an audit/calibration case.'})
  elif suffix in CHANGE:
   spec=CHANGE[suffix]
   content=row['source_before']['before'] if spec['input']=='before' else row['source_after_unverified']['after']
   req={**common,'operation':'change','source':'lang-uk/WikiEdits-MultiGEC','language':spec['lang'],
    'text_to_modify':content,'project_prompt':spec['prompt'],
    'adaptation':'A project-authored editing instruction on a selected source revision, not the source editor’s original request.',
    'revision_used':spec['input']}
   con.update({'required':spec['required'],'uncertainty':spec['uncertain'],
    'acceptable_alternatives':'Any output satisfying the specified goal and preservation constraints; no exact-match reference required.',
    'warning':'Source revision is not automatically a correct reference; task and contract were authored and self-reviewed by one assistant.'})
  else:
   continue
  requests.append(req);contracts.append(con)
 if len({x['sample_id'] for x in requests})!=len(requests):raise ValueError('duplicate task id')
 STAGE.mkdir(parents=True,exist_ok=False)
 for name,data in [('requests.jsonl',requests),('provisional_contracts.jsonl',contracts)]:
  (STAGE/name).write_text(''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in data),encoding='utf8',newline='\n')
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
  'status':'calibration_only_not_gold_not_training_or_final_test',
  'counts':dict(Counter(x['operation'] for x in requests)),
  'reviewer':'current_assistant_direct_single_review',
  'source_subset_sha256':sha(SRC/'source_subset.jsonl'),'review_sha256':sha(REV/'reviews.jsonl'),
  'excluded_groups_sha256':sha(SRC/'excluded_groups.jsonl'),'script_sha256':sha(Path(__file__)),
  'files_sha256':{n:sha(STAGE/n) for n in ['requests.jsonl','provisional_contracts.jsonl']},
  'limitations':['22 structured calibration tasks; 2 Wiki source pairs not turned into tasks.',
   'Instructions for Judge, Choose and Change are project-authored; source answers are not gold.',
   'All selected groups are excluded from final independent tests; overlay must be explicitly consumed.',
   'All tasks and references are assistant-reviewed drafts with unresolved rights and privacy.',
   'HH source card cautions against direct dialogue SFT.',
   'No source facts independently verified; no external model evaluation performed.']}
 (STAGE/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 STAGE.rename(DEST)
 print(json.dumps({'counts':manifest['counts'],'records':len(requests)},ensure_ascii=False))
if __name__=='__main__':main()

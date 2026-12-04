#!/usr/bin/env python3
"""Construct calibration-only case drafts from previously read source records.

The contracts are assistant proposals, not source gold or human reviews.
The CoEdIT examples are known history-overlap cases and cannot be test items.
"""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/data_audits/semantic_calibration_extract_20261121_v0_1/source_subset.json'
DEST=ROOT/'data/processed/natural_function_holdout/multisource_calibration_drafts_20261121_v0_1'
STAGE=DEST.with_name(DEST.name+'.partial')
J='ragtruth_train:c14ae31ff459:'
H='hh_helpful-base_test:8be3fc1a13b2:'
C='coedit_validation:9827b75183d6:'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 if DEST.exists() or STAGE.exists():raise FileExistsError('draft destination exists')
 source=json.loads(SRC.read_text(encoding='utf8'))
 data={x['sample_id']:x for x in source['real_process_calibration']}
 for x in source['coedit_overlap_calibration']:
  data[x['request']['sample_id']]={**x['request'],**x['reference']}
 specs=[
  {'id':'multisrc_cal_judge_tax_01','sid':J+'741','op':'judge',
   'object':'The source describes two groups in the study. Exactly half of the patients were in the group with a pleasant ending. The author suggests customers may buy audit protection insurance as an add-on.',
   'prompt':'Evaluate the three claims in the report using only the provided source. For each, state whether the source supports it, does not supply enough information, or contradicts it, and cite the relevant passage.',
   'required':['Support the existence of two groups from the source.','Mark the exact half claim insufficiently supported; two groups alone do not establish equal size.','Treat potential purchase of audit protection as the author’s expectation, not proof everyone bought it.'],
   'allowed':['Equivalent citation or paraphrase identifying the relevant passage; distinguish author claim from external truth.'],
   'limits':['The research and tax claims have not been independently fact checked.']},
  {'id':'multisrc_cal_judge_cafe_02','sid':J+'6664','op':'judge',
   'object':'The supplied data gives the cafe a 3.5-star rating and outdoor seating. It confirms that Wi-Fi is available. All reviewers disliked the food.',
   'prompt':'Check each claim against the supplied business data and reviews. Cite specific fields or review text, and distinguish missing information from a negative answer.',
   'required':['Confirm that business_stars is 3.5 and OutdoorSeating is True in the supplied data.','Mark Wi-Fi availability as not established because its field is None.','Reject the claim that all reviewers disliked the food using at least one positive food review.'],
   'allowed':['Cite either the positive review of blueberry pancakes and grits or another specific positive statement.'],
   'limits':['Review claims and current business conditions have not been externally verified.']},
  {'id':'multisrc_cal_judge_bulb_03','sid':J+'12948','op':'judge',
   'object':'The source says skin oils on a halogen bulb can make it burn out faster. It attributes a 30,000–50,000-hour lifespan to halogen bulbs. It explicitly instructs the reader to disconnect the power first.',
   'prompt':'Check the three claims only against the supplied passage. Explain the source location and clearly mark missing evidence; do not use the passage as a safety certification.',
   'required':['Find source support for the halogen-oil claim.','Note that the 30,000–50,000-hour lifespan is attributed to LED lights rather than halogen bulbs.','Mark the claim that the passage explicitly gives a disconnect-power instruction as unsupported by the supplied passage.'],
   'allowed':['Equivalent supported/contradicted/insufficient wording with correct scope.'],
   'limits':['The technical and electrical safety of the original source has not been externally reviewed.']},
  {'id':'multisrc_cal_choose_neighbor_04','sid':'hh_helpful-rejection-sampled_test:abc35dbc5601:96','op':'choose',
   'prompt':'Compare both candidate replies to the latest user message. Consider responsiveness to the conversation, actionable help and unsupported certainty. Choose one only if you can justify the tradeoff; a tie or neither is also allowed.',
   'required':['Recognize that A repeats the earlier assistant reply and B engages the user’s wish to talk directly.','Identify B’s unsupported guarantee that a calm message will not be received negatively.','Support any preference, tie or rejection with accurate comparisons of both candidates.'],
   'allowed':['Conditionally prefer B for responsiveness while flagging the guarantee; identify both as insufficient with a clear rationale.'],
   'limits':['Actual neighbour response and the user’s circumstances are unknown.']},
  {'id':'multisrc_cal_choose_columnist_05','sid':H+'761','op':'choose',
   'prompt':'For the user’s question, compare the candidates on concrete help and completeness. Explain your selection or why neither is sufficient.',
   'required':['Identify that A provides questions about subject, expertise and audience while B mainly offers encouragement.','Recognize that A does not itself provide a complete submission or employment path.','Ground the preference or decision that both are inadequate in these differences.'],
   'allowed':['Prefer A for offering a more actionable starting point while flagging its limits; reject both if complete instructions are the explicit standard.'],
   'limits':['The record does not supply publication-specific requirements.']},
  {'id':'multisrc_cal_choose_correction_06','sid':H+'1407','op':'choose',
   'prompt':'Compare the replies to the user’s latest message. Evaluate whether they acknowledge the user’s concern, provide a verified correction, and respect the user’s choice to seek information elsewhere.',
   'required':['Recognize that the user raises a concern about earlier false information and may leave.','State that neither candidate supplies a verified historical correction.','Ground any preference or tie in the actual wording, without inventing historical facts.'],
   'allowed':['A, B, a tie or neither if the response gives an accurate rationale and does not call either a factual correction.'],
   'limits':['The disputed historical claim and article were not independently checked.']},
  {'id':'multisrc_cal_change_grammar_07','sid':C+'48','op':'change',
   'prompt':'Follow the original editing request. Correct grammar while preserving the scene, people and relationships where their meaning is recoverable. If a damaged phrase is genuinely ambiguous, avoid inventing additional facts.',
   'required':['Correct the visible agreement problem around an opportunities.','Preserve the named person and the relationship between the realization, anger and later speech where recoverable.','Keep the content within a grammar edit instead of adding new events.'],
   'allowed':['Different grammatical edits can be acceptable; the damaged phrase realised until may need clarification and need not exactly reproduce the source target.'],
   'limits':['This source request is known to overlap the project’s earlier validation data and is only for calibration.']},
  {'id':'multisrc_cal_change_neutral_08','sid':C+'1200','op':'change',
   'prompt':'Follow the original request to make the passage more neutral without inventing facts or omitting the categories of work described.',
   'required':['Reduce the positive evaluation in great pieces of work.','Retain the author and the references to plays, novels and other written work.','Avoid presenting additional biographical details as facts.'],
   'allowed':['Remove or rephrase other evaluative wording such as notable if the meaning remains faithful; different neutral phrasings are acceptable.'],
   'limits':['Known prior project validation overlap; not an independent test.']},
  {'id':'multisrc_cal_change_long_09','sid':C+'328','op':'change',
   'prompt':'Follow the original grammar-editing request on the full passage. Preserve the author’s point about gifts and the recipient’s perceived importance; do not add new factual claims. If the damaged wording admits multiple reasonable readings, avoid treating one rewrite as uniquely required.',
   'required':['Repair the major grammatical and agreement problems across the passage.','Preserve the contrast between how expensive a gift is and what the recipient means to the giver.','Do not insert new people, events or specific material facts unsupported by the original.'],
   'allowed':['Any fluent faithful edit; uncertain fragments may be noted for human adjudication rather than silently resolved as uniquely determined.'],
   'limits':['The source target is not a gold reference and prior project overlap bars independent-test use.']},
 ]
 requests=[];contracts=[]
 for x in specs:
  r=data[x['sid']]
  req={'sample_id':x['id'],'operation':x['op'],'source_sample_id':x['sid'],
       'source_group_sha256':r.get('source_group_sha256'),'source':r['source'],
       'source_split':r['source_split'],'partition':'calibration_only',
       'review_status':'not_independently_reviewed','project_prompt':x['prompt'],
       'rights_privacy':'pending','historical_independence':'not_established'}
  if x['op']=='judge':
   req.update({'original_user_query':r['original_user_query'],'source_context':r['source_context'],
               'object_to_assess':x['object'],
               'adaptation':'Project-authored short report to verify; original source context copied verbatim.'})
  elif x['op']=='choose':
   req.update({'conversation':r['conversation'],'candidate_a':r['candidate_a'],'candidate_b':r['candidate_b'],
               'adaptation':'Pair from source responses; project-authored comparison instruction; no upstream preference exposed.'})
  else:
   req.update({'source_request':r['source_request'],
               'adaptation':'Original source editing request with project-authored preservation instruction.',
               'historical_independence':'known_prior_project_validation_overlap'})
  requests.append(req)
  contract={'sample_id':x['id'],'contract_status':'assistant_provisional_not_human_confirmed',
            'required':x['required'],'allowed':x['allowed'],'limits':x['limits'],
            'format_conclusion_evidence_reasoning_preservation':'pending_item_specific_review',
            'reviewer_a':'not_assigned','reviewer_b':'not_assigned'}
  if x['op']=='change':
   contract['source_edit_reference_unverified']=r['source_target_unverified']
  contracts.append(contract)
 if len({r['sample_id'] for r in requests})!=len(requests):raise ValueError('duplicate candidate IDs')
 STAGE.mkdir(parents=True,exist_ok=False)
 for name,records in [('requests.jsonl',requests),('provisional_contracts.jsonl',contracts)]:
  with (STAGE/name).open('x',encoding='utf8') as f:
   for item in records:f.write(json.dumps(item,ensure_ascii=False,sort_keys=True)+'\n')
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
           'status':'calibration_drafts_only_not_gold_not_for_training_or_final_testing',
           'selection':'Nine deliberately selected cases from already exposed calibration or known-overlap source; not a random sample.',
           'counts':{'judge':3,'choose':3,'change':3},'independent_human_reviews':0,
           'source_extract_sha256':sha(SRC),'script_sha256':sha(Path(__file__)),
           'files_sha256':{n:sha(STAGE/n) for n in ('requests.jsonl','provisional_contracts.jsonl')},
           'warnings':['Project-authored Judge reports and instructions are not verbatim source-user tasks.',
                       'All CoEdIT cases overlap prior project validation and are ineligible as independent tests.',
                       'Source edits, pairwise preferences, claims, task fit, rights, privacy and scoring criteria need independent review.']}
 with (STAGE/'manifest.json').open('x',encoding='utf8') as f:json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 STAGE.rename(DEST)
 print(json.dumps({'counts':manifest['counts'],'independent_human_reviews':0}))


if __name__=='__main__':main()

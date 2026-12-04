#!/usr/bin/env python3
"""Build traceable draft corrections for nine directly examined training records."""
from collections import Counter
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
AUDITS=ROOT/'outputs/data_audits'
BROAD=AUDITS/'full_corpus_broad_direct_ai_review_20261121_v0_1'
HIST=AUDITS/'full_corpus_direct_ai_review_20261121_v0_1'
OUT=ROOT/'data/processed/quality_repair_proposals_20261121_v0_1'

# These are draft modifications based only on the material available in each
# record. They must not be exported as a released training or test dataset.
PROPOSALS={
 'dolly_15k:databricks-dolly-15k.jsonl:4032':{
  'replacement':'Apache Spark has built-in support for Scala, Java, SQL, R, and Python. Third-party integrations provide support for the .NET CLR, Julia, and other environments or languages.',
  'reason':'Keep the source distinction between named built-in support and third-party support, rather than describe the .NET CLR itself as a programming language.',
  'evidence':['built-in support for Scala, Java, SQL, R, and Python','3rd party support for the .NET CLR, Julia'],
  'acceptable_alternatives':'Other concise answers that preserve built-in versus third-party support without describing the CLR as a language.',
  'open_questions':'External verification of current Spark support and use of SQL as a programming-language label was not performed.'},
 'dolly_15k:databricks-dolly-15k.jsonl:9768':{
  'replacement':'In the plan described in October 2022, the minimum age for a full pension would gradually rise from 62 to 65 by 2031. The required contribution period would increase from 42 to 43 years in 2027, and the 42 separate pension schemes would be streamlined.',
  'reason':'Include the contribution and scheme changes as well as the planned age change, while retaining the date and planned status.',
  'evidence':['pension reform scheduled for 2023 intended to raise the retirement age to 65','contributions would need to be made to qualify for the full state pension would increase from 42 to 43','42 separate pension schemes would be "streamlined"'],
  'acceptable_alternatives':'Equivalent summaries covering the main plans without asserting they became law.',
  'open_questions':'The material is a historical description of plans; later law was not researched.'},
 'dolly_15k:databricks-dolly-15k.jsonl:8382':{
  'replacement':'The material names Arabic and Berber as Morocco’s official languages. It also describes Moroccan Arabic dialects, Berber varieties, and the widespread use of French.',
  'reason':'Answer from the supplied material and remove unsupported claims about the prevalence of other languages.',
  'evidence':["Morocco's official languages are Arabic and Berber",'French is widely used in governmental institutions'],
  'acceptable_alternatives':'An answer may also name the three Berber varieties and Darija from the passage; externally verified additions are possible when sources are permitted.',
  'open_questions':'Not an exhaustive real-world language census and not checked against current external sources.'},
 'coedit:train.jsonl:55913':{
  'replacement':'Unusually, Israeli Prime Minister Binyamin Netanyahu reopened the 1948 issue by asking Palestinians to recognize Israel as a Jewish state.',
  'reason':'Retain the actor, requested recognition, and reference to the 1948 issue; avoid inserting a claim that the action occurred in 1948.',
  'evidence':['by requesting that the Palestinians recognize Israel as a Jewish state','reopened the 1948 file'],
  'acceptable_alternatives':'Other paraphrases preserving the same actor, request, and time relation.',
  'open_questions':'This is a linguistic preservation task; historical factuality is not established.'},
 'coedit:train.jsonl:39667':{
  'replacement':'Wichita State University is the third-largest school for education after high school in the state.',
  'reason':'Retain the ranking, institution, and statewide comparison rather than replace them with an unrelated city statement.',
  'evidence':['Wichita State University','the third-largest post-secondary institution in the state'],
  'acceptable_alternatives':'Equivalent simpler wording that preserves the third-largest statewide post-secondary ranking.',
  'open_questions':'The historical/current ranking has not been independently checked.'},
 'helpsteer3:feedback/train:16568:judge_response2':{
  'replacement':'The response gives several possible names for W, so it is relevant to the request. It would be more helpful to explain how each name would sound or why it might be a plausible alternative. The user was posing a hypothetical, not claiming that English does not use “double-u.”',
  'reason':'Distinguish the hypothetical request from a claim about current English and assess the actual list.',
  'evidence':['if in english we never used "double-u"','1. Wuh'],
  'acceptable_alternatives':'A different degree of helpfulness may be reasonable if supported by specific features of the response.',
  'open_questions':'The invented pronunciations are possible examples rather than objectively unique correct names.'},
 'helpsteer3:feedback/train:35954:judge_response1':{
  'replacement':'The response acknowledges the requested name and begins its second paragraph with “大B”. However, the whole reply starts with “了解” rather than “大B”, so it does not strictly follow the request to put the name before replying. A response that starts with “大B” would satisfy that part more directly.',
  'reason':'Assess the beginning of the entire response separately from the beginning of its second paragraph.',
  'evidence':['請你回話之前都先加上大B','了解，大B。我會按照您的要求'],
  'acceptable_alternatives':'A more permissive assessment is possible if the name is interpreted as only applying to future replies, but it should explain that interpretation.',
  'open_questions':'The user’s exact intended scope of “before replies” admits a contextual interpretation.'},
 'helpsteer3:preference/train:19634:choose':{
  'replacement':'The original reason for preferring Response 1 is not supported: Response 2 also names specific characters, including Goku, Vegeta and Gohan. Response 1 lists more characters in a structured format; Response 2 provides several imaginative swaps and suggestions for exploring them. A preference could depend on whether the user wants a longer list or creative descriptions, and the original character colors would need separate verification.',
  'reason':'Correct the false assertion that the second candidate has no concrete established-character references and make the preference conditional on criteria.',
  'evidence':['**Classic Characters:**','* **Goku:**','1. **Goku (Blue Hair, Black Gi)**'],
  'acceptable_alternatives':'Either candidate or a qualified tie can be preferred if justified from the actual candidates without inventing factual accuracy.',
  'open_questions':'Character designs and factual claims about original palettes were not externally checked.'},
 'helpsteer3:preference/train:22149:choose':{
  'replacement':'If the intended task is for Jacqueline to reply, Response 2 is somewhat more responsive to the request for a status check because it asks for identifying details and offers to look into the case. Both responses suggest clearing the browser cache and contacting support, so those shared tips alone do not distinguish them. Whether an assistant can actually check the application is not established by the prompt.',
  'reason':'Compare a differentiating action and explicitly retain uncertainty about role and actual access.',
  'evidence':['Hello Jacqueline','Clear your browser cache and cookies','I will also look into your case'],
  'acceptable_alternatives':'Another preference or a conditional tie is acceptable if it explains the assumed role and checks the candidate text.',
  'open_questions':'The original request is ambiguous about the intended role and access to application data.'},
}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def all_strings(x):
 if isinstance(x,str):yield x
 elif isinstance(x,dict):
  for v in x.values():yield from all_strings(v)
 elif isinstance(x,list):
  for v in x:yield from all_strings(v)


def main():
 if OUT.exists():raise FileExistsError(OUT)
 paths=[BROAD/'selected_records.jsonl',HIST/'selected_records.jsonl']
 reviews=[BROAD/'reviews.jsonl',HIST/'reviews.jsonl']
 rows={}
 for path in paths:
  for line in path.read_text(encoding='utf8').splitlines():
   row=json.loads(line);rows[row['sample_id']]=row
 verified_reviews={}
 for path in reviews:
  for line in path.read_text(encoding='utf8').splitlines():
   row=json.loads(line);verified_reviews[row['sample_id']]=row
 if not set(PROPOSALS).issubset(rows) or not set(PROPOSALS).issubset(verified_reviews):
  raise ValueError('missing previously examined record or review')
 records=[]
 for sid,proposal in PROPOSALS.items():
  row=rows[sid]
  inp=row.get('input') if 'input' in row else row.get('prompt')
  ref=row.get('reference') if 'reference' in row else row.get('target')
  chunks=list(all_strings(inp))
  if any(not any(e in s for s in chunks) for e in proposal['evidence']):
   raise ValueError('evidence anchor missing: '+sid)
  records.append({'sample_id':sid,'operation':row.get('operation'),'source':row.get('source'),
    'source_input':inp,'original_reference':ref,'proposed_reference':proposal['replacement'],
    'proposal_reason':proposal['reason'],'evidence_quotes':proposal['evidence'],
    'acceptable_alternatives':proposal['acceptable_alternatives'],'open_questions':proposal['open_questions'],
    'provenance':'current_assistant_draft_after_direct_review','independent_second_review':'not_performed',
    'rights_privacy':'not_cleared','training_ready':False,'usable_as_final_test':False})
 OUT.mkdir(parents=True,exist_ok=False)
 dest=OUT/'proposed_repairs.jsonl'
 dest.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records),encoding='utf8',newline='\n')
 manifest={'status':'traceable_repair_proposals_not_approved_training_or_test',
  'created_utc':datetime.now(timezone.utc).isoformat(),'count':len(records),
  'by_operation':dict(Counter(x['operation'] for x in records)),
  'input_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in paths+reviews},
  'output_sha256':sha(dest),'script_sha256':sha(Path(__file__)),
  'limitations':['Same assistant made the observations and repair proposals; no independent semantic review.',
   'Source-derived material and rights remain unverified; no automatic training release.',
   'All records are old training-side material and ineligible for independent final testing.',
   'Evidence-anchor presence cannot establish semantic correctness or factual truth.',
   'Other valid answers and conditional selections are retained as alternatives.']}
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(records),'by_operation':manifest['by_operation']},ensure_ascii=False))


if __name__=='__main__':main()

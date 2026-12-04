#!/usr/bin/env python3
"""Record 16 assistant assessments; text anchors must exist in source data."""
from pathlib import Path
import ast
import gzip
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/functional_atoms_v0_10_2/broad_process_inventory_v0_1/review_queue.jsonl.gz'
OUT=ROOT/'outputs/data_audits/semantic_manual_review_20261120'

# The selection was fixed by source/operation, size filters and a SHA-256 rank.
# These judgments are by this assistant, not independent human labels.
ITEMS={
 'helpsteer3:preference/train:21184:choose:produce': {
  'input_quote':'what is Netflix generate a very short reply.',
  'target_quote':'Netflix is a streaming service for movies and TV shows.',
  'assessment':'plausible_task_match_narrow',
  'notes':'The selected response is short and directly answers the user. This shows one narrow response, not a broad assessment of Produce. The raw source view contains the target among candidate responses; the v0.6 Produce renderer uses only the conversation.'},
 'helpsteer3:preference/train:29566:choose:produce': {
  'input_quote':'give me a response to',
  'target_quote':"That's a great summary of the importance of weather forecasting!",
  'assessment':'plausible_task_match_narrow',
  'notes':'The target is a short response to the discussion, whereas the other candidate repeats the original statement. This does not establish that the response is the only acceptable one.'},
 'tydiqa_primary:primary_task/train-00007-of-00012.parquet:4137': {
  'input_quote':'composed of atoms from more than one element held together by chemical bonds',
  'target_quote':'composed of atoms from more than one element held together by chemical bonds',
  'assessment':'source_grounded_exact_copy',
  'notes':'The target extracts a passage span in response to the question. The near-copy is compatible with the request but offers a narrow observation of generation.'},
 'gsm8k:main/train-00000-of-00001.parquet:5728': {
  'input_quote':'how much do 2 slices of cake and 1 cup of milk tea cost?',
  'target_quote':'#### 6',
  'assessment':'calculation_plausible_scope_mismatch',
  'notes':'2.40 × 3/4 × 2 + 2.40 = 6.00. The arithmetic is consistent, but this is a math word problem, not evidence of the requested natural decision workflow.'},
 'helpsteer3:feedback/train:10181:judge_response1': {
  'input_quote':'21. Eagerness',
  'target_quote':'The numbered list is incorrectly formatted.',
  'assessment':'partly_supported_partly_questionable',
  'notes':'The answer repeats Eagerness, Desire, Hunger and other words as the feedback says. The list is consecutively numbered 1–50, so the assertion that numbering is incorrectly formatted is not substantiated by a specific visible example; the user also did not explicitly request definitions.'},
 'helpsteer3:feedback/train:28665:judge_response1': {
  'input_quote':'slight settle (bounce )',
  'target_quote':'there is no singular "technical term"',
  'assessment':'aviation_expert_review_needed',
  'notes':'The feedback provides a concrete alternative involving oleo struts, but the user description is ambiguous and the claim that no single technical term exists is not verified by the supplied material.'},
 'halueval_mirror:qa/data-00000-of-00001.parquet:2687:judge:source_right': {
  'input_quote':'The ComBat was an aluminium cricket bat',
  'target_quote':'non_hallucinated',
  'assessment':'source_grounded_short_label',
  'notes':'The passage identifies ComBat as the subject of the incident at the Perth ground; the answer ComBat is supported. The source label provides no evidence quote or explanation.'},
 'anli:plain_text/train_r3-00000-of-00001.parquet:58915': {
  'input_quote':'Wash your hands thoroughly.',
  'target_quote':'neutral',
  'assessment':'plausible_neutral_reason_missing',
  'notes':'The passage advises washing with warm water but does not state that lack of warm water could contaminate the medicine; neutral is plausible. The source target does not provide a rationale.'},
 'helpsteer3:preference/train:25326:choose': {
  'input_quote':'Is this a coherent sentence?',
  'target_quote':'best answers and completes the prompt',
  'assessment':'comparison_reason_generic',
  'notes':'The first response says yes and explains while the second only names a system. The preference is plausible on task completion, but the target does not cite that concrete difference; style constraints may leave room for preference.'},
 'helpsteer3:preference/train:20718:choose': {
  'input_quote':'how many fights artur beterbiev has for amateurs',
  'target_quote':'major factual inaccuracies',
  'assessment':'external_facts_unverified',
  'notes':'The reference explicitly prefers Response 2, but labels the first inaccurate without identifying a specific error. Both candidates make external sports-history claims; supplied context alone cannot establish their truth.'},
 'ultrachat:train_sft:1f12f3978767d8e17ea2b3420c35cc583ef49e547a26df44b2224e6b0ae29380:turn0': {
  'input_quote':'Sometimes it is worn with a chador, or full body cloak',
  'target_quote':'other types only cover the head and sometimes the face',
  'assessment':'operation_misroute_and_unsupported_generalization',
  'notes':'The prompt requests a comparison and an origin, not a decision. The target says all other types only cover head or face, while the passage mentions a full-body chador. The answer correctly acknowledges that the passage does not state the burqa origin.'},
 'dolly15k:source:2833': {
  'input_quote':'Which ski pass',
  'target_quote':'recommend buying the epic pass',
  'assessment':'actual_decision_external_claims_unverified',
  'notes':'The answer recommends a specific pass with a stated criterion: access to more Tahoe options. Resort locations, pass terms and current availability are not established in the supplied prompt and require an external dated source.'},
 'helpsteer3:edit/train:5018:change': {
  'input_quote':'aforementioned changes',
  'target_quote':'previously noted changes',
  'assessment':'feedback_partly_addressed_semantic_nuance',
  'notes':'The edit restores the previously mentioned changes and says as follows. The original says final section while the target says conclusion section; their equivalence is not established by the short context.'},
 'helpsteer3:edit/train:3977:change': {
  'input_quote':'instead of paraphrasing the text',
  'target_quote':'confront assumptions and biases',
  'assessment':'feedback_addressed_plausible',
  'notes':'The target adds a discussion point about assumptions and biases rather than merely repeating the preceding post. It remains short. Other responses could also satisfy the request.'},
 'coedit:train.jsonl:57704': {
  'input_quote':"Stryker exploits Brooke's vulnerability. Stryker seduces the frightened actress.",
  'target_quote':"Exploiting Brooke's vulnerability, Stryker seduces the frightened actress.",
  'assessment':'plausible_coherence_edit',
  'notes':'The target merges the two clauses and retains the named participants and actions; the participial phrasing may strengthen the connection between the actions.'},
 'commitpackft_python:data/processed/commitpackft_python_permissive/data.jsonl:41579': {
  'input_quote':'Use single quotes instead of double quotes',
  'target_quote':"assert vcs.identify_repo(repo_url) == 'git'",
  'assessment':'static_ast_equivalence_under_narrow_contract',
  'notes':'Python ASTs of the original and target are equal when location fields are omitted, indicating the same parsed code. Triple-double-quoted docstring remains, so whether all quote forms were intended to change is ambiguous. Code was not executed.'},
}


def strings(v):
 if isinstance(v,str):yield v
 elif isinstance(v,dict):
  for x in v.values():yield from strings(x)
 elif isinstance(v,list):
  for x in v:yield from strings(x)


def file_sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()


found={}
with gzip.open(QUEUE,'rt',encoding='utf8') as f:
 for line in f:
  row=json.loads(line);sid=row['sample_id']
  if sid not in ITEMS:continue
  if sid in found:raise ValueError('duplicate selected ID')
  data=row['original_record'];target=data.get('target') if 'target' in data else data.get('reference')
  item=ITEMS[sid]
  if not any(item['input_quote'] in s for s in strings(data.get('input'))):raise ValueError('missing input anchor '+sid)
  if not any(item['target_quote'] in s for s in strings(target)):raise ValueError('missing target anchor '+sid)
  if sid.startswith('commitpackft_python:'):
   if ast.dump(ast.parse(data['input']['original_code']),include_attributes=False)!=ast.dump(ast.parse(target['edited_code']),include_attributes=False):
    raise ValueError('AST differs for quoted code case')
  found[sid]={'sample_id':sid,'source_pool':row['stratum']['pool'],
              'source_dataset':row['stratum']['source_dataset'],
              'operation_or_unverified_hint':row['stratum']['operation_or_hint'],
              'status':'assistant_single_pass_not_independent_human',**item}
if set(found)!=set(ITEMS):raise ValueError('missing selected samples')
OUT.mkdir(parents=True,exist_ok=False)
with (OUT/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
 for sid in ITEMS:f.write(json.dumps(found[sid],ensure_ascii=False)+'\n')
with (OUT/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
 json.dump({'status':'assistant_review_not_human_not_population_estimate','records':len(found),
  'selection':'Two examples per operation/pool combination, SHA256 ranked after English/unverified-language and length filters; no statistical population inference.',
  'queue_sha256':file_sha(QUEUE),'script_sha256':file_sha(Path(__file__).resolve()),
  'review_sha256':file_sha(OUT/'reviews.jsonl'),
  'limits':['Single assistant pass and task-specific scope; not independently adjudicated.',
            'Assessments concern visible text; external claims remain unverified.',
            'Selection conditions intentionally exclude long inputs; not representative.']},f,ensure_ascii=False,indent=2)
 f.write('\n')
print('ASSISTANT_REVIEWS_SAVED',len(found),flush=True)

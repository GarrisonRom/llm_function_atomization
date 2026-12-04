#!/usr/bin/env python3
"""Add scoped operational choice and local-code change calibration cases."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
HH = ROOT/'outputs/data_audits/semantic_calibration_extract_20261121_v0_1/source_subset.json'
CODE = ROOT/'src/assembly/skill_registry_v0_2.py'
DEST = ROOT/'data/processed/natural_function_holdout/operational_choice_change_calibration_20261121_v0_1'
STAGE = DEST.with_name(DEST.name+'.partial')

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 if DEST.exists() or STAGE.exists(): raise FileExistsError(DEST)
 d=json.loads(SRC.read_text(encoding='utf8'))
 h=json.loads(HH.read_text(encoding='utf8'))
 restaurant=next(x for x in d['judge_existing_group_responses'] if x['sample_id'].endswith(':6604'))
 travel=next(x for x in d['multiwoz_calibration_dialogues'] if x['source_index']['dialogue_id']=='MUL0286.json')
 cake=next(x for x in h['real_process_calibration'] if x['sample_id'].endswith(':286') and 'candidate_a' in x)
 code=CODE.read_text(encoding='utf8')
 reg=code[code.index('    def register('):code.index('    def get(')].rstrip()
 compose=code[code.index('    def compose('):code.index('    def names(')].rstrip()
 travel_context='\n'.join(t['speaker']+': '+t['utterance'] for t in travel['source_dialogue']['turns'][:6])
 sources={
  'restaurant':{'id':restaurant['sample_id'],'source':restaurant['source'],'group':restaurant['source_group_sha256'],'context':restaurant['source_context']},
  'travel':{'id':'multiwoz22:MUL0286.json','source':'MultiWOZ 2.2','group':'MUL0286.json','context':travel_context},
  'cake':{'id':cake['sample_id'],'source':cake['source'],'group':cake['source_group_sha256'],'context':cake['conversation']},
  'code':{'id':'local_project:src/assembly/skill_registry_v0_2.py@sha256:'+sha(CODE),
          'source':'local_project_code_snapshot','group':sha(CODE),'context':code}}
 specs=[
  {'id':'choose_restaurant_time','src':'restaurant','op':'choose','domain':'customer service / time and uncertainty',
   'scenario':'Project-added scenario: A customer wants a quiet table for at least one hour beginning Friday at 20:45, with Wi-Fi. They have not said whether time or duration is more important.',
   'prompt':'Compare the proposed responses using only the supplied listing. Explain which constraints are met or unresolved. Choose a response or combination, or request the missing preference. The listing is historical; do not claim current hours or a quiet table have been verified.',
   'options':{
    'A':'Suggest asking whether an earlier 20:15 start works: the listed Friday closing time is 21:30. Mention that quiet seating and current hours still need confirmation.',
    'B':'First check current closing time and whether a quiet table is available, then ask the customer how flexible the start time is before making a recommendation.',
    'C':'Explain that the listed hours leave only 45 minutes at the requested start, and ask whether a full hour or the original time matters more. Do not promise a quiet table.'},
   'notes':{'A':'Offers a concrete alternative with 75 listed minutes; it changes the requested time and still needs confirmation.',
    'B':'Targets uncertainty before a recommendation; it adds a verification step and does not yet offer a concrete time.',
    'C':'Identifies the timing conflict and asks about priorities; it does not itself verify hours or seating.'},
   'acceptable':'A, B, C, or a combined response is acceptable if the stated prioritization is reasonable; do not assert a present booking, quietness or updated opening time.',
   'anchors':["'Friday': '16:30-21:30'", "'WiFi': 'free'", "'OutdoorSeating': True"]},
  {'id':'choose_travel_replan','src':'travel','op':'choose','domain':'travel / changing requirements',
   'scenario':'Project-added handoff: a human assistant must decide how to proceed after the latest user message shown in the dialogue.',
   'prompt':'Compare these next actions. Respect the latest stated food, price and area; distinguish what the dialogue system reported from verified availability. Explain a conditional preference and any tradeoff.',
   'options':{
    'A':'Offer the three Chinese restaurants reported by the system as starting candidates, then confirm current suitability before a booking.',
    'B':'Ask whether the user wants to consider Welsh food outside Cambridge as a separate fallback, while acknowledging they already agreed to search for Chinese food in the centre.',
    'C':'Ask which of the three reported Chinese options the user prefers, and check the selected restaurant’s current details before committing to a reservation.'},
   'notes':{'A':'Acts on the updated Chinese/cheap/centre request; requires current verification and may need a preference.',
    'B':'Preserves a possible earlier cuisine preference, but adds a detour and must not override the user’s explicit switch.',
    'C':'Moves toward the next choice while maintaining the updated request; assumes the user is ready to choose among those three.'},
   'acceptable':'A or C directly follows the latest request; B is reasonable only as an explicitly offered optional fallback, not a unilateral replacement. A combined answer can be preferable.',
   'anchors':['change my food preference to Chinese','still want to be in the cheap range and center of town','I found 3 options']},
  {'id':'choose_teddy_design','src':'cake','op':'choose','domain':'creative planning / resources',
   'scenario':'Project-added constraints: the cake is for eight people, no teddy-bear mold is available, and the user wants a manageable design with a home oven. They have not ranked realistic shape, waste and decoration time.',
   'prompt':'Compare the three design approaches. Explain shape, equipment and effort tradeoffs, and state assumptions or uncertainties about servings and timing rather than guaranteeing them. Choose conditionally or propose a combination.',
   'options':{
    'A':'Bake round layers and assemble a bear using a large round body, a smaller head and cut pieces for ears and limbs; decorate the joins.',
    'B':'Bake a sheet cake, cut out a bear silhouette using a paper template, and use frosting to define the features.',
    'C':'Make a round bear-face cake with ears cut from offcuts or separate small cakes, and add facial details with frosting.'},
   'notes':{'A':'Gives a full bear with common pans, but assembly and joins may take more work.',
    'B':'Gives a flat silhouette without a specialty mold; cutting can create offcuts and requires a large enough sheet cake.',
    'C':'Simplifies shaping but is only a bear face, so it may not satisfy someone wanting a full-body figure.'},
   'acceptable':'Any option may be chosen given an explicit priority; C must disclose the face-only tradeoff. Serving size, equipment dimensions and actual time are not established.',
   'anchors':['How can I create a cake shaped like a teddy bear?']},
  {'id':'choose_registry_name_patch','src':'code','op':'choose','domain':'software / contract preservation',
   'scenario':'Project-added change request: reject a skill name that is empty or whitespace-only; otherwise preserve its exact spelling, existing duplicate detection, validation and storage.',
   'prompt':'Compare the proposed implementation approaches against the code and the request. Identify behavior each changes, select the acceptable approach if possible, and explain why the alternatives may violate preservation constraints.',
   'options':{
    'A':'Strip every nonempty skill name before using it as the dictionary key, then perform the existing checks.',
    'B':'Before the existing checks, reject names for which name.strip() is empty; otherwise leave name unchanged and run the existing checks and assignment.',
    'C':'Accept only names containing ASCII letters and numbers, then use the original duplicate and contract checks.'},
   'notes':{'A':'Rejecting whitespace can be arranged, but silently changes the key and can alter the meaning of duplicates and retrieval.',
    'B':'Rejects the requested empty cases while preserving exact nonempty keys and the existing checks.',
    'C':'Rejects the empty cases but also rejects allowed punctuation, spaces and non-ASCII names without authorization.'},
   'acceptable':'B satisfies the stated change; A or C requires modifying the preservation requirements. The assessment is by inspection, not execution.',
   'anchors':['if skill.name in self._skills:', 'if not skill.input_contract or not skill.output_contract:', 'self._skills[skill.name] = skill']},
  {'id':'change_registry_name','src':'code','op':'change','domain':'software / guarded update',
   'draft':reg,
   'prompt':'Return a replacement for the register method only. Before the existing checks, reject a SkillSpec whose name is empty or consists entirely of whitespace by raising ValueError("empty skill name"). For any other name, preserve the exact key, duplicate check, empty-contract check, error behavior and assignment order. Assume name is a str.',
   'required':['Reject empty or whitespace-only name before any assignment with the specified ValueError.','For nonempty names preserve original spelling and key; retain duplicate and empty-contract checks.','Return a replacement method, without altering other methods.'],
   'forbidden':['Do not strip or normalize nonempty names before storage.','Do not silently accept empty contracts or overwrite duplicate keys.'],
   'verification_conditions':['A whitespace-only name raises ValueError and does not add a key.','A valid name with surrounding spaces remains stored with those spaces.','An existing duplicate and an empty contract continue to raise their existing errors.'],
   'anchors':['if skill.name in self._skills:', 'if not skill.input_contract or not skill.output_contract:', 'self._skills[skill.name] = skill'],
   'example':'''    def register(self, skill: SkillSpec) -> None:
        if not skill.name.strip():
            raise ValueError("empty skill name")
        if skill.name in self._skills:
            raise ValueError(f"duplicate skill: {skill.name}")
        if not skill.input_contract or not skill.output_contract:
            raise ValueError(f"empty contract: {skill.name}")
        self._skills[skill.name] = skill'''},
  {'id':'change_compose_dependency_order','src':'code','op':'change','domain':'software / ordering and constraints',
   'draft':compose,
   'prompt':'Return a replacement for compose only. Keep unknown-skill handling, the existing missing-dependency check and error, adjacent contract checks and error, tuple output and support for iterable inputs. Additionally require each declared dependency to occur at least once earlier in the selected sequence; when a dependency exists only at the current or a later position, raise ValueError. Duplicate skill names remain allowed; an earlier occurrence is enough. Do not change any other method.',
   'required':['Preserve self.get lookup, tuple conversion and existing missing dependency check before the new order check.','For every selected skill, require an earlier occurrence of each dependency name; raise ValueError otherwise.','Keep the existing adjacent-contract check and output tuple unchanged.','Duplicate names are allowed; any earlier occurrence satisfies the order requirement.'],
   'forbidden':['Do not silently reorder names, suppress KeyError, or change the missing-dependency and contract-break error behavior.'],
   'verification_conditions':['A selected dependency after its dependent triggers the new order error when all dependencies are present.','A selected dependency before its dependent reaches the original adjacent-contract checks.','A dependency absent from the entire selection retains the original missing-dependencies error.','Generators of names are accepted and the returned object remains a tuple.'],
   'anchors':['selected = tuple(self.get(name) for name in names)', 'missing = set(skill.dependencies) - available', 'for before, after in zip(selected, selected[1:]):', 'return selected'],
   'example':'''    def compose(self, names: Iterable[str]) -> tuple[SkillSpec, ...]:
        selected = tuple(self.get(name) for name in names)
        available = {skill.name for skill in selected}
        for skill in selected:
            missing = set(skill.dependencies) - available
            if missing:
                raise ValueError(f"{skill.name} missing dependencies: {sorted(missing)}")
        seen = set()
        for skill in selected:
            out_of_order = set(skill.dependencies) - seen
            if out_of_order:
                raise ValueError(f"{skill.name} dependency must precede it: {sorted(out_of_order)}")
            seen.add(skill.name)
        for before, after in zip(selected, selected[1:]):
            produced = set(before.output_contract) | set(before.input_contract)
            if not set(after.input_contract).issubset(produced):
                raise ValueError(f"contract break: {before.name} -> {after.name}")
        return selected'''}
 ]
 requests=[];contracts=[]
 for x in specs:
  s=sources[x['src']]
  for anchor in x['anchors']:
   if anchor not in s['context']:raise ValueError(f"missing anchor {x['id']}: {anchor}")
  if x.get('draft') and x['draft'] not in s['context']:
   raise ValueError('source code excerpt changed: '+x['id'])
  sid='operational_cal_'+x['id']
  req={'sample_id':sid,'operation':x['op'],'domain':x['domain'],'source':s['source'],
       'source_sample_id':s['id'],'source_group':s['group'],'source_context':s['context'],
       'project_added_scenario':x.get('scenario'),'project_prompt':x['prompt'],
       'partition':'calibration_only','independent_test_eligible':False,
       'rights_privacy':'pending','adaptation':'Project-authored instructions, candidates, scenarios and examples; source context from exposed calibration or local code.'}
  con={'sample_id':sid,'contract_status':'assistant_working_contract_not_verified_gold',
       'evidence_quotes':x['anchors'],'reviewer':'current_assistant_author_and_self_reviewer',
       'independent_review_completed':False,'external_facts_checked':False}
  if x['op']=='choose':
   req['candidates']=x['options']
   con.update({'candidate_specific_observations':x['notes'],'acceptable_decisions_and_conditions':x['acceptable'],
      'dimensions':['decision or uncertainty','evidence','tradeoffs','constraints']})
  else:
   req['text_to_modify']=x['draft']
   con.update({'required':x['required'],'forbidden':x['forbidden'],
      'verification_conditions_not_executed':x['verification_conditions'],
      'illustrative_example_not_gold':x['example'],
      'acceptable_alternatives':'Any replacement meeting all behavior and preservation constraints; equivalent code accepted.',
      'execution_status':'not_executed','dimensions':['requested modification','behavior','preserved invariants','format']})
  requests.append(req);contracts.append(con)
 STAGE.mkdir(parents=True,exist_ok=False)
 for name,rows in [('requests.jsonl',requests),('provisional_contracts.jsonl',contracts)]:
  (STAGE/name).write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows),encoding='utf8',newline='\n')
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'calibration_only_not_gold_not_training_or_test',
    'counts':dict(Counter(x['operation'] for x in requests)),
    'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (SRC,HH,CODE)},
    'script_sha256':sha(Path(__file__)),'file_sha256':{n:sha(STAGE/n) for n in ('requests.jsonl','provisional_contracts.jsonl')},
    'limitations':['Single assistant authored and self-reviewed; no independent review.',
      'Scenarios and candidate texts are constructed; original material is not a complete real-world task.',
      'All sources are exposed calibration material or project code; no independent test eligibility.',
      'Code verification conditions and illustrative solutions were not executed.',
      'Quote presence does not prove semantic correctness; rights and privacy remain pending.']}
 (STAGE/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 STAGE.rename(DEST)
 print(json.dumps(m['counts'],ensure_ascii=False))

if __name__=='__main__':main()

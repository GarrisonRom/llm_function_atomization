#!/usr/bin/env python3
"""Build source-grounded, assistant-authored calibration tasks and contracts.

No protected references are used. Project-authored tasks/examples are not gold.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
HH = ROOT / 'outputs/data_audits/semantic_calibration_extract_20261121_v0_1/source_subset.json'
DEST = ROOT / 'data/processed/natural_function_holdout/crossdomain_choice_change_calibration_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')

def digest(data):
 return hashlib.sha256(data).hexdigest()

def main():
 if DEST.exists() or STAGE.exists():
  raise FileExistsError(DEST)
 d = json.loads(SRC.read_text(encoding='utf8'))
 h = json.loads(HH.read_text(encoding='utf8'))
 rag = {x['sample_id'].rsplit(':', 1)[-1]: x for x in d['judge_existing_group_responses']}
 wiki = {x['sample_id'].rsplit(':', 1)[-1]: x for x in d['wiki_source_pairs']}
 hh = {x['sample_id']: x for x in h['real_process_calibration']}
 travel = next(x for x in d['multiwoz_calibration_dialogues'] if x['source_index']['dialogue_id'] == 'PMUL1854.json')
 # Include a sequence of actual utterances; remove the synthetic booking reference.
 travel_context = '\n'.join(t['speaker'] + ': ' + (t['utterance'].split(' and reference number')[0]
  if t['turn_id'] == '5' else t['utterance']) for t in travel['source_dialogue']['turns'][:10])
 career = hh['hh_helpful-base_test:8be3fc1a13b2:761']
 sources = {}
 for key, row in rag.items():
  sources['r'+key] = {'id': row['sample_id'], 'group': row['source_group_sha256'],
   'source': row['source'], 'split': row['source_split'], 'context': row['source_context'],
   'original_response': row['response_to_assess']}
 for key, row in wiki.items():
  sources['w'+key] = {'id': row['sample_id'], 'group': row['page_group'], 'source': 'lang-uk/WikiEdits-MultiGEC',
   'split': 'calibration', 'context': row['before'], 'source_revision_url': row['source_revision_url']}
 sources['career'] = {'id': career['sample_id'], 'group': career['source_group_sha256'], 'source': career['source'],
  'split': career['source_split'], 'context': career['conversation']}
 sources['travel'] = {'id': 'multiwoz22:' + travel['source_index']['dialogue_id'],
  'group': travel['source_index']['dialogue_id'], 'source': 'MultiWOZ 2.2', 'split': 'calibration',
  'context': travel_context}

 # Candidate wording and instructions below are project-authored, not dataset labels.
 choices = [
  {'id':'choose_migration_brief','src':'r318','domain':'public policy / journalism',
   'prompt':'Choose a brief for a reader. The reader has not specified whether policy design, rescue scale or political response matters most. Compare strengths and omissions against the article, state a conditional choice or explain why more information is needed. Do not treat predictions as completed events.',
   'options':{
    'A':'Mare Nostrum ended in October 2014. Its successor Triton was a Frontex operation with about one-third of its funding and a policing focus.',
    'B':'During its year, Mare Nostrum rescued an estimated 100,000 people. Italy reported 170,000 sea arrivals in 2014 and Italian ships picked up about 11,000 people in the previous week.',
    'C':'After the latest sinking, the European Commission called an urgent meeting. Mogherini called for shared responsibility, while member states were expected to disagree on priorities.'},
   'option_notes':{'A':'Good on program change and design, omits rescue scale and later policy debate.',
    'B':'Good on reported human scale and periods; omits the transition, funding and policy dispute.',
    'C':'Good on reported response and forecast disagreement; omits rescue counts and funding.'},
   'anchors':['estimated 100,000 people','170,000 migrants arrived in Italy by sea','called an urgent meeting','one-third of the funding'],
   'acceptable':'A, B or C can be chosen if the stated purpose supports the choice and omissions are acknowledged; asking about the reader’s priority or combining the three can also be reasonable.'},
  {'id':'choose_tax_editorial','src':'r739','domain':'finance / editorial',
   'prompt':'Select an introduction to a discussion of this opinion article. The brief does not specify which strand should dominate. Compare what each preserves, flag omitted context, and justify a conditional selection or request clarification.',
   'options':{
    'A':'The author cites an estimated eight in ten taxpayers receiving refunds averaging close to $3,000, then criticizes what they see as unfair features of the tax system.',
    'B':'The author links a pleasant ending in a medical experiment to the way tax refunds can shape people’s memory of an unpleasant process.',
    'C':'The author suggests that tax-service providers hope customers who see a refund may purchase add-on services or use provider-managed accounts.'},
   'option_notes':{'A':'Preserves scale and fairness argument, leaves out the experiment and provider incentives.',
    'B':'Preserves the analogy; leaves out refund statistics and the detailed criticism.',
    'C':'Preserves the provider-incentive hypothesis; omits statistics and the analogy. The wording correctly marks it as a suggestion.'},
   'anchors':['8 out of 10 American taxpayers get a refund','once helped to run an experiment','purchase add-on services'],
   'acceptable':'Any of A/B/C with an explicit priority and accurate limitations; a request for the intended audience or a combined introduction is also valid.'},
  {'id':'choose_restaurant_overview','src':'r6604','domain':'customer information / reviews',
   'prompt':'Select a concise overview for a reader who has not ranked facilities, the overall score, and review disagreements. Evaluate each option against the data and identify missing information. Report a conditional choice or explain why clarification is needed.',
   'options':{
    'A':"Petrini's in Goleta has a listed 3.0-star rating, outdoor seating and free Wi-Fi. One review praises ravioli; another criticizes undercooked pasta.",
    'B':'A reviewer praises the pizza and friendly staff, while another complains about burnt garlic bread and higher prices; a third enjoys ravioli but dislikes the water.',
    'C':'The listing describes a casual Italian restaurant with takeout, reservations and a parking lot. A reviewer describes it as family-owned and homey.'},
   'option_notes':{'A':'Gives listed rating, facilities and disagreement but omits service, prices and other reviews.',
    'B':'Covers all three visible reviews and their different experiences, but omits the score and facilities.',
    'C':'Useful facilities and reviewer perspective, but omits negative reviews and score; it is unsuitable if balance across reviews is mandatory.'},
   'anchors':["'business_stars': 3.0", "'WiFi': 'free'", 'undercooked and had zero taste','water tasted horrible'],
   'acceptable':'Prefer A or B if contrasting review experiences is central; C is defensible for an explicitly facilities-only audience if its missing negative reviews are disclosed. Asking for priorities is valid.'},
  {'id':'choose_film_culture','src':'r1469','domain':'arts / media',
   'prompt':'A cultural newsletter needs a short introduction, but has not stated whether it wants the unresolved plot, film technique or references. Compare the three drafts and select conditionally without claiming the article settles Tony’s fate.',
   'options':{
    'A':"David Chase explained shots in The Sopranos finale but did not reveal whether Tony lives or dies; the ending remains deliberately uncertain.",
    'B':"Chase describes how Journey's song, the entrance bell and Tony's repeated glances build tension in an apparently ordinary diner scene.",
    'C':"Chase links the scene's editing to 2001: A Space Odyssey and the bathroom visit to The Godfather."},
   'option_notes':{'A':'Emphasizes unresolved fate; omits how tension is created and the film references.',
    'B':'Emphasizes tension devices; omits the fate question and the cited references.',
    'C':'Emphasizes intertextual references; omits the other two themes.'},
   'anchors':['whether series protagonist Tony Soprano lives or dies','a bell rings every time','a nod to the famous scene in "The Godfather"'],
   'acceptable':'Each draft can serve its stated editorial focus; a combined introduction or request for the intended focus is acceptable.'},
  {'id':'choose_growing_stage','src':'r14699','domain':'agriculture / planning',
   'prompt':'Select a handout excerpt for a reader growing pumpkins. It is not yet known whether the reader needs soil preparation, ordinary sowing, or adaptation to strong winds. Compare relevance and omissions; do not add unverified agricultural advice.',
   'options':{
    'A':'The source suggests working leaves and raw manure into soil in autumn and incorporating rotted manure and compost in spring.',
    'B':'The source suggests placing two or three seeds together; if growing multiple plants, space the plants at least five feet apart, or three feet for mini varieties.',
    'C':'For a location with strong winds, the source mentions sowing in a trench about three inches deep. It also says to cover the seeds with soil and water after planting.'},
   'option_notes':{'A':'Most relevant to soil preparation; does not address seed placement or wind.',
    'B':'Addresses seeds and plant spacing; does not address soil preparation or wind.',
    'C':'Addresses the wind-specific option and watering; does not specify the normal spacing.'},
   'anchors':['Leaves and raw manure should be worked into the soil','Plant 2 or 3 seeds in the same area','If you live in a place with strong winds'],
   'acceptable':'A/B/C can be conditionally selected based on the stage and conditions; asking for those details or combining points is valid. Do not treat five feet as spacing between the two or three seeds.'},
  {'id':'choose_symposium_history','src':'w4224','domain':'education / organizational history',
   'prompt':'Choose a brief description for a general-audience program. It is not clear whether the organizer prioritizes origin, named organizers, or the committee’s role. Explain what each version retains and omits, then select conditionally or ask.',
   'options':{
    'A':'Students at the University of St. Gallen founded the symposium in 1969 in response to the international student protests of 1968.',
    'B':"Wolfgang Schürer, Clemens Ernst Brenninkmeyer, Franz Karl Kriegler, Urs Schneider and Terje I. Wölner-Hanssen spearheaded the initiative and established the International Students' Committee.",
    'C':"The International Students' Committee was established as a platform for constructive dialogue between decision-makers and the younger generation."},
   'option_notes':{'A':'Preserves founding date, student group and context; omits names and committee.',
    'B':'Preserves the five names and committee; omits dates, protest context and committee purpose.',
    'C':'Preserves committee purpose; omits the people and founding context.'},
   'anchors':['founded in 1969','in response to the international student protests of 1968','as a platform for constructive dialogue'],
   'acceptable':'A/B/C can be appropriate under different editorial priorities; factual claims are sourced to the supplied passage, not independently established.'},
  {'id':'choose_columnist_path','src':'career','domain':'career advice / communication',
   'prompt':'Compare these project-written replies to the person asking how to become a newspaper columnist. Each emphasizes a different starting step; choose or combine them, explain useful elements and limitations, and avoid promising publication.',
   'options':{
    'A':'Start by identifying the topics you can cover, the readers you want to reach and what your perspective adds. Draft two short sample columns to make that focus concrete.',
    'B':'Find publications whose audiences match your subject and read their submission guidance. Prepare a short pitch and a relevant writing sample; requirements differ by outlet.',
    'C':'Build a small portfolio and ask a trusted reader for feedback on clarity and evidence. Then revise a sample before approaching suitable outlets.'},
   'option_notes':{'A':'Helps define an editorial focus and offers samples, but does not explain how to approach an outlet.',
    'B':'Offers an outlet-specific pitch path, but says little about how to choose a topic or build a portfolio.',
    'C':'Emphasizes practice and feedback; gives less detail about pitching and outlet requirements.'},
   'anchors':['How do I become a columnist for a newspaper?'],
   'acceptable':'A/B/C or an integrated plan can be reasonable; explain tradeoffs and that acceptance depends on each publication. These options are project-written advice, not facts verified by the dialogue.'},
  {'id':'choose_travel_state','src':'travel','domain':'travel / state tracking',
   'prompt':'Choose a handoff note for another assistant. The receiving assistant may care most about the booking state, train timing, or hotel properties; its priority is unspecified. Compare the notes and do not treat an offered train as booked or a system claim as independent real-world verification.',
   'options':{
    'A':'The user requested a Tuesday hotel stay for five people and two nights; the system reported success. A train to Cambridge arriving 13:32 was offered, with no acceptance shown.',
    'B':'The hotel was described as moderate, four-star and having internet. For a train to Cambridge by 13:45, the system offered TR9688 arriving at 13:32.',
    'C':'The user requested a hotel booking and a train from Broxbourne on the same day. The system reported the hotel booking successful and offered a train, but no train booking is shown.'},
   'option_notes':{'A':'Gives hotel request, reported status and train timing; omits train ID and hotel amenities.',
    'B':'Gives hotel properties and train ID/time; omits the hotel booking result and user’s acceptance state.',
    'C':'Gives state transitions and departure city; omits head count, dates and exact arrival.'},
   'anchors':['2 nights starting Tuesday for 5 people','Your booking was successful','arrive by 13:32'],
   'acceptable':'A/B/C based on stated handoff priority, a combined note, or an explicit request for priority; system-reported success is not external confirmation.'},
 ]

 changes = [
  {'id':'change_news_correction','src':'r318','domain':'public policy / journalism',
   'draft':'At the end of 2014, Frontex said Triton was a humanitarian rescue replacement for Mare Nostrum. Mare Nostrum rescued 1,000 people in one week. In 2014 Italy received 170,000 arrivals by sea. Italy carried much of the task of sheltering and assisting migrants.',
   'prompt':'Correct the draft using only the article. Preserve the 2014 sea-arrival figure and Italy’s assistance role. Clearly distinguish the estimated number rescued over Mare Nostrum’s year from the number Italian ships picked up in the past week. Keep the Frontex director’s statement; do not claim Triton had an identical humanitarian mandate.',
   'required':['Keep Italy’s 170,000 sea arrivals in 2014 and its assistance role.','Use roughly 100,000 rescued over Mare Nostrum’s year, and distinguish the roughly 11,000 picked up by Italian ships in the past week.','State that Triton was described as policing-oriented and that the Frontex director said it was not a replacement.'],
   'forbidden':['Do not imply the 11,000 figure is a Mare Nostrum annual statistic.','Do not infer real-world facts beyond the article.'],
   'anchors':['estimated 100,000 people','picked up about 11,000 migrants in the past week','170,000 migrants arrived in Italy by sea','"Triton is not a replacement for Mare Nostrum."'],
   'example':'Italy ended Mare Nostrum in October 2014. Over its year, the Italian Navy and Coastguard rescued an estimated 100,000 people. In the past week, Italian ships had picked up about 11,000 migrants. Italy received 170,000 sea arrivals in 2014 and provided shelter and assistance. Triton was described as policing-oriented; a Frontex director said it was not a replacement for Mare Nostrum.'},
  {'id':'change_film_uncertainty','src':'r1469','domain':'arts / media',
   'use_original_response':True,
   'prompt':'Revise the passage against the article. Preserve Chase, the DGA Quarterly interview and both film references. Remove claims about widespread frustration and his intention not to be ambiguous. Make clear that Tony’s fate was not revealed and the ending was described as deliberately uncertain.',
   'required':['Retain Chase and DGA Quarterly.','Preserve both the 2001 and Godfather references in the correct broad relationship to the scene.','Keep the fate unresolved and the article’s description of deliberate uncertainty.'],
   'forbidden':['Do not assert that Tony lived or died.','Do not imply that the article establishes the number of frustrated viewers.'],
   'anchors':['DGA Quarterly','The end is deliberately uncertain and existential','2001: A Space Odyssey','"The Godfather"'],
   'example':'In DGA Quarterly, David Chase discussed how he constructed the final scene of The Sopranos without revealing whether Tony lives or dies. The article describes the ending as deliberately uncertain. Chase compared the editing to 2001: A Space Odyssey and described the man’s trip to the bathroom as a nod to The Godfather.'},
  {'id':'change_restaurant_evidence','src':'r7090','domain':'customer information / reviews',
   'use_original_response':True,
   'prompt':'Revise the overview using only the listing and reviews. Keep the location, 3.5-star field, takeout, outdoor seating, the positive and negative review experiences, and an accurate account of reservations and parking. Do not convert missing Wi-Fi or music values to “no”. Do not say the overall rating was calculated from only the three visible reviews.',
   'required':['Preserve the name, address/city and the supplied 3.5-star field.','Keep outdoor seating and takeout.','State reservations are false, street parking is true, garage and valet are false in the record.','Retain both positive food/service experiences and the negative sandwich/old-meat complaint, attributed to reviewers.','Treat Wi-Fi and music as unknown or omit them; do not infer review-count denominator.'],
   'forbidden':['No claims that reservations, garage or valet are available.','Do not invent a current service, business practice or factual menu.'],
   'anchors':["'business_stars': 3.5", "'RestaurantsReservations': False", "'WiFi': None",'Old meat!!!','very fast and our server was very friendly'],
   'example':"Saigon In and Out is listed at 424 State St in Santa Barbara, with a 3.5-star rating. The record lists outdoor seating, takeout and street parking, but no reservations, garage parking or valet parking. Wi-Fi and music are unspecified. Two visible reviewers praised the food and service; one mentioned summer rolls and a sweet-and-sour chicken hot pot. Another criticized the sandwiches and described the meat as old. The reviews reflect individual experiences."},
  {'id':'change_plant_spacing','src':'r14699','domain':'agriculture / instructions',
   'use_original_response':True,
   'prompt':'Revise the existing directions using only the supplied passage. Preserve autumn and spring soil treatments, the option of a lay-off plow and the wind-related trench. Clarify the difference between placing several seeds in one area and spacing separate plants; do not add a requirement to place seeds in the center of a row.',
   'required':['Keep leaves and raw manure in autumn, and rotted manure and compost in spring as source suggestions.','State two or three seeds can be placed in one area; distinguish that from the five-foot spacing of multiple plants and three-foot spacing for mini varieties.','Retain the row-making plow as an option and the approximately three-inch trench as conditional on strong winds.'],
   'forbidden':['Do not turn the spacing between plants into spacing between the two or three seeds.','Do not claim center of the growing area means center of a row.'],
   'anchors':['Leaves and raw manure should be worked into the soil','Plant 2 or 3 seeds in the same area','space them at least 5 feet','in a trench about 3 inches'],
   'example':'The passage suggests working leaves and raw manure into the soil in autumn and rotted manure and compost in spring. A lay-off plow can be used to make rows. Choose a spot toward the center of the intended vine-growing area and place two or three seeds together there. If growing more than one plant, the passage suggests at least five feet between plants, or three feet for mini varieties. In strong winds it mentions a trench about three inches deep.'},
  {'id':'change_symposium_structure','src':'w4224','domain':'education / organizational history',
   'use_source_context_as_draft':True,
   'prompt':'Rewrite the passage in three clear sentences. Preserve the 1969 founding, its relationship to the 1968 student protests, all five named people, the International Students’ Committee and its role. Do not add claims about who now runs the symposium.',
   'required':['Keep the founding year and 1968 protest context.','Keep all five names and their relationship to the initiative and the committee.','Keep the committee name and its dialogue purpose.','Use three sentences.'],
   'forbidden':['Do not add current governance or new institutional affiliations.'],
   'anchors':['founded in 1969','international student protests of 1968','Wolfgang Schürer','Terje I. Wölner-Hanssen','constructive dialogue'],
   'example':"Students at the University of St. Gallen founded the St. Gallen Symposium in 1969 in response to the international student protests of 1968. Wolfgang Schürer, Clemens Ernst Brenninkmeyer, Franz Karl Kriegler, Urs Schneider and Terje I. Wölner-Hanssen spearheaded the initiative and established the International Students' Committee (ISC). The committee was a platform for constructive dialogue between decision-makers and the younger generation."},
  {'id':'change_german_biography','src':'w2777','domain':'German / biography',
   'use_source_context_as_draft':True,
   'prompt':'Formuliere den Text als einen gut lesbaren deutschen Satz um. Bewahre beide Lebensdaten, Nürnberg als Geburts- und Sterbeort sowie das Jahr 1937, den Bruder Karl und die gemeinsame Herstellung von verpacktem Speiseeis in Nürnberg. Ergänze keine neuen biografischen Fakten.',
   'required':['One German sentence.','Retain birth 18 June 1917 and death 23 June 2004, both in Nuremberg.','Retain that Theo and brother Karl began producing packaged ice cream in Nuremberg in 1937.','Retain his identity as a German entrepreneur.'],
   'forbidden':['Do not convert the birth/death dates into production dates or invent company history.'],
   'anchors':['18. Juni 1917 in Nürnberg','23. Juni 2004 ebenda','1937','Bruder Karl','verpacktem Speiseeis'],
   'example':'Theodor Friedrich Schöller, ein deutscher Unternehmer, wurde am 18. Juni 1917 in Nürnberg geboren, starb dort am 23. Juni 2004 und begann 1937 zusammen mit seinem Bruder Karl in Nürnberg mit der Herstellung von verpacktem Speiseeis.'},
  {'id':'change_italian_neutral','src':'w23053','domain':'Italian / neutral editing',
   'use_source_context_as_draft':True,
   'prompt':'Rendi il brano più neutrale in italiano, rimuovendo i giudizi elogiativi senza inventare attribuzioni a critici. Conserva i testi filosofici, gli opuscoli sarcastici e i due principali campi di studio indicati. Non aggiungere fatti biografici.',
   'required':['Keep philosophical texts and satirical pamphlets as described.','Keep orthopedics and parasitology as the two main fields in the source.','Remove unqualified praise about intelligence and timeless arguments without inventing a critic.'],
   'forbidden':['Do not claim the person wrote only in these fields or add a biography.'],
   'anchors':['testi filosofici e opuscoli sarcastici','acuta intelligenza','ortopedia e la parassitologia'],
   'example':'Tra i suoi scritti vi sono testi filosofici e opuscoli sarcastici. I principali campi di studio dei suoi scritti sono l’ortopedia e la parassitologia.'},
  {'id':'change_tax_qualification','src':'r739','domain':'finance / attribution',
   'use_original_response':True,
   'prompt':'Revise the summary to distinguish the author’s views and forecasts from established facts. Preserve the reported refund rate and approximate average, the critique of two-earner marriage treatment, and the provider add-on hypothesis. Restore the qualification that capital returns were described as largely untaxed, without presenting that claim as independently verified.',
   'required':['Keep the article’s 8-in-10 refund statistic and approximate $3,000 average with attribution.','Retain the author’s critique of treatment of two-earner marriages.','Use the qualification largely untaxed for capital returns as the author’s claim.','Describe providers’ potential add-on purchases as the author’s hypothesis, not observed sales.'],
   'forbidden':['Do not turn largely untaxed into completely untaxed.','Do not assert that every taxpayer receives a refund or purchases insurance.'],
   'anchors':['8 out of 10 American taxpayers get a refund','average amount is close to $3000','laws are biased against two-worker marriages','largely untaxed returns from capital','purchase add-on services'],
   'example':'The article reports that eight in ten American taxpayers receive a refund averaging close to $3,000. Its author argues that the tax system is unfair to some two-earner marriages and describes returns from capital as largely untaxed. The author also suggests that providers hope refund recipients will purchase add-on services or use provider-managed accounts; the passage does not establish that customers actually did so.'},
 ]

 requests, contracts = [], []
 for spec in choices + changes:
  source = sources[spec['src']]
  op = 'choose' if 'options' in spec else 'change'
  for anchor in spec['anchors']:
   if anchor not in source['context']:
    raise ValueError(f"evidence anchor missing for {spec['id']}: {anchor}")
  request = {'sample_id': 'crossdomain_cal_' + spec['id'], 'operation': op, 'domain': spec['domain'],
   'language': 'de' if spec['id']=='change_german_biography' else ('it' if spec['id']=='change_italian_neutral' else 'en'),
   'source': source['source'], 'source_sample_id': source['id'], 'source_group': source['group'],
   'source_split': source['split'], 'source_context': source['context'],
   'source_revision_url': source.get('source_revision_url'),
   'project_prompt': spec['prompt'], 'partition': 'calibration_only',
   'adaptation': 'Source context copied or excerpted from already exposed calibration; instructions and candidates/examples are project-authored.',
   'privacy_and_constituent_rights': 'pending', 'independent_test_eligible': False}
  contract = {'sample_id': request['sample_id'], 'contract_status': 'assistant_working_contract_not_verified_gold',
   'evidence_quotes': spec['anchors'], 'external_facts_checked': False,
   'reviewer': 'current_assistant_author_and_self_reviewer',
   'independent_review_completed': False,
   'review_scope': 'source fit and provisional contract, single assistant; no claim of independent validation'}
  if op == 'choose':
   request['candidates'] = spec['options']
   contract.update({'candidate_specific_observations': spec['option_notes'],
    'acceptable_decisions_and_conditions': spec['acceptable'],
    'dimensions': ['selection or uncertainty', 'evidence and factual scope',
                   'comparison and tradeoffs', 'format if requested'],
    'example_self_check': 'Reviewed each option against visible material; acceptable decisions depend on declared priorities; no unique label asserted.'})
  else:
   request['text_to_modify'] = source['original_response'] if spec.get('use_original_response') else (
    source['context'] if spec.get('use_source_context_as_draft') else spec['draft'])
   request['text_to_modify_origin'] = 'source response' if spec.get('use_original_response') else (
    'source before-text, not source edit instruction' if spec.get('use_source_context_as_draft') else 'project-authored draft')
   contract.update({'required': spec['required'], 'forbidden': spec['forbidden'],
    'acceptable_alternatives': 'Other fluent outputs satisfying the task, evidence and preservation constraints are acceptable; exact-match is not required.',
    'illustrative_example_not_gold': spec['example'],
    'dimensions': ['requested change', 'preservation', 'evidence and attribution', 'unsupported additions', 'format if requested'],
    'example_self_check': 'The author checked the example against the listed task constraints and anchors; this is not independent or expert review.'})
  requests.append(request)
  contracts.append(contract)
 if len({r['sample_id'] for r in requests}) != len(requests):
  raise ValueError('duplicate IDs')
 STAGE.mkdir(parents=True, exist_ok=False)
 for name, rows in [('requests.jsonl', requests), ('provisional_contracts.jsonl', contracts)]:
  (STAGE/name).write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in rows),
   encoding='utf8', newline='\n')
 manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
  'status': 'assistant_authored_calibration_only_not_gold_not_for_training_or_final_test',
  'counts': dict(Counter(x['operation'] for x in requests)),
  'reviewer': 'current_assistant_author_and_self_reviewer',
  'source_sha256': {str(SRC.relative_to(ROOT)): digest(SRC.read_bytes()), str(HH.relative_to(ROOT)): digest(HH.read_bytes())},
  'script_sha256': digest(Path(__file__).read_bytes()),
  'file_sha256': {name: digest((STAGE/name).read_bytes()) for name in ['requests.jsonl','provisional_contracts.jsonl']},
  'limitations': ['All are previously exposed calibration sources, not independent test candidates.',
   'Project-authored options, instructions and examples are not upstream gold.',
   'One assistant constructed and self-reviewed; quote matching does not prove interpretation.',
   'Rights, privacy, factual accuracy and prior-model exposure are not fully resolved.',
   'The travel booking is a dialogue system report, not a verified actual booking.',
   'WikiEdits supplies before/after text but not the newly authored editing instructions.',
   'Other valid answers may exist; do not score by exact string match.']}
 (STAGE/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
 STAGE.rename(DEST)
 print(json.dumps(manifest['counts'], ensure_ascii=False))

if __name__ == '__main__':
 main()

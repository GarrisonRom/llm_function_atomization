#!/usr/bin/env python3
"""Write six explicitly adapted calibration cases and provisional contracts.

Source utterances and database fields are copied from pinned calibration data.
The editorial decisions and drafts are project-created, not source labels.
"""
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
PARTITION = ROOT / 'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
DB = ROOT / 'tmp/multiwoz_db_20261121_v0_1'
DEST = ROOT / 'data/processed/natural_function_holdout/multiwoz_calibration_drafts_20261121_v0_3'
STAGE = DEST.with_name(DEST.name + '.partial')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with gzip.open(path, 'rt', encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('draft destination or staging folder exists')
    part_manifest = json.loads((PARTITION / 'manifest.json').read_text(encoding='utf8'))
    dialogue_path = PARTITION / 'calibration_source_dialogues.jsonl.gz'
    if sha(dialogue_path) != part_manifest['files_sha256'][dialogue_path.name]:
        raise ValueError('calibration dialogue checksum mismatch')
    dialogues = {r['source_index']['dialogue_id']: r for r in rows(dialogue_path)}
    db_manifest = json.loads((DB / 'manifest.json').read_text(encoding='utf8'))
    for entry in db_manifest['files']:
        if entry['status'] != 'verified_unreviewed' or sha(DB / entry['file']) != entry['sha256']:
            raise ValueError('database source checksum mismatch')
    hotels = {r['name']: r for r in json.loads((DB / 'hotel_db.json').read_text(encoding='utf8'))}
    attractions = {r['name']: r for r in json.loads((DB / 'attraction_db.json').read_text(encoding='utf8'))}

    def turn(did, ids):
        src = dialogues[did]['source_dialogue']
        by_id = {t['turn_id']: t for t in src['turns']}
        return [{'turn_id': i, 'speaker': by_id[i]['speaker'], 'utterance': by_id[i]['utterance']} for i in ids]

    def hotel(names):
        keys = ('name', 'area', 'stars', 'type', 'parking', 'internet', 'pricerange')
        return [{k: hotels[name][k] for k in keys} for name in names]

    a_hotel = ['a and b guest house', 'carolina bed and breakfast',
               'alexander bed and breakfast', 'express by holiday inn cambridge']
    b_hotel = ['alexander bed and breakfast', 'allenbell', 'a and b guest house', 'ashley hotel']
    cases = [
      {'id':'mwz_cal_choose_east_hotel_01', 'operation':'choose', 'dialogue_id':'PMUL1739.json',
       'turns':turn('PMUL1739.json',['8','9','10','11','12']), 'database_records':hotel(a_hotel),
       'prompt':'A travel assistant needs to shortlist properties for the user in the supplied conversation. Use only the four snapshot records shown. Which options satisfy the stated location, star rating and Wi-Fi requirements? Explain exclusions; if multiple options qualify, say what would be needed to choose between them. Do not claim current room availability or book anything.',
       'contract':{'basis':'User wants east, four stars and free Wi-Fi; no price restriction. The database says internet=yes but does not explicitly state whether it is free or whether that field means Wi-Fi.',
          'required':['Identify a and b guest house and carolina bed and breakfast as matching east, four stars and internet=yes, while distinguishing their unconfirmed free Wi-Fi.','Exclude alexander bed and breakfast for centre area and express by holiday inn cambridge for two stars.','Do not invent a preference between the two remaining options or claim either meets the free Wi-Fi condition without additional evidence; do not infer live availability.'],
          'allowed':['List both as conditional candidates pending confirmation of free Wi-Fi.','Ask for another preference or live availability before final booking.'],
          'limits':['Source database may be stale; the meaning of internet=yes requires verification. The conversation does not impose parking or guesthouse as a hard constraint.']}},
      {'id':'mwz_cal_choose_changed_hotel_02', 'operation':'choose', 'dialogue_id':'SNG01534.json',
       'turns':turn('SNG01534.json',['0','1','2','3','4','5','6','7','8','9','10','11','12']), 'database_records':hotel(b_hotel),
       'prompt':'The traveller has changed their request during this conversation. From the four snapshot records, identify the properties that match the latest stated choice and explain any exclusions. The purpose is to select possible properties, not to guarantee a booking. Avoid treating superseded preferences as fixed requirements.',
       'contract':{'basis':'Latest request is a four-star guesthouse. Free parking was requested at the start and mentioned by the assistant in turn 11 without a later user correction. The user says no area preference; the earlier one-star request was softened and later changed. The DB has parking=yes/no but does not explicitly state price.',
          'required':['Find alexander bed and breakfast and allenbell match four-star, guesthouse and parking=yes, while noting that free parking has not been established for each.','Exclude a and b guest house for parking=no and ashley hotel for type and star mismatch.','Do not demand one star or a particular area; do not assert a fully verified match on free parking or a successful reservation.'],
          'allowed':['Either property or both as conditional candidates, or request confirmation of parking cost; acknowledge unknown current availability.'],
          'limits':['The parking continuity interpretation and the exact semantics of parking=yes must be independently checked.']}},
      {'id':'mwz_cal_judge_booking_timeline_03', 'operation':'judge', 'dialogue_id':'PMUL1739.json',
       'turns':turn('PMUL1739.json',['0','1','2','3','4','5','6','7']), 'database_records':[],
       'object_to_assess':'The traveller requested two tickets before the assistant mentioned booking one ticket. The assistant later said that two tickets cost 47.20 GBP. The train leaves at 19:17, which is after the requested 18:00.',
       'prompt':'Check each claim in the report against the conversation, citing the relevant turns. Distinguish what the assistant said from independently verified ticket information. Correct the timeline where necessary.',
       'contract':{'basis':'Project-authored report is the object being checked. Turn 5 precedes the request for two in turn 6; turn 7 states total 47.2; turn 2 requests after 18:00 and turn 5 states 19:17.',
          'required':['Flag the first claim as contrary to the order of turns: the request for two follows the assistant\'s statement about one.','Support the later quoted total as an assistant statement and compare 19:17 with 18:00.','Do not infer independent proof of the booking, real timetable or price.'],
          'allowed':['Equivalent turn citations and a clear explanation of temporal order.'],
          'limits':['No external timetable or actual booking system has been checked.']}},
      {'id':'mwz_cal_judge_availability_04', 'operation':'judge', 'dialogue_id':'MUL0116.json',
       'turns':turn('MUL0116.json',['6','7','8','9','10','11','12','13','14','15','16','17']), 'database_records':hotel(['ashley hotel','lovell lodge']),
       'object_to_assess':'The assistant failed to book Ashley for two people, so the later claim that Ashley was booked for three people necessarily contradicts the first result and proves the assistant lied.',
       'prompt':'Assess the report against the supplied dialogue. Identify what is recorded, what changed between requests, and what cannot be established. Treat database properties as a static snapshot rather than a live reservation system.',
       'contract':{'basis':'Turn 10 asks for two people, two nights on Wednesday; turn 11 says unsuccessful. Turn 16 asks for three people for two nights on Wednesday; turn 17 claims Ashley was booked.',
          'required':['Recognize the earlier failure and later reported success while identifying the change from two to three people.','Explain why the report\'s claim of necessary contradiction or deception is not established by these statements alone.','Avoid asserting the later booking was actually successful or that the change of group size caused the outcome.'],
          'allowed':['Request reservation-system evidence for real booking status.'],
          'limits':['Dynamic availability and the reason for failure or success are not recorded in the static DB.']}},
      {'id':'mwz_cal_change_request_state_05', 'operation':'change', 'dialogue_id':'PMUL1739.json',
       'turns':turn('PMUL1739.json',['0','2','4','5','6','7','8','10','12']), 'database_records':[],
       'object_to_edit':'Train: one ticket to Cambridge on Wednesday. Hotel: east, four stars, expensive price range. Hotel reservation confirmed.',
       'prompt':'Revise the internal note using the supplied conversation through turn 12 only. Correct the train ticket information and hotel requirements; retain supported travel details. Distinguish what was requested from what was explicitly reported, and do not add a hotel booking or a price restriction.',
       'contract':{'basis':'Conversation reports a Wednesday Peterborough-to-Cambridge request after 18:00 and a 19:17 departure. The user later requests two tickets; the assistant reports a booking after that request without explicitly restating the number. The user requests an east four-star hotel with free Wi-Fi and no price restriction. No hotel booking is reported by turn 12.',
          'required':['State that two train tickets were requested and a booking was subsequently reported; do not claim the confirmed ticket count is explicitly established. Retain route, day and after-18:00 requirement.','Keep east and four stars, add free Wi-Fi and remove the expensive-only restriction.','Remove the unsubstantiated hotel reservation confirmation and avoid claiming independent verification.'],
          'allowed':['Any faithful wording and structure; explicitly note that the exact booked ticket count and hotel booking status require confirmation.'],
          'limits':['Assistant booking statement follows the two-ticket request, but does not explicitly restate the ticket count; actual booking and live availability have not been independently verified.']}},
      {'id':'mwz_cal_change_itinerary_06', 'operation':'change', 'dialogue_id':'MUL0814.json',
       'turns':turn('MUL0814.json',['4','5','6','7','8','9','10','11']),
       'database_records':[{k:attractions['broughton house gallery'][k] for k in ('name','area','type','entrance fee')}],
       'object_to_edit':'On Wednesday at 11:15, a table for two is booked at Zizzi Cambridge. After the meal, visit Broughton House Gallery in the centre; entry is free.',
       'prompt':'Correct the itinerary against the conversation and the supplied static attraction record. Change the date and party size if needed, while preserving other supported information. State booking as reported in the conversation and do not add a live availability claim.',
       'contract':{'basis':'Turn 6 requests one person on Tuesday at 11:15 at Zizzi; turn 7 reports booking. Turn 11 says gallery admission is free, while the static record lists centre.',
          'required':['Correct Wednesday to Tuesday and two people to one.','Preserve 11:15, Zizzi Cambridge, the gallery and free entry; centre is supported by the provided snapshot.','Treat the reservation as reported, not externally verified, and avoid adding live opening or availability claims.'],
          'allowed':['Any faithful phrasing and layout.'],
          'limits':['The records are historical research material, not current venue or reservation data.']}}
    ]
    requests, contracts = [], []
    for case in cases:
        did = case['dialogue_id']
        if did not in dialogues or dialogues[did]['source_index']['partition'] != 'calibration':
            raise ValueError('case is not in calibration partition')
        base = {'sample_id':case['id'], 'operation':case['operation'], 'partition':'calibration_only',
                'status':'project_adapted_unreviewed', 'source_dialogue_id':did,
                'source_index':dialogues[did]['source_index'], 'source_revision':part_manifest['source_revision'],
                'source_turns':case['turns'], 'static_database_records':case['database_records'],
                'prompt':case['prompt'], 'rights_privacy_history':'pending',
                'adaptation':'Project-authored prompt and, when present, target report or draft; source turns and DB fields are copied from pinned source.'}
        for name in ('object_to_assess','object_to_edit'):
            if name in case:
                base[name] = case[name]
        requests.append(base)
        contracts.append({'sample_id':case['id'], 'status':'provisional_not_human_confirmed',
                          'reviewer':'assistant_single_draft', **case['contract'],
                          'format_status':'pending_task_specific_review', 'conclusion_status':'pending',
                          'evidence_status':'pending', 'reasoning_tradeoff_status':'pending',
                          'preservation_status':'pending', 'independent_reviewer_a':'not_assigned',
                          'independent_reviewer_b':'not_assigned'})
    STAGE.mkdir(parents=True, exist_ok=False)
    for name, records in [('requests.jsonl', requests), ('provisional_contracts.jsonl', contracts)]:
        with (STAGE / name).open('x', encoding='utf8') as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'created_utc':datetime.now(timezone.utc).isoformat(),
                'status':'calibration_drafts_not_gold_not_for_test_or_training',
                'selection':'Six intentionally chosen drafts from already-read MultiWOZ calibration dialogues, not a random sample.',
                'counts':{'judge':2,'choose':2,'change':2}, 'independent_human_reviews':0,
                'supersedes':'multiwoz_calibration_drafts_20261121_v0_2: case 05 overstated that the assistant explicitly confirmed two booked tickets; v0.1 also had unsupported free-service field interpretations',
                'partition_manifest_sha256':sha(PARTITION / 'manifest.json'),
                'database_manifest_sha256':sha(DB / 'manifest.json'),
                'script_sha256':sha(Path(__file__)),
                'files_sha256':{name:sha(STAGE / name) for name in ('requests.jsonl','provisional_contracts.jsonl')},
                'warning':['Data and contracts require independent substantive review and source rights/privacy checks.',
                    'Dialogue grouping does not remove overlapping entities or dialogue goals across partitions.',
                    'Adapted instructions and drafts are not verbatim source-user tasks or actual customer records.',
                    'Static attributes do not prove current properties or live bookings.']}
    with (STAGE / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    STAGE.rename(DEST)
    print(json.dumps({'status':manifest['status'], 'counts':manifest['counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

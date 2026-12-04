#!/usr/bin/env python3
"""Draft scoped corrections for selected round-two review holds."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1'
OUT=ROOT/'data/processed/random_round2_review_repair_drafts_20261121_v0_1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    selection=json.loads((DIR/'selection_manifest.json').read_text(encoding='utf-8'))
    review=json.loads((DIR/'review_manifest.json').read_text(encoding='utf-8'))
    if sha(DIR/'selected_records.jsonl')!=selection['selected_sha256']:raise ValueError('sample mismatch')
    if sha(DIR/'reviews.jsonl')!=review['outputs']['reviews.jsonl']:raise ValueError('review mismatch')
    rows={x['direct_review_item']:x for x in map(json.loads,(DIR/'selected_records.jsonl').read_text(encoding='utf-8').splitlines())}
    audits={x['direct_review_item']:x for x in map(json.loads,(DIR/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    code=rows[28]['record']['reference']['edited_code']
    old="if 'distutils' in sys.path:"
    if code.count(old)!=1:raise ValueError('unexpected item 28 code')
    data={
      22:{'kind':'replacement_reference_draft','proposal':{'edited_text':"I don't believe that at all."},
          'reason':'Preserve the original expression of disbelief.', 'limitations':'Other faithful paraphrases are valid.'},
      26:{'kind':'replacement_reference_draft','proposal':{'edited_text':'Nevertheless, many countries have yet to find a sustainable financing mix, so the share of private financing remains relatively high.'},
          'reason':'Preserve high private-financing share as a consequence, not as something lacking.',
          'limitations':'Causal language is inherited from the source and not externally established.'},
      28:{'kind':'minimal_code_patch_draft','proposal':{'edited_code':code.replace(old,"if 'distutils' in sys.modules:")},
          'reason':'The commit description specifically requires checking sys.modules.',
          'limitations':'Only the stated condition is repaired; imports, restoration, version compatibility and overall behavior were not executed.'},
      32:{'kind':'question_repair_draft','proposal':{'replacement_final_question':'About how many Canadians are of French origin?',
          'candidate_answer_id':'D'},'reason':'29 million times 30% gives about 8.7 million French Canadians nationwide, not necessarily residents of Quebec.',
          'limitations':'The population figures are inherited from the supplied passage and may be outdated.'},
      34:{'kind':'acceptable_answer_contract_draft','proposal':{'acceptable_candidates':['A','B'],
          'condition':'Both convey that ordinary inanimate toys do not drink; a preference for brevity is optional.'},
          'reason':'The candidates give equivalent central answers.', 'limitations':'A toy may simulate drinking; clarify literal vs simulated meaning if necessary.'},
      39:{'kind':'evidence_contract_draft','proposal':{'label_if_film_referent_not_supplied':'not_enough_information',
          'needed_context':'Passage naming Blindspotting as the film with the stated reviews.'},
          'reason':'The excerpt omits the film antecedent.', 'limitations':'Restoring source context may justify the upstream label.'},
      41:{'kind':'evidence_contract_draft','proposal':{'label_if_title_and_media_not_supplied':'not_enough_information',
          'needed_context':'Text identifying The Night Of as the named television miniseries.'},
          'reason':'A miniseries is a kind of series and the visible excerpt has no title.',
          'limitations':'Restored source context could support the claim rather than leave it unknown.'},
      42:{'kind':'evidence_contract_draft','proposal':{'label_if_entity_and_exclusivity_not_supplied':'not_enough_information',
          'needed_context':'A source explicitly identifying the club and the relevant sport or exclusivity contract.'},
          'reason':'The excerpt has an unresolved two-clubs reference.',
          'limitations':'Use the exact entity sense and source context when finalizing.'},
      48:{'kind':'replacement_reference_draft','proposal':{'output_text':'Arizona police say they seized 743 pounds of marijuana hidden in a septic tank truck carrying human waste, about 35 miles south of Tucson. Police estimated its street value at about $409,000 and arrested the driver.'},
          'reason':'Identify the core event and quantity instead of leaving “That much pot” without an antecedent.',
          'limitations':'Attributed to police and not independently verified; this is one of multiple valid summaries.'},
    }
    for n in data:
        if audits[n]['review']['status'] not in ('issue','defer'):raise ValueError(f'not held: {n}')
    OUT.mkdir(parents=True)
    dest=OUT/'proposed_repairs.jsonl'
    with dest.open('w',encoding='utf-8',newline='\n') as f:
        for n,proposal in data.items():
            row=rows[n]
            item={'direct_review_item':n,'sample_id':row['sample_id'],'source_path':row['source_path'],
                  'source_sha256':row['source_sha256'],'source_line_1based':row['source_line_one_based'],
                  **proposal,'status':'draft_by_same_ai_reviewer_not_independently_reviewed',
                  'approved_for_training_or_final_test':False}
            f.write(json.dumps(item,ensure_ascii=False)+'\n')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'draft_count':len(data),
              'sample_sha256':sha(DIR/'selected_records.jsonl'),'review_manifest_sha256':sha(DIR/'review_manifest.json'),
              'script_sha256':sha(Path(__file__)),'proposed_repairs_sha256':sha(dest),
              'limits':['Drafts do not change source files and are not approved for training.',
                        'Corrections and original judgments come from the same AI reviewer.',
                        'Code has not been executed; source rights and test independence remain undecided.']}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'draft_count':len(data),'sha256':manifest['proposed_repairs_sha256']}))


if __name__=='__main__':main()

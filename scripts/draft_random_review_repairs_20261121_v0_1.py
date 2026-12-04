#!/usr/bin/env python3
"""Produce traceable, non-approved proposals for selected reviewed issues."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_1/sampled_records.jsonl'
REVIEW=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_2'
OUT=ROOT/'data/processed/random_review_repair_drafts_20261121_v0_1'
EXPECTED='bcd326bda3f0b767f30aad9e45ee65306dcfcbf14a74cded04ec13d637cdb76d'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    if sha(SAMPLE)!=EXPECTED: raise ValueError('sample hash mismatch')
    manifest=json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf-8'))
    if sha(REVIEW/'reviews.jsonl')!=manifest['outputs']['reviews.jsonl']: raise ValueError('review hash mismatch')
    rows={r['review_item']:r for r in map(json.loads,SAMPLE.read_text(encoding='utf-8').splitlines())}
    reviews={r['review_item']:r for r in map(json.loads,(REVIEW/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    target_numbers=(12,25,27,55,66,68,78,83,96,106,112)
    for n in target_numbers:
        if reviews[n]['review']['status'] not in ('issue','defer'):
            raise ValueError(f'item {n} was not held')
    r27=rows[27]['record']['reference']['edited_text']
    if r27.count('Ms Deutschland')!=1: raise ValueError('unexpected item 27 source')
    r96=rows[96]['record']['reference']['output_text']
    original_96='Missiles have range that can reach Russia, Greece and southern Italy, Iran says .'
    if r96.count(original_96)!=1: raise ValueError('unexpected item 96 source')
    proposed_96="Jane's says that if Iran's reported range is accurate, Moscow, Athens and southern Italy are within range ."
    data={
      12: {'kind':'additional_behavior_checks','proposal':{'new_tests':[
              {'args':[0,-600],'expected':-183,'purpose':'y branch is smaller'},
              {'args':[0,-563],'expected':-146,'purpose':'both expressions equal'}]},
           'reason':'The original six examples exercise only the x branch.',
           'limitations':'Expected outputs were checked arithmetically; code was not executed here and finite tests are incomplete.'},
      25: {'kind':'replacement_reference_draft','proposal':{'edited_text':"Hopefully, I'll be able to send her to school next year."},
           'reason':'Preserve school rather than introduce college.', 'limitations':'Other faithful paraphrases are acceptable.'},
      27: {'kind':'minimal_text_repair_draft','proposal':{'edited_text':r27.replace('Ms Deutschland','Kabel Deutschland')},
           'reason':'Preserve the original named organization.', 'limitations':'Other changes in the legal paraphrase remain unverified.'},
      55: {'kind':'selection_contract_draft','proposal':{'provisional_preference':'B if its natural-number convention includes 0',
              'alternatives':['Correct A to define codomain as the specified target set and image as the reached subset.',
                              'Correct B by explicitly including 0 in its codomain or changing the example.']},
           'reason':'A confuses the target set with reachable outputs; B is clearer but its example depends on the convention for natural numbers.',
           'limitations':'The original upstream preference is preserved; neither candidate is automatically approved.'},
      66: {'kind':'label_draft','proposal':{'label':'neutral'},
           'reason':'Wanting an iPhone and wanting an apple for lunch can both be true.',
           'limitations':'The label is relative only to the provided premise.'},
      68: {'kind':'label_draft','proposal':{'label':'neutral'},
           'reason':'The provided 1994 date is the listing date, not a stated test date.',
           'limitations':'Do not import the actual test date from outside the given evidence.'},
      78: {'kind':'acceptable_answer_contract_draft','proposal':{'acceptable_material_supported_phrasings':[
              'woody plants','seed-producing plants with open seeds']},
           'reason':'Both descriptions are stated in the passage.', 'limitations':'The two descriptions are not claimed to be synonymous in all contexts.'},
      83: {'kind':'acceptable_answer_contract_draft','proposal':{'acceptable_material_supported_phrasings':[
              'Thomas Jefferson','Thomas Jefferson, with assistance from Charles-Louis Clérisseau']},
           'reason':'The material states both the designer and the assistant.',
           'limitations':'A short answer need not be marked incorrect merely for omitting the named assistant.'},
      96: {'kind':'replacement_reference_draft','proposal':{'output_text':r96.replace(original_96,proposed_96)},
           'reason':"Attribute conditional geographic reach to Jane's and the reported range to Iran.",
           'limitations':'Other summary claims were not independently checked against external reality.'},
      106:{'kind':'evidence_contract_draft','proposal':{'label_if_current_evidence_is_complete':'not_enough_information',
              'additional_evidence_needed':'Context identifying the disease, year and British Columbia cases.'},
           'reason':'The visible excerpt mentions four recoveries in BC but not disease or year.',
           'limitations':'The original source may supply the missing context; retrieve it before final labeling.'},
      112:{'kind':'evidence_contract_draft','proposal':{'label_if_no_referent_is_supplied':'not_enough_information',
              'additional_evidence_needed':'Source context explicitly establishing the antecedent of It.'},
           'reason':'The visible excerpt lacks a clear antecedent for It.',
           'limitations':'A recovered source context may establish the referent.'},
    }
    # Check the two proposed integer test results without executing source code.
    for test in data[12]['proposal']['new_tests']:
        x,y=test['args']
        if min(x-146,y+417)!=test['expected']: raise ValueError('bad proposed arithmetic test')
    OUT.mkdir(parents=True)
    dest=OUT/'proposed_repairs.jsonl'
    with dest.open('w',encoding='utf-8',newline='\n') as f:
        for n in target_numbers:
            row=rows[n]
            item={'review_item':n,'sample_id':row['sample_id'],'source_path':row['source_path'],
                  'source_sha256':row['source_sha256'],'source_line_1based':row['source_line'],
                  'linked_review_status':reviews[n]['review']['status'], **data[n],
                  'status':'draft_by_same_ai_reviewer_not_independently_reviewed',
                  'approved_for_training_or_final_test':False}
            f.write(json.dumps(item,ensure_ascii=False)+'\n')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'count':len(target_numbers),
            'sample_sha256':EXPECTED,'review_manifest_sha256':sha(REVIEW/'review_manifest.json'),
            'script_sha256':sha(Path(__file__)),'proposed_repairs_sha256':sha(dest),
            'limits':['Proposals were authored by the same reviewer and require further checking.',
                      'Source records and references are never overwritten.',
                      'Rights and split independence are not resolved.',
                      'The drafts are not automatically imported into any training data.']}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'draft_count':len(target_numbers),'sha256':result['proposed_repairs_sha256']}))


if __name__=='__main__': main()

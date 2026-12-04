#!/usr/bin/env python3
"""Run the corrected label-only ANLI view with the shared SFT pilot code."""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import run_lora_location_pilot_v0_1 as pilot

pilot.CONFIG = ROOT/'configs/training/lora_location_corrected_v0_2.json'
pilot.LOCATION = ROOT/'outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2'
pilot.DATA = pilot.LOCATION/'data'
pilot.SOURCE = pilot.DATA
pilot.old_eval.LINE_ANLI_LABEL_ONLY = re.compile(r'^(s\d+)\|(entailment|contradiction|neutral)$',re.I)
original_score = pilot.old_eval.score
original_assess = pilot.reassess.assess


def score(row,text):
    if row['task_kind']!='anli_label_only':
        return original_score(row,text)
    parsed=pilot.old_eval.lines(text,pilot.old_eval.LINE_ANLI_LABEL_ONLY)
    items=row['context']['items']
    valid=set(parsed)=={i['item_id'].lower() for i in items}
    correct=sum(parsed.get(i['item_id'].lower(),(None,))[0] == i['label'].lower() for i in items)
    return {'format_valid':valid,'items_total':len(items),'labels_correct':correct,
            'proxy_success':bool(valid and correct==len(items))}


def assess(row,pred):
    if row['task_kind']!='anli_label_only':
        return original_assess(row,pred)
    found=pilot.reassess.split_items(pred['final_output'])
    expected={x['item_id'].lower() for x in row['context']['items']}
    items=[]
    for item in row['context']['items']:
        iid=item['item_id'].lower(); candidates=found.get(iid,[])
        label=None
        if len(candidates)==1 and len(candidates[0])>=2:
            value=candidates[0][1].lower()
            if value in pilot.reassess.LABELS['anli_judge']: label=value
        result={'item_id':iid,'occurrences':len(candidates),'conclusion_value':label,
                'conclusion':pilot.reassess.states(label,item['label'].lower()),
                'evidence':'not_in_reference_contract','reason_text':'not_in_contract'}
        if len(candidates)!=1: result['parse_issue']='missing' if not candidates else 'duplicate'
        items.append(result)
    output={'sample_id':row['sample_id'],'task_kind':row['task_kind'],'language':row['language'],
            'stratum':row['stratum'],'dataset_id':row['source']['dataset_id'],'retry_used':pred['retry_used'],
            'old_format_valid':pred['score']['format_valid'],'old_proxy_success':pred['score']['proxy_success'],
            'format':'valid' if pred['score']['format_valid'] else 'invalid','conclusion':'item_level',
            'evidence':'item_level','reason_text':'item_level','unexpected_item_ids':sorted(set(found)-expected)}
    return output,items


pilot.old_eval.score=score
pilot.reassess.assess=assess


if __name__=='__main__':
    pilot.main()

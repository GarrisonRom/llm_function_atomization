#!/usr/bin/env python3
"""Make a new ANLI label-only pilot view; retain all source files unchanged."""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT/'configs/training/lora_location_corrected_v0_2.json'
OLD = ROOT/'outputs/experiments/research_reset_v0_1/lora_location_pilot/data'
SOURCE = ROOT/'outputs/experiments/scale_four_operations_v0_1/data'
DEST = ROOT/'outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/data'
OPS = ('produce','judge','choose','change')
PROMPT = ('For each claim, compare it to the material. Return ITEM|LABEL, one line per item. '
          'LABEL is entailment, contradiction, or neutral. Return only those lines.\n')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def convert(row):
    if row['task_kind'] != 'anli_judge':
        return row
    marker = '\nMaterial: '
    if marker not in row['instruction']:
        raise ValueError('unexpected ANLI input ' + row['sample_id'])
    row['instruction'] = PROMPT + 'Material: ' + row['instruction'].split(marker,1)[1]
    row['target'] = '\n'.join(x['item_id'] + '|' + x['label'] for x in row['context']['items'])
    row['function_id'] = 'itemized_response_check_anli_label_only'
    row['task_kind'] = 'anli_label_only'
    row['rejected'] = None
    for item in row['context']['items']:
        item.pop('source_annotator_reason', None)
    row.pop('prompt_tokens', None)
    row.pop('target_tokens', None)
    row['view_note'] = 'ANLI reason omitted because original field concerns model error, not necessarily final label justification.'
    return row


def read(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]


def save(p,rows):
    with p.open('x',encoding='utf8',newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')


def main():
    if DEST.exists(): raise FileExistsError(DEST)
    old_manifest = json.loads((OLD/'manifest.json').read_text(encoding='utf8'))
    if old_manifest['sample_sha256'] != sha(OLD/'mixed_candidate_train.jsonl'):
        raise ValueError('old frozen train view changed')
    source_manifest=json.loads((SOURCE/'manifest.json').read_text(encoding='utf8'))
    train=read(OLD/'mixed_candidate_train.jsonl')
    val={}
    for op in OPS:
        p=SOURCE/f'{op}_candidate_validation.jsonl'
        if sha(p)!=source_manifest['files'][p.name]['sha256']:
            raise ValueError('validation source changed: '+str(p))
        val[op]=read(p)
    old_ids={r['sample_id'] for r in train}
    if len(old_ids)!=len(train): raise ValueError('duplicate training IDs')
    train=[convert(r) for r in train]
    val={op:[convert(r) for r in rows] for op,rows in val.items()}
    counts=collections.Counter(r['task_kind'] for r in train)
    if counts['anli_label_only']!=480 or sum(r['task_kind']=='anli_label_only' for r in val['judge'])!=100:
        raise ValueError('unexpected ANLI row count')
    if {r['sample_id'] for r in train} != old_ids:
        raise ValueError('train IDs changed')
    validation_groups={g for rows in val.values() for r in rows for g in r.get('group_keys',[])}
    if any(set(r.get('group_keys',[])) & validation_groups for r in train):
        raise ValueError('declared validation-group overlap')
    DEST.mkdir(parents=True)
    outputs={}
    train_path=DEST/'mixed_candidate_train.jsonl'
    save(train_path,train)
    outputs[train_path.name]={'sha256':sha(train_path),'rows':len(train)}
    for op,rows in val.items():
        p=DEST/f'{op}_candidate_validation.jsonl'
        save(p,rows)
        outputs[p.name]={'sha256':sha(p),'rows':len(rows)}
    manifest={'status':'frozen','config_sha256':sha(CFG),'sample_sha256':sha(train_path),
              'source_old_manifest_sha256':sha(OLD/'manifest.json'),
              'source_validation_manifest_sha256':sha(SOURCE/'manifest.json'),
              'script_sha256':sha(Path(__file__)),'files':outputs,
              'changes':['ANLI requests and targets contain item IDs and labels only.',
                         'Source reason removed from this view; other input and reference data retained.',
                         'Train IDs and declared group separation preserved.'],
              'limitations':['ANLI label agreement is not rationale quality; other task references remain unreviewed.',
                             'Prompt and target token counts from the old view are removed for changed ANLI records.']}
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('CORRECTED_VIEW_FROZEN',json.dumps({'train_rows':len(train),'anli_train_rows':counts['anli_label_only'],
          'anli_validation_rows':100,'sample_sha256':manifest['sample_sha256']}),flush=True)


if __name__=='__main__': main()

#!/usr/bin/env python3
"""Screen selected option-swap diagnostic items for explicit option references."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import diagnose_mcq_label_permutation_v0_1 as diag

DEST=diag.BASE/'audits/mcq_option_reference_precheck_v0_1.json'
PATTERN=r'\b(?:all|none|both|either|neither)\s+of\s+(?:the\s+)?(?:above|below|following|these)\b|\b[A-D]\s+(?:and|or)\s+[A-D]\b|\b(?:option|choice|answer)\s+[A-D]\b'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    if DEST.exists():raise FileExistsError(DEST)
    cfg=json.loads(diag.CONFIG.read_text(encoding='utf8'))
    manifest=json.loads((diag.BASE/'data/manifest.json').read_text(encoding='utf8'))
    data=diag.BASE/'data/train.jsonl'
    if manifest['train_sha256']!=sha(data) or manifest['config_sha256']!=sha(diag.CONFIG):
        raise ValueError('source mismatch')
    for name,expected in manifest['tokenizer_file_sha256'].items():
        if sha(ROOT/cfg['model']/name)!=expected:raise ValueError('tokenizer mismatch')
    tok=AutoTokenizer.from_pretrained(ROOT/cfg['model'],local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    selected=diag.selected_rows(diag.read(data),tok,cfg['limits'])
    pattern=re.compile(PATTERN,re.I)
    records=[]
    for row,*_ in selected:
        prefix,options,label=diag.parse_candidates(row)
        hits=[m.group() for m in pattern.finditer(prefix+'\n'+'\n'.join(options.values()))]
        records.append({'sample_id':row['sample_id'],'source':row['source']['dataset_id'],'language':row['language'],
                        'answer_label':label,'pattern_hits':hits})
    report={'status':'complete','training_sha256':sha(data),'selection_script_sha256':sha(Path(diag.__file__)),
            'script_sha256':sha(Path(__file__)),'regular_expression':PATTERN,'samples':len(records),
            'flagged_samples':sum(bool(r['pattern_hits']) for r in records),'records':records,
            'limitations':['Keyword pattern detects only some explicit answer-letter or positional references.',
                'No human confirmed that every choice retains its intended meaning after permutation.',
                'Correct answers remain source labels and may contain errors.',
                'Passing this precheck does not validate the gradient experiment or prove a causal mechanism.']}
    DEST.parent.mkdir(parents=True,exist_ok=True)
    with DEST.open('x',encoding='utf8',newline='\n') as h:
        json.dump(report,h,ensure_ascii=False,indent=2);h.write('\n')
    print('MCQ_OPTION_PRECHECK_COMPLETE',str(DEST),sha(DEST),'samples',len(records),
          'flagged',report['flagged_samples'],flush=True)


if __name__=='__main__':main()

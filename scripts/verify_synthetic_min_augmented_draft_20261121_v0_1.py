#!/usr/bin/env python3
"""Check the min-template draft with the project's restricted AST interpreter."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import re
import safe_code_verifier_v0_10 as verifier

ROOT=Path(__file__).resolve().parents[1]
DRAFT=ROOT/'data/processed/functional_atoms/v0.10.1/min_branch_test_augmented_draft_20261121_v0_1'
OUT=ROOT/'outputs/data_audits/synthetic_min_augmented_verification_20261121_v0_1'
SPEC=re.compile(r'^Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.$')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    manifest=json.loads((DRAFT/'manifest.json').read_text(encoding='utf-8'))
    source=DRAFT/'candidate_train.jsonl'
    if sha(source)!=manifest['output_candidate_sha256']:raise ValueError('draft hash mismatch')
    OUT.mkdir(parents=True); output=OUT/'checks.jsonl'; counts=Counter()
    with source.open(encoding='utf-8') as stream,output.open('w',encoding='utf-8',newline='\n') as dst:
        for line,row in enumerate(map(json.loads,stream),1):
            match=SPEC.fullmatch(row['input']['specification'])
            if not match:raise ValueError('unexpected template')
            a,b=map(int,match.groups()); public=row['input']['public_tests']; hidden=row['reference']['hidden_tests']
            n=row['quality_audit_overlay']['source_hidden_test_count']
            old=public+hidden[:n]; augmented=public+hidden
            funcs={'reference':row['reference']['corrected_code'], 'original_bug':row['input']['original_code'],
                   'always_left':f'def solve(x, y):\n    return x + {a}\n',
                   'always_right':f'def solve(x, y):\n    return y + {b}\n'}
            result={}
            for name,code in funcs.items():
                result[name]={'old_all_passed':verifier.verify(code,old)['all_passed'],
                              'augmented_all_passed':verifier.verify(code,augmented)['all_passed']}
            counts.update({'rows':1,'reference_passes_augmented':int(result['reference']['augmented_all_passed']),
                           'original_bug_passes_augmented':int(result['original_bug']['augmented_all_passed']),
                           'always_left_passes_old':int(result['always_left']['old_all_passed']),
                           'always_left_passes_augmented':int(result['always_left']['augmented_all_passed']),
                           'always_right_passes_old':int(result['always_right']['old_all_passed']),
                           'always_right_passes_augmented':int(result['always_right']['augmented_all_passed'])})
            dst.write(json.dumps({'draft_line_1based':line,'sample_id':row['sample_id'],'results':result},ensure_ascii=False)+'\n')
    if counts['rows']!=manifest['counts']['rows']:raise ValueError('row count mismatch')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'draft_sha256':sha(source),
            'draft_manifest_sha256':sha(DRAFT/'manifest.json'),'script_sha256':sha(Path(__file__)),
            'verifier_sha256':sha(Path(verifier.__file__)),'counts':dict(counts),'checks_sha256':sha(output),
            'limits':['Uses a restricted expression-only AST interpreter, not an arbitrary Python runtime.',
                      'Tests and simple mutants cannot prove correctness for all inputs or all failure modes.',
                      'The checks are on training-side synthetic templates and are not an independent final test.',
                      'Passing does not resolve semantic suitability, licensing or split isolation.']}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(counts)))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Audit and propose missing branch tests for one explicit synthetic template.

No source code is executed and no original data or verifier is modified.
"""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import re
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SELECTION=ROOT/'outputs/data_audits/random_master_quality_review_20261121_v0_1/selection_manifest.json'
SOURCE='data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl'
OUT=ROOT/'outputs/data_audits/synthetic_min_branch_coverage_20261121_v0_1'
PATTERN=re.compile(r'^Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.$')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    m=json.loads(SELECTION.read_text(encoding='utf-8'))
    expected_sha=m['source_file_sha256'][SOURCE]
    if sha(ROOT/SOURCE)!=expected_sha:raise ValueError('source hash mismatch')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    with tempfile.TemporaryDirectory(prefix='.min_branch_',dir=OUT.parent) as tmp:
        stage=Path(tmp); audit=stage/'branch_coverage.jsonl'; draft=stage/'additional_tests_draft.jsonl'
        with audit.open('w',encoding='utf-8',newline='\n') as f, draft.open('w',encoding='utf-8',newline='\n') as g:
            with (ROOT/SOURCE).open(encoding='utf-8') as stream:
                for line_number,line in enumerate(stream,1):
                    row=json.loads(line)
                    if row.get('function_id')!='executable_python_repair_synthetic':continue
                    counts['synthetic_python_rows']+=1
                    inp=row.get('input') or {}; ref=row.get('reference') or {}
                    spec=inp.get('specification',''); match=PATTERN.fullmatch(spec)
                    if not match:
                        counts['other_templates_not_checked']+=1;continue
                    counts['min_template_rows']+=1
                    a,b=map(int,match.groups()); tests=(inp.get('public_tests') or [])+(ref.get('hidden_tests') or [])
                    branches=Counter(); problems=[]
                    if f'min(x + {a}, y + {b})' not in ref.get('corrected_code',''):
                        problems.append('reference_code_not_expected_template')
                    for test in tests:
                        args=test.get('args')
                        if not isinstance(args,list) or len(args)!=2 or not all(isinstance(v,int) and not isinstance(v,bool) for v in args):
                            problems.append('unsupported_test_args'); continue
                        x,y=args; left,right=x+a,y+b
                        branch='left' if left<right else ('right' if right<left else 'tie')
                        branches[branch]+=1
                        if test.get('expected')!=min(left,right):problems.append('incorrect_expected_value')
                    missing=[x for x in ('left','right','tie') if branches[x]==0]
                    counts['missing_left']+=int('left' in missing)
                    counts['missing_right']+=int('right' in missing)
                    counts['missing_tie']+=int('tie' in missing)
                    counts['missing_any_of_three']+=int(bool(missing))
                    counts['original_test_or_template_problem']+=int(bool(problems))
                    meta={'source_path':SOURCE,'source_sha256':expected_sha,'source_line_1based':line_number,
                          'sample_id':row.get('sample_id'),'a':a,'b':b,'existing_test_count':len(tests),
                          'existing_branch_counts':dict(branches),'missing_branches':missing,'problems':problems}
                    f.write(json.dumps(meta,ensure_ascii=False)+'\n')
                    proposals={
                        'left':{'args':[0,a-b+1],'expected':a},
                        'right':{'args':[0,a-b-1],'expected':a-1},
                        'tie':{'args':[0,a-b],'expected':a},
                    }
                    if missing and not problems:
                        for branch in missing:
                            x,y=proposals[branch]['args']; l,r=x+a,y+b
                            if proposals[branch]['expected']!=min(l,r) or (branch=='left' and not l<r) or (branch=='right' and not r<l) or (branch=='tie' and l!=r):
                                raise ValueError('generated test invariant failed')
                        g.write(json.dumps({**meta,'additional_tests':[{'branch':x,**proposals[x]} for x in missing],
                            'status':'draft_not_integrated_or_independently_verified'},ensure_ascii=False)+'\n')
                        counts['draft_rows']+=1
        outputs={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in (audit,draft)}
        result={'created_utc':datetime.now(timezone.utc).isoformat(),'source_sha256':expected_sha,
                'script_sha256':sha(Path(__file__)),'counts':dict(counts),'outputs':outputs,
                'limits':['Only the exact two-argument minimum synthetic template is analyzed.',
                          'Missing branches are coverage weaknesses, not proof the reference code is wrong.',
                          'Expected values and proposed cases are derived from the stated algebraic specification.',
                          'Source code is not executed and the other synthetic code templates are not covered.',
                          'Draft tests are not automatically integrated into any training or evaluation pipeline.',
                          'This audit establishes neither rights nor independent test quality.']}
        (stage/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps(result['counts']))


if __name__=='__main__':main()

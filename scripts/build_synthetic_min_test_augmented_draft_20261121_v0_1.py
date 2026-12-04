#!/usr/bin/env python3
"""Build a separate training-side min-template draft with added test cases.

The original file and existing tests are unchanged. The result is not approved
for training or independent evaluation, and candidate code is not executed.
"""
from copy import deepcopy
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]
AUDIT=ROOT/'outputs/data_audits/synthetic_min_branch_coverage_20261121_v0_1'
OUT=ROOT/'data/processed/functional_atoms/v0.10.1/min_branch_test_augmented_draft_20261121_v0_1'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    manifest=json.loads((AUDIT/'manifest.json').read_text(encoding='utf-8'))
    for name in ('branch_coverage.jsonl','additional_tests_draft.jsonl'):
        if sha(AUDIT/name)!=manifest['outputs'][name]['sha256']:raise ValueError('audit hash mismatch: '+name)
    all_audit=[json.loads(x) for x in (AUDIT/'branch_coverage.jsonl').read_text(encoding='utf-8').splitlines()]
    proposals=[json.loads(x) for x in (AUDIT/'additional_tests_draft.jsonl').read_text(encoding='utf-8').splitlines()]
    paths={x['source_path'] for x in all_audit}; source_hashes={x['source_sha256'] for x in all_audit}
    if len(paths)!=1 or source_hashes!={manifest['source_sha256']}:raise ValueError('source mapping mismatch')
    source=next(iter(paths))
    if sha(ROOT/source)!=manifest['source_sha256']:raise ValueError('source hash mismatch')
    audit={x['source_line_1based']:x for x in all_audit}; drafts={x['source_line_1based']:x for x in proposals}
    if len(audit)!=len(all_audit) or len(drafts)!=len(proposals):raise ValueError('duplicate source line')
    if len(audit)!=manifest['counts']['min_template_rows'] or len(drafts)!=manifest['counts']['draft_rows']:
        raise ValueError('audit row count mismatch')
    counts=Counter(); OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.min_augmented_',dir=OUT.parent) as tmp:
        stage=Path(tmp); dest=stage/'candidate_train.jsonl'
        with dest.open('w',encoding='utf-8',newline='\n') as f:
            with (ROOT/source).open(encoding='utf-8') as inp:
                for line_number,line in enumerate(inp,1):
                    if line_number not in audit:continue
                    rec=json.loads(line); meta=audit[line_number]; proposal=drafts.get(line_number)
                    if rec.get('sample_id')!=meta['sample_id'] or meta['problems']:
                        raise ValueError('row identity or audit problem')
                    before=deepcopy(rec); before_tests=deepcopy(rec['reference']['hidden_tests'])
                    extras=[]
                    if proposal:
                        if proposal['sample_id']!=rec['sample_id']:raise ValueError('draft identity mismatch')
                        for p in proposal['additional_tests']:
                            x,y=p['args']; a,b=meta['a'],meta['b']; left,right=x+a,y+b
                            if p['expected']!=min(left,right):raise ValueError('test expected mismatch')
                            if p['branch']=='left' and not left<right:raise ValueError('left mismatch')
                            if p['branch']=='right' and not right<left:raise ValueError('right mismatch')
                            if p['branch']=='tie' and left!=right:raise ValueError('tie mismatch')
                            extras.append({'args':p['args'],'expected':p['expected']})
                    rec['reference']['hidden_tests']=before_tests+extras
                    # Verify only the intended test-list suffix changed.
                    recovered=deepcopy(rec); recovered['reference']['hidden_tests']=before_tests
                    if recovered!=before:raise ValueError('unexpected record mutation')
                    rec['quality_audit_overlay']={'source_path':source,'source_sha256':manifest['source_sha256'],
                        'source_line_1based':line_number,'source_hidden_test_count':len(before_tests),
                        'additional_test_count':len(extras),'additional_branch_types':meta['missing_branches'],
                        'status':'draft_rule_derived_not_executed_or_approved'}
                    f.write(json.dumps(rec,ensure_ascii=False)+'\n')
                    counts.update({'rows':1,'rows_with_added_tests':int(bool(extras)),'added_tests':len(extras)})
        if counts['rows']!=len(audit) or counts['rows_with_added_tests']!=len(drafts):raise ValueError('output count mismatch')
        result={'created_utc':datetime.now(timezone.utc).isoformat(),'source_path':source,'source_sha256':manifest['source_sha256'],
                'input_audit_manifest_sha256':sha(AUDIT/'manifest.json'),'script_sha256':sha(Path(__file__)),
                'output_candidate_sha256':sha(dest),'counts':dict(counts),
                'status':'draft_training_side_subset_not_executed_or_approved',
                'limits':['Only the 1,000 min-template rows are included, not the entire training dataset.',
                          'Added tests are computed from the task specification and are not independent reference data.',
                          'No candidate code was executed; no protected final test was accessed.',
                          'Source rights and train/test isolation remain unresolved.',
                          'Existing training and evaluation scripts do not automatically consume this draft.']}
        (stage/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps(result['counts']))


if __name__=='__main__':main()

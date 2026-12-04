#!/usr/bin/env python3
"""Independently audit candidate provenance, grouping and original annotation retention."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_function_process_candidates_v0_2 as build

ROOT = Path.cwd()
DEST = ROOT / 'data/processed/gradient_process_candidates/v0.2_human_feedback_review'
OUT = ROOT / 'outputs/data_audits/functional_atoms_v0_10_2/function_process_candidate_audit_v0_2'

def digest_obj(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()

def source_contents(kind, row):
    if kind == 'preference':
        return {':choose':[row['context'], row['response1'], row['response2'], row['overall_preference'], row['individual_preference']]}
    if kind == 'feedback':
        return {f':judge_response{n}':[row['context'], row['response'+str(n)], row.get('feedback'+str(n))]
                for n in (1,2) if isinstance(row.get('feedback'+str(n)), list) and any(build.nonempty(x) for x in row['feedback'+str(n)])}
    return {':change':[row['context'], row['original_response'], row['feedback'], row['edited_response'], row.get('change_summary')]}

def candidate_contents(row):
    inp, ref = row['input'], row['reference']
    if row['operation'] == 'choose':
        return [inp['context'], inp['candidates'][0]['text'], inp['candidates'][1]['text'],
                ref['overall_preference_source_score'], ref['individual_preference_original']]
    if row['operation'] == 'judge':
        return [inp['context'], inp['response'], ref['individual_feedback_original']]
    if row['operation'] == 'change':
        return [inp['context'], inp['original_response'], inp['individual_feedback_original'],
                ref['edited_response'], ref.get('change_summary_original')]
    raise ValueError('Unexpected operation')

def main():
    if OUT.exists():
        raise FileExistsError('Existing audit directory')
    manifest = json.loads((DEST/'manifest.json').read_text(encoding='utf8'))
    errors, counters = Counter(), Counter()
    for name, info in manifest['files'].items():
        if build.sha_file(DEST/name) != info['sha256']:
            errors['manifest_hash_mismatch:'+name] += 1
    expected = {}
    for kind in build.KINDS:
        for i, row in build.source_rows(kind):
            if build.is_valid(row, kind):
                continue
            prefix=f'helpsteer3:{kind}/train:{i}'
            for suffix, content in source_contents(kind, row).items():
                expected[prefix+suffix]=digest_obj(content)
    print('INDEXED_SOURCE_TARGETS',len(expected),flush=True)
    groups=defaultdict(set)
    input_key_groups=defaultdict(set)
    ids=set()
    for split in ('candidate_train','candidate_validation'):
        p=DEST/(split+'.jsonl.gz')
        with gzip.open(p,'rt',encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                sid=row['sample_id']
                if sid in ids: errors['duplicate_sample_id']+=1
                ids.add(sid)
                counters[split+'/'+row['operation']]+=1
                if row.get('candidate_split')!=split:errors['split_field_mismatch']+=1
                if row.get('quality',{}).get('ready_for_training') is not False:errors['unexpected_ready_flag']+=1
                if row.get('quality',{}).get('semantic_review')!='not_reviewed':errors['unexpected_review_flag']+=1
                if row.get('source',{}).get('revision')!=build.REVISION:errors['wrong_source_revision']+=1
                if row.get('source',{}).get('source_split')!='train':errors['wrong_source_split']+=1
                if expected.get(sid)!=digest_obj(candidate_contents(row)):errors['source_content_mismatch']+=1
                groups[row['context_group']].add(split)
                for key in build.context_keys(row['input']['context']):
                    input_key_groups[key].add((row['context_group'],split))
                if row['operation']=='choose':
                    score=row['reference']['overall_preference_source_score']
                    expected_label='Response 1' if score<0 else 'Response 2' if score>0 else None
                    if row['reference']['overall_preferred_source_label']!=expected_label:errors['preference_sign_mismatch']+=1
                    if score==0:counters[split+'/choose/tie']+=1
                    if row['review_flags']['opposing_nonzero_annotator_preferences']:counters[split+'/choose/votes_disagree']+=1
                    if [x['source_label'] for x in row['input']['candidates']]!=['Response 1','Response 2']:
                        errors['candidate_label_mismatch']+=1
                if row['quality']['exact_input_overlap_with_existing_project_train'] and split!='candidate_train':
                    errors['known_old_train_overlap_in_validation']+=1
        print('AUDITED',split,flush=True)
    errors['group_across_splits']+=sum(1 for splits in groups.values() if len(splits)>1)
    errors['context_key_across_groups_or_splits']+=sum(1 for pairs in input_key_groups.values() if len(pairs)>1)
    for key,value in counters.items():
        if key.count('/')==1 and manifest['record_counts'].get(key)!=value:
            errors['count_mismatch:'+key]+=1
    errors={k:v for k,v in sorted(errors.items()) if v}
    OUT.mkdir(parents=True)
    report={'status':'pass_structural_checks' if not errors else 'failed_structural_checks',
            'timestamp_utc':datetime.now(timezone.utc).isoformat(), 'errors':errors,
            'record_counts':dict(counters),
            'unique_context_groups_total':len(groups),
            'unique_context_groups_per_split':dict(Counter(next(iter(x)) for x in groups.values() if len(x)==1)),
            'manifest_sha256':build.sha_file(DEST/'manifest.json'),
            'source_comparison':'Exact content digest for source context, candidate responses, original annotations and edit targets for every record.',
            'limitations':['Checks do not establish annotation correctness, usefulness, representativeness, source rights, or paraphrase/translation contamination.',
                           'Source context grouping and selection functions are reused from the build; this is an independent pass over output, not a separate implementation of grouping.']}
    (OUT/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('AUDIT_FINISHED',json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""Trace reference selection and annotation multiplicity in the prior SFT capture.

Counts describe source structure only; no semantic correctness or annotator
agreement is inferred from the number of feedback entries.
"""
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
DATA = ROOT/'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review'
CAPTURE = ROOT/'outputs/experiments/research_reset_v0_1/overlapping_span_sft_scaled_v0_2'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
path=DATA/'candidate_train.jsonl.gz'
actual=sha(path)
if actual != manifest['files'][path.name]['sha256']:
    raise ValueError('source checksum mismatch')
plan_path=CAPTURE/'plan.json'
plan=json.loads(plan_path.read_text(encoding='utf8'))
views=[v for group in plan['groups'] for v in group['views']]
capture_ids={v['sample_id'] for v in views}
if len(capture_ids)!=len(views) or len(capture_ids)!=256:
    raise ValueError('unexpected capture sample count or duplicated ids')
counts=Counter()
errors=Counter()
found=set()
with gzip.open(path,'rt',encoding='utf8') as f:
    for line in f:
        row=json.loads(line)
        op=row['operation']
        sid=row['sample_id']
        subsets=['source_pool'] + (['captured_256'] if sid in capture_ids else [])
        if sid in capture_ids:
            if sid in found:
                raise ValueError('capture sample repeated in source')
            found.add(sid)
        target=row.get('target')
        flags=row.get('selection_flags') or {}
        source_reference=row.get('source_reference') or {}
        provenance=row.get('target_provenance') or {}
        attrs={'rows':True, 'target_available':isinstance(target,str) and bool(target.strip()),
               'scope_math_or_puzzle_cue':bool((row.get('scope_flags') or {}).get('math_or_puzzle_cue_anywhere_in_context')),
               'annotators_disagree_flag':flags.get('annotators_disagree') is True,
               'preference_signs_agree_flag':flags.get('preference_signs_agree') is True,
               'overall_tie_flag':flags.get('overall_tie') is True}
        if op=='judge':
            feedback=source_reference.get('individual_feedback_original')
            if not isinstance(feedback,list): raise ValueError('judge feedback absent')
            attrs['multiple_feedback_entries'] = sum(isinstance(x,str) and bool(x.strip()) for x in feedback)>1
            index=provenance.get('annotation_index')
            if type(index) is not int or not (0<=index<len(feedback)) or feedback[index]!=target:
                errors['judge_selected_feedback_mismatch']+=1
        elif op=='choose':
            feedback=source_reference.get('individual_preference_original')
            if not isinstance(feedback,list): raise ValueError('choose feedback absent')
            attrs['multiple_feedback_entries'] = sum(isinstance(x,dict) and isinstance(x.get('reasoning'),str) and bool(x['reasoning'].strip()) for x in feedback)>1
            index=provenance.get('annotation_index')
            if target is not None and (type(index) is not int or not (0<=index<len(feedback)) or feedback[index].get('reasoning')!=target):
                errors['choose_selected_feedback_mismatch']+=1
        elif op=='change':
            feedback=(row.get('input') or {}).get('individual_feedback_original')
            if not isinstance(feedback,list): raise ValueError('change feedback absent')
            attrs['multiple_feedback_entries'] = sum(isinstance(x,str) and bool(x.strip()) for x in feedback)>1
            if target!=source_reference.get('edited_response'):
                errors['change_selected_edit_mismatch']+=1
        elif op=='produce':
            candidates=(row.get('input') or {}).get('candidates') or []
            preferred=provenance.get('preferred_source_label')
            matching=[x.get('text') for x in candidates if x.get('source_label')==preferred]
            if target is not None and matching!=[target]:
                errors['produce_selected_response_mismatch']+=1
        else:
            raise ValueError('unexpected operation')
        for subset in subsets:
            for name, flag in attrs.items():
                if flag: counts[f'{subset}/{op}/{name}']+=1
            if subset=='captured_256':
                counts[f'{subset}/{op}/subtask/{row["subtask"]}']+=1
if found != capture_ids:
    raise ValueError('capture ids absent from source: '+str(len(capture_ids-found)))
print(json.dumps({'status':'structural_reference_lineage_only',
    'source_sha256':actual, 'capture_plan_sha256':sha(plan_path),
    'source_rows':sum(counts[f'source_pool/{op}/rows'] for op in ('produce','judge','choose','change')),
    'captured_rows':len(found), 'counts':dict(sorted(counts.items())), 'lineage_errors':dict(errors),
    'limitations':['Multiple feedback entries do not imply disagreement.',
        'Selected-annotation provenance equality does not imply semantic correctness or completeness.',
        'The prior capture and source pool are not independent test sets.',
        'Math or puzzle cue is an imperfect heuristic and not a correctness label.',
        'Operation, source subtask, formatting and content remain confounded.',
        'No held-out project test references were read.']}, ensure_ascii=False),flush=True)

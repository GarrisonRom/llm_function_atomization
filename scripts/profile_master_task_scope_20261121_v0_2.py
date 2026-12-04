#!/usr/bin/env python3
"""Describe source/task composition of four master candidate files.

The controlled function-family descriptions are review-routing hints, never
row-level semantic judgments. Validation is not used to construct training.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'outputs/data_audits/full_candidate_row_index_20261121_v0_2/manifest.json'
OUT = ROOT / 'outputs/data_audits/master_task_scope_profile_20261121_v0_2'
EXPECTED = ('master_v0.9.1', 'master_v0.10.1',
            'master_v0.9.1_candidate_validation', 'master_v0.10.1_candidate_validation')
RESERVE = 35 * 1024**3

HINTS = {
 'summarization_given_material': 'source_grounded_generation_candidate',
 'answer_from_given_passage': 'source_grounded_qa_auxiliary_candidate',
 'math_word_problem': 'mathematics_auxiliary_not_target_workplace_decision',
 'claim_evidence_relation': 'claim_relation_auxiliary_needs_reason_evidence_review',
 'nli_sentence_relation': 'short_nli_auxiliary_needs_reason_evidence_review',
 'adversarial_nli_relation': 'short_nli_auxiliary_needs_reason_evidence_review',
 'exact_quote_in_passage': 'exact_match_auxiliary_needs_reason_evidence_review',
 'response_hallucination_given_material': 'response_check_candidate_needs_evidence_review',
 'evidence_relation_with_evidence': 'scientific_evidence_check_candidate_needs_review',
 'itemized_response_check_anli': 'grouped_nli_needs_per_item_semantic_review',
 'itemized_response_check_scifact': 'grouped_scientific_claim_check_needs_review',
 'itemized_response_check_synthetic': 'synthetic_table_check_auxiliary_not_natural_work_process',
 'multiple_choice': 'exam_multiple_choice_auxiliary_not_workplace_decision',
 'source_scored_response_preference': 'response_preference_candidate_needs_multisolution_review',
 'source_human_ranked_response_preference': 'response_preference_candidate_needs_multisolution_review',
 'choose_exact_quote_in_passage': 'exact_match_choice_auxiliary',
 'choose_response_given_material': 'evidence_based_choice_candidate_needs_review',
 'multi_constraint_choice_or_abstain': 'synthetic_table_choice_auxiliary_not_natural_work_process',
 'code_edit_from_commit_description': 'real_code_change_candidate_needs_repo_rights_and_behavior_checks',
 'coedit_gec': 'text_edit_candidate_needs_meaning_preservation_review',
 'coedit_paraphrase': 'text_edit_candidate_needs_meaning_preservation_review',
 'coedit_simplification': 'text_edit_candidate_needs_meaning_preservation_review',
 'coedit_neutralize': 'text_edit_candidate_needs_meaning_preservation_review',
 'coedit_coherence': 'text_edit_candidate_needs_meaning_preservation_review',
 'coedit_clarity': 'text_edit_candidate_needs_meaning_preservation_review',
 'counterfactual_exact_year_edit': 'synthetic_exact_year_edit_auxiliary',
 'multilingual_exact_span_redaction': 'synthetic_exact_redaction_not_translation_or_general_edit',
 'executable_python_repair_synthetic': 'synthetic_simple_expression_code_auxiliary_not_real_code_maintenance',
}


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
 return h.hexdigest()


def atomic(path, obj):
 temp = path.with_name(path.name + '.tmp')
 temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 os.replace(temp, path)


def main():
 if OUT.exists(): raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free < RESERVE: raise RuntimeError('less than 35 GiB free')
 old = json.loads(INDEX.read_text(encoding='utf8'))
 sources = {x['pool']: x for x in old['sources'] if x['pool'] in EXPECTED}
 if set(sources) != set(EXPECTED): raise ValueError('missing candidate source in index')
 OUT.mkdir(parents=True)
 started = time.monotonic(); totals = Counter(); grouped = Counter(); langs = Counter(); licenses = Counter()
 state = {'status': 'verifying_sources', 'pools_completed': 0, 'rows_read': 0}
 atomic(OUT / 'status.json', state)
 try:
  for pool in EXPECTED:
   src = sources[pool]; path = ROOT / src['path']
   if sha(path) != src['sha256']: raise ValueError('source hash mismatch: ' + pool)
   count = 0
   with path.open(encoding='utf8') as f:
    for line in f:
     count += 1; row = json.loads(line)
     op = row.get('operation') or 'missing'; function = row.get('function_id') or 'missing'
     source = row.get('source') if isinstance(row.get('source'), dict) else {}
     dataset = source.get('dataset_id') or 'missing'; lang = row.get('language') or 'missing'
     license_claim = source.get('declared_license') or 'missing'
     grouped[(pool, op, function, dataset)] += 1
     langs[(pool, op, lang)] += 1
     licenses[(pool, dataset, str(license_claim))] += 1
     totals[(pool, op)] += 1
   if src.get('expected_rows') is not None and count != src['expected_rows']:
    raise ValueError('row count mismatch: ' + pool)
   expected_index_count = old['per_pool'][pool]['rows']
   if count != expected_index_count: raise ValueError('index row count mismatch: ' + pool)
   state.update(status='scanning', pools_completed=state['pools_completed']+1,
                rows_read=state['rows_read']+count, current_pool=pool,
                elapsed_seconds=round(time.monotonic()-started, 1))
   atomic(OUT / 'status.json', state); print('POOL_COMPLETE', pool, count, flush=True)
  scope = [{'pool': p, 'operation_as_recorded': op, 'function_id': fn,
            'source_dataset_as_recorded': ds, 'file_records': n,
            'scope_hint': HINTS.get(fn, 'not_classified_needs_review')}
           for (p, op, fn, ds), n in sorted(grouped.items())]
  for name, data in (
   ('task_scope.jsonl', scope),
   ('languages.jsonl', [{'pool':p,'operation_as_recorded':o,'language_as_recorded':l,'file_records':n}
                        for (p,o,l),n in sorted(langs.items())]),
   ('license_claims.jsonl', [{'pool':p,'source_dataset_as_recorded':d,'declared_license':lic,'file_records':n}
                             for (p,d,lic),n in sorted(licenses.items())])):
   (OUT / name).write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True)+'\n' for x in data), encoding='utf8')
  report = {'status':'master_task_scope_profile_complete_semantic_review_pending',
   'created_utc':datetime.now(timezone.utc).isoformat(), 'elapsed_seconds':round(time.monotonic()-started,1),
   'input_sources':[sources[x] for x in EXPECTED], 'rows':sum(totals.values()),
   'rows_by_pool_operation':[{'pool':p,'operation_as_recorded':o,'file_records':n} for (p,o),n in sorted(totals.items())],
   'unclassified_function_ids':sorted({x['function_id'] for x in scope if x['scope_hint']=='not_classified_needs_review'}),
   'files_sha256':{n:sha(OUT/n) for n in ('task_scope.jsonl','languages.jsonl','license_claims.jsonl')},
   'index_manifest_sha256':sha(INDEX),'script_sha256':sha(Path(__file__)),
   'limits':['File records are not distinct materials; versions and tasks can overlap.',
    'Family scope hints are routing heuristics, not per-record task or reference decisions.',
    'Recorded language and license fields may be wrong; they are not independent verification.',
    'Only four listed candidate files were scanned; holdouts, other candidate views and raw data are not included.',
    'No row was automatically accepted, repaired, or made part of an independent final test.']}
  atomic(OUT/'manifest.json',report);atomic(OUT/'status.json',report)
  print('COMPLETE',json.dumps({'rows':report['rows'],'unclassified':report['unclassified_function_ids']}),flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted', error_type=type(exc).__name__, error=str(exc)[:500]);atomic(OUT/'status.json',state);raise


if __name__ == '__main__': main()

#!/usr/bin/env python3
"""Independently check exact contracts for train/dev synthetic supplements.

No model, code execution, protected final-test input, or semantic approval.
Only the explicitly recognized contract types are assessed; all other rows are
counted as outside the audit. See docs/research/structured_supplement_audit_20261121.md.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import ast
import gzip
import hashlib
import json
import os
import re
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'outputs/data_audits/full_candidate_row_index_20261121_v0_2/manifest.json'
OUT = ROOT / 'outputs/data_audits/structured_supplement_contracts_20261121_v0_1'
POOLS = ('master_v0.10.1', 'master_v0.10.1_candidate_validation')
FUNCTIONS = {'multi_constraint_choice_or_abstain', 'itemized_response_check_synthetic',
             'multilingual_exact_span_redaction', 'executable_python_repair_synthetic'}
CLAIM = re.compile(r'^Candidate ([A-Z]+) has ([A-Za-z0-9_]+) equal to (-?\d+)\.$')
RESERVE = 35 * 1024**3


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda: f.read(4*1024*1024), b''): h.update(b)
 return h.hexdigest()


def atomic(path, obj):
 tmp = path.with_name(path.name + '.tmp')
 tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 os.replace(tmp, path)


def same(a, b):
 return type(a) is type(b) and a == b


def case_parts(inp):
 case = inp['case']; fields = case['fields']; limits = case['limits']; cs = case['candidates']
 if not isinstance(cs, list) or not cs: raise ValueError('empty_or_invalid_candidates')
 names = [c['id'] for c in cs]
 if any(not isinstance(x, str) or not x for x in names) or len(set(names)) != len(names):
  raise ValueError('invalid_or_duplicate_candidate_ids')
 field_names = [fields['cost'], fields['minimum'], fields['maximum']]
 if len(set(field_names)) != 3: raise ValueError('duplicate_fields')
 thresholds = [limits['maximum_cost'], limits['minimum_requirement'], limits['maximum_requirement']]
 if any(type(x) not in (int, float) for x in thresholds): raise ValueError('nonnumeric_threshold')
 for c in cs:
  for field in field_names:
   if field not in c or (c[field] is not None and type(c[field]) not in (int, float)):
    raise ValueError('missing_or_nonnumeric_candidate_field')
 return case, fields, limits, cs


def choice(row):
 inp, ref = row['input'], row['reference']; _, fields, lim, cs = case_parts(inp)
 flags=[]; statuses={}; observed_checks={}
 for c in cs:
  values=[c[fields['cost']], c[fields['minimum']], c[fields['maximum']]]
  bounds=[lim['maximum_cost'],lim['minimum_requirement'],lim['maximum_requirement']]
  tests=[None if v is None else (v >= b if j == 1 else v <= b) for j,(v,b) in enumerate(zip(values,bounds))]
  statuses[c['id']] = 'ineligible' if False in tests else ('unknown' if None in tests else 'eligible')
  observed_checks[c['id']] = dict(zip([fields['cost'],fields['minimum'],fields['maximum']],tests))
 assessments=ref['candidate_assessments']
 if not isinstance(assessments,list) or len(assessments)!=len(cs): flags.append('assessment_count_mismatch')
 else:
  byid={a.get('candidate_id'):a for a in assessments}
  if len(byid)!=len(cs) or set(byid)!=set(statuses): flags.append('assessment_id_mismatch')
  else:
   for c in cs:
    a=byid[c['id']]
    if a.get('status')!=statuses[c['id']]: flags.append('assessment_status_mismatch')
    checks=a.get('checks')
    if not isinstance(checks,list) or len(checks)!=3:
     flags.append('checks_count_mismatch');continue
    byfield={x.get('field'):x for x in checks}
    if len(byfield)!=3 or set(byfield)!=set(observed_checks[c['id']]):
     flags.append('check_field_mismatch');continue
    for field,op,bound in [(fields['cost'],'<=',lim['maximum_cost']),
                            (fields['minimum'],'>=',lim['minimum_requirement']),
                            (fields['maximum'],'<=',lim['maximum_requirement'])]:
     x=byfield[field]
     if not (same(x.get('observed'),c[field]) and x.get('operator')==op and
             same(x.get('limit'),bound) and same(x.get('passes'),observed_checks[c['id']][field])):
      flags.append('check_value_operator_or_result_mismatch')
 if 'unknown' in statuses.values(): decision, reason = None, 'insufficient_data'
 else:
  eligible=[c for c in cs if statuses[c['id']]=='eligible']
  if not eligible: decision, reason = None, 'no_eligible_candidate'
  else: decision,reason=min(eligible,key=lambda c:(c[fields['cost']],c['id']))['id'],'lowest_cost_eligible_then_id'
 if not same(ref.get('decision'),decision): flags.append('decision_mismatch')
 if not same(ref.get('abstain'),decision is None): flags.append('abstain_mismatch')
 if ref.get('reason')!=reason: flags.append('reason_code_mismatch')
 return flags, len(cs)


def judge(row):
 inp, ref=row['input'],row['reference']; _, _, _, candidates=case_parts(inp)
 flags=[]; c={x['id']:x for x in candidates}; claims=inp['candidate_response']; items=ref['items']
 if not isinstance(claims,list) or not isinstance(items,list): raise ValueError('invalid_claim_or_reference_list')
 byid={x['item_id']:x for x in items}
 if len(byid)!=len(items) or len(claims)!=len(items) or set(byid)!={x['item_id'] for x in claims}:
  return ['claim_reference_item_id_mismatch'],len(claims)
 for q in claims:
  m=CLAIM.fullmatch(q['text'])
  if not m: flags.append('unrecognized_claim_format');continue
  cid,field,value=m.group(1),m.group(2),int(m.group(3))
  if cid not in c or field not in c[cid]: flags.append('claim_unknown_candidate_or_field');continue
  observed=c[cid][field];item=byid[q['item_id']];e=item.get('evidence') or {}
  label='insufficient_information' if observed is None else ('supported' if observed==value else 'contradicted')
  if item.get('label')!=label:flags.append('item_label_mismatch')
  if e.get('candidate_id')!=cid or e.get('field')!=field or not same(e.get('observed'),observed):
   flags.append('item_evidence_mismatch')
 return flags,len(claims)


def redaction(row):
 inp,ref=row['input'],row['reference'];s=inp['original_text'];old=inp['old_text'];replacement=inp['replacement'];span=ref['original_span']
 if not all(isinstance(x,str) for x in (s,old,replacement)) or not old:raise ValueError('invalid_text_or_empty_old')
 flags=[];start,end=span['start_char'],span['end_char']
 if s.count(old)!=1:flags.append('source_match_not_unique')
 if type(start) is not int or type(end) is not int or not (0<=start<end<=len(s)):
  flags.append('span_out_of_bounds')
 elif s[start:end]!=old or span.get('text')!=old:flags.append('span_text_mismatch')
 elif ref.get('output_text')!=s[:start]+replacement+s[end:]:flags.append('outside_span_or_replacement_mismatch')
 return flags,1


def code_syntax(row):
 ref=row['reference'];code=ref['corrected_code'];name=ref['function_name'];flags=[]
 if not isinstance(code,str): raise ValueError('code_not_string')
 try: tree=ast.parse(code)
 except SyntaxError: return ['corrected_code_syntax_error'],1
 if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!=name:
  flags.append('not_one_named_function')
 return flags,1


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free<RESERVE:raise RuntimeError('less than 35 GiB free')
 base=json.loads(INDEX.read_text(encoding='utf8'));sources={x['pool']:x for x in base['sources'] if x['pool'] in POOLS}
 if set(sources)!=set(POOLS):raise ValueError('missing source pool')
 OUT.mkdir(parents=True);start=time.monotonic();stats=defaultdict(Counter);failures=Counter();checked_rows=0
 state={'status':'verifying_sources','rows_read':0,'target_rows_checked':0};atomic(OUT/'status.json',state)
 methods={'multi_constraint_choice_or_abstain':choice,'itemized_response_check_synthetic':judge,
          'multilingual_exact_span_redaction':redaction,'executable_python_repair_synthetic':code_syntax}
 try:
  with gzip.open(OUT/'leads.jsonl.gz','wt',encoding='utf8',newline='\n') as out:
   for pool in POOLS:
    src=sources[pool];p=ROOT/src['path']
    if sha(p)!=src['sha256']:raise ValueError('source checksum mismatch '+pool)
    with p.open(encoding='utf8') as f:
     for lineno,line in enumerate(f,1):
      row=json.loads(line);fn=row.get('function_id');stats[(pool,'_all')]['rows_read']+=1
      if fn not in FUNCTIONS:
       stats[(pool,'_all')]['outside_contract_scope']+=1;continue
      checked_rows+=1;st=stats[(pool,fn)];st['rows_checked']+=1
      try:flags,units=methods[fn](row)
      except (KeyError,TypeError,ValueError,IndexError) as exc:
       flags=['malformed_or_unsupported_record'];units=0
       detail={'error_type':type(exc).__name__,'error':str(exc)[:250]}
      else:detail={}
      st['subitems_examined']+=units
      if flags:
       st['rows_with_leads']+=1;failures.update(set(flags))
       out.write(json.dumps({'pool':pool,'source_path':src['path'],'source_line':lineno,
        'sample_id':row.get('sample_id'),'function_id':fn,'lead_kinds':sorted(set(flags)),**detail},ensure_ascii=False)+'\n')
      else:st['rows_without_detected_contract_lead']+=1
    if stats[(pool,'_all')]['rows_read']!=base['per_pool'][pool]['rows']:
     raise ValueError('row count mismatch '+pool)
    state.update(status='scanning',rows_read=sum(v['rows_read'] for (p,k),v in stats.items() if k=='_all'),
                 target_rows_checked=checked_rows,completed_pool=pool,elapsed_seconds=round(time.monotonic()-start,1))
    atomic(OUT/'status.json',state);print('POOL_COMPLETE',pool,flush=True)
  result={'status':'specified_structured_contract_checks_complete_not_semantic_approval',
   'created_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':round(time.monotonic()-start,1),
   'sources':[sources[x] for x in POOLS],'target_rows_checked':checked_rows,
   'counts':[{'pool':p,'function_id':fn,**dict(c)} for (p,fn),c in sorted(stats.items())],
   'lead_kinds_count_of_records':dict(failures),'leads_sha256':sha(OUT/'leads.jsonl.gz'),
   'index_manifest_sha256':sha(INDEX),'script_sha256':sha(Path(__file__)),
   'limitations':['Only listed train and development supplemental records and specified contracts were checked.',
    'Synthetic tables and exact redaction are auxiliary templates and do not establish real-world functional quality.',
    'Judge explanations are not semantically assessed by checking labels and evidence fields.',
    'Code audit parses syntax and function name only: it does not execute code or verify behavior, specification or tests.',
    'Null and ambiguity handling follow the task instruction; mismatches are leads, not adjudicated labels.',
    'No protected final-test records were read and no row was approved for training.']}
  atomic(OUT/'manifest.json',result);atomic(OUT/'status.json',result)
  print('COMPLETE',json.dumps({'checked':checked_rows,'lead_kinds':dict(failures)}),flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted',error_type=type(exc).__name__,error=str(exc)[:500]);atomic(OUT/'status.json',state);raise


if __name__=='__main__':main()

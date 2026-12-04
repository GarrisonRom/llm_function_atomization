#!/usr/bin/env python3
"""Scan indexed master train/dev records for bounded, function-specific leads.

These are mechanical checks and a lexical change heuristic. No result is a
semantic quality label, a cleaned split, or a correctness decision. Never reads
final-test inputs or references.
"""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip,hashlib,json,os,re,shutil,time,traceback,unicodedata
from pathlib import Path

ROOT=Path('/root/autodl-tmp/llm_function_atomization')
BASE=ROOT/'outputs/data_audits/full_candidate_row_index_20261121_v0_2'
OUT=ROOT/'outputs/data_audits/function_contract_leads_20261121_v0_1'
RESERVE=35*1024**3
OPS={'produce','judge','choose','change'}


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def atomic(p,obj):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8');os.replace(t,p)


def words(text):return set(re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold(),flags=re.UNICODE))


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if shutil.disk_usage(ROOT).free < RESERVE+1024**3:raise RuntimeError('insufficient disk reserve')
 index=json.loads((BASE/'manifest.json').read_text(encoding='utf8'))
 sources=[x for x in index['sources'] if x['pool'] in
  ('master_v0.9.1','master_v0.10.1','master_v0.9.1_candidate_validation','master_v0.10.1_candidate_validation')]
 if len(sources)!=4:raise ValueError('expected four master components')
 for src in sources:
  if sha(ROOT/src['path'])!=src['sha256']:raise ValueError('source hash mismatch: '+src['path'])
 OUT.mkdir(parents=True);count=Counter();per_pool=defaultdict(Counter);start=time.monotonic();progress=0
 state={'status':'scanning','rows':0}
 try:
  with gzip.open(OUT/'leads.jsonl.gz','wt',encoding='utf8',newline='\n') as out:
   for src in sources:
    pool=src['pool'];sub=per_pool[pool]
    with (ROOT/src['path']).open(encoding='utf8') as f:
     for line_no,line in enumerate(f,1):
      row=json.loads(line);sub['rows']+=1;count['rows']+=1
      op=row.get('operation');fid=row.get('function_id');inp=row.get('input');ref=row.get('reference')
      source=row.get('source') if isinstance(row.get('source'),dict) else {}
      if not isinstance(inp,dict) or not isinstance(ref,dict):
       raise ValueError('unexpected master schema at '+pool+':'+str(line_no))
      flags=[]
      if op not in OPS: flags.append({'kind':'operation_outside_four_labels','value':op})
      if '\ufffd' in json.dumps([inp,ref],ensure_ascii=False):flags.append({'kind':'unicode_replacement_character_present'})
      if source.get('dataset_id')=='coedit':
       sub['coedit_total']+=1
       combined=inp.get('instruction_and_text');target=ref.get('edited_text')
       if isinstance(combined,str) and isinstance(target,str) and ': ' in combined:
        original=combined.split(': ',1)[1]
        a,b=words(original),words(target)
        if len(a)>=4 and len(b)>=1 and len(original)<=10000 and len(target)<=10000:
         sub['coedit_lexical_eligible']+=1
         fraction=len(a & b)/len(a)
         if fraction<0.60:
          flags.append({'kind':'coedit_low_source_word_type_retention_lead',
                        'source_unique_word_types':len(a),'shared_unique_word_types':len(a&b),
                        'fraction':round(fraction,4),'threshold_strictly_less_than':0.60,
                        'note':'Low overlap can be a valid paraphrase or simplification.'})
        else:sub['coedit_lexical_not_eligible_length_or_tokens']+=1
       else:sub['coedit_original_or_target_not_extracted']+=1
      if fid=='evidence_relation_with_evidence':
       sentences=inp.get('sentences');evidence=ref.get('evidence_sets')
       if isinstance(sentences,list) and isinstance(evidence,list):
        sub['judge_evidence_id_eligible']+=1
        available={str(x.get('id')) for x in sentences if isinstance(x,dict) and x.get('id') is not None}
        cited=[str(x) for group in evidence if isinstance(group,list) for x in group]
        missing=sorted(set(cited)-available)
        if missing:flags.append({'kind':'judge_referenced_sentence_id_missing','ids':missing[:30]})
      if fid=='nli_sentence_relation':
       raw=ref.get('source_label');label=ref.get('label');mapping={0:'entailment',1:'neutral',2:'contradiction'}
       if isinstance(raw,int) and not isinstance(raw,bool) and isinstance(label,str):
        sub['judge_nli_mapping_eligible']+=1
        if mapping.get(raw)!=label:flags.append({'kind':'judge_nli_label_mapping_mismatch','source_label':raw,'label':label})
      candidates=inp.get('candidates');answer=ref.get('answer_id')
      if op=='choose' and isinstance(candidates,list) and answer is not None:
       ids=[str(c.get('id')) for c in candidates if isinstance(c,dict) and c.get('id') is not None]
       if ids:
        sub['choose_answer_id_eligible']+=1
        if str(answer) not in ids:flags.append({'kind':'choose_answer_id_not_in_candidates','answer_id':str(answer),'candidate_ids':ids[:30]})
      if fid=='counterfactual_exact_year_edit':
       original=inp.get('original_text');old=inp.get('requested_old');new=inp.get('requested_new');target=ref.get('edited_text')
       if all(isinstance(x,str) for x in (original,old,new,target)) and old:
        sub['change_exact_edit_eligible']+=1
        if old not in original:flags.append({'kind':'change_requested_old_absent'})
        if original.replace(old,new)!=target:flags.append({'kind':'change_reference_differs_from_exact_replacement'})
      if flags:
       out.write(json.dumps({'pool':pool,'source_path':src['path'],'source_sha256':src['sha256'],
         'source_line':line_no,'sample_id':row.get('sample_id'),'split':src['split'],
         'operation':op,'function_id':fid,'source_dataset':source.get('dataset_id'),
         'flags':flags,'semantic_status':'not_reviewed_by_rules'},ensure_ascii=False,separators=(',',':'))+'\n')
       sub['records_with_at_least_one_lead']+=1
       for flag in flags:sub['lead/'+flag['kind']]+=1
      if time.monotonic()-progress>20:
       if shutil.disk_usage(ROOT).free<RESERVE:raise RuntimeError('disk reserve below 35 GiB')
       state={'status':'scanning','rows':count['rows'],'pool':pool,'line':line_no,'elapsed_seconds':round(time.monotonic()-start,1)}
       atomic(OUT/'status.json',state);print('PROGRESS',json.dumps(state),flush=True);progress=time.monotonic()
    if src.get('expected_rows') is not None and sub['rows']!=src['expected_rows']:
     raise ValueError('row count mismatch '+pool)
  result={'status':'bounded_mechanical_function_checks_complete_semantic_review_pending',
    'created_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':round(time.monotonic()-start,1),
    'sources':sources,'rows_scanned':count['rows'],'per_pool':{k:dict(v) for k,v in per_pool.items()},
    'leads_sha256':sha(OUT/'leads.jsonl.gz'),'script_sha256':sha(Path(__file__)),
    'limitations':['Flags are review leads, not error labels or automatic sample exclusion.',
      'CoEdit word retention is directional set overlap and misses semantic errors; low overlap can be a valid rewrite.',
      'Evidence sentence IDs being present does not establish that evidence supports a claim.',
      'Answer ID validity does not establish a correct or unique answer.',
      'Exact year replacement checks only an intentionally narrow synthetic contract.',
      'Unassessed methods, task types, other sources, near duplicates, rights, privacy, and protected tests are outside this scan.']}
  atomic(OUT/'manifest.json',result);atomic(OUT/'status.json',result)
  print('COMPLETE',json.dumps({'rows':count['rows'],'per_pool':result['per_pool']}),flush=True)
 except BaseException as exc:
  state.update(status='failed_or_interrupted',error=str(exc),traceback=traceback.format_exc())
  atomic(OUT/'status.json',state);raise


if __name__=='__main__':main()

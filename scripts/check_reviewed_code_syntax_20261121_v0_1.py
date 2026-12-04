#!/usr/bin/env python3
"""Parse (do not execute) the two Python snippets in reviewed item 17."""
import ast
import hashlib
import json
import sys
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/data_audits/evidence_tradeoff_edits_direct_review_20261121_v0_1/selected_records.jsonl'
OUT=ROOT/'outputs/data_audits/reviewed_code_syntax_20261121_v0_1'
EXPECTED='86fd03340a084a26ec12fd237ddab6da834cbbdb73189957a822d63b4530788a'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 if sha(SOURCE)!=EXPECTED:raise ValueError('selected file checksum mismatch')
 records=[json.loads(x) for x in SOURCE.read_text(encoding='utf8').splitlines()]
 row=records[16]
 if row['group']!='change_code' or row['source_row_index_zero_based']!=1211:
  raise ValueError('unexpected selected record')
 results=[]
 for field in ('original_response','edited_response'):
  text=row['record'][field]
  if not text.startswith('```python\n') or not text.rstrip().endswith('```'):
   raise ValueError('unexpected code fence '+field)
  code=text[len('```python\n'):].rsplit('```',1)[0]
  try:
   ast.parse(code,mode='exec')
   results.append({'field':field,'syntax':'parse_pass','code_sha256':hashlib.sha256(code.encode('utf8')).hexdigest()})
  except SyntaxError as e:
   results.append({'field':field,'syntax':'parse_error','line':e.lineno,'code_sha256':hashlib.sha256(code.encode('utf8')).hexdigest()})
 if OUT.exists():raise FileExistsError(OUT)
 OUT.mkdir(parents=True)
 manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'selected_sha256':EXPECTED,
  'source_path':row['source_path'],'source_row_index_zero_based':1211,'item':17,
  'python_version':sys.version,'script_sha256':sha(Path(__file__)),'results':results,
  'status':'syntax_only_not_executed',
  'limitations':['ast.parse does not import or execute code; it does not validate SQLAlchemy or database behavior.',
                 'Order dependence, negative cases and other behavioral concerns remain unresolved.']}
 (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

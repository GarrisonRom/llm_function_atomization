#!/usr/bin/env python3
"""Inspect pinned source-card license headers for the existing 50 families.

This is a metadata screen. Header matches do not clear underlying material,
redistribution, privacy, model terms, or train/test isolation.
"""
import collections
import hashlib
import json
import re
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/data_audits/raw_source_links_20261121_v0_1/families.jsonl'
EXPECTED='6516226ee6ec85f89639365f713153e598d12d76e396571c59a4cbaeccaa0ee2'
OUT=ROOT/'outputs/data_audits/all_source_license_metadata_screen_20261121_v0_1'
SPDX=re.compile(r'(?<![a-z0-9])(?:cc-by-nc-sa|cc-by-nc|cc-by-sa|cc-by|apache|lgpl|agpl|gpl|bsd|cc0)[- ](?:\d(?:\.\d+)?(?:-clause)?|3-clause|2-clause)|(?<![a-z0-9])mit(?![a-z0-9])',re.I)


def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()


def tokens(text):
 text=(text or '').lower().replace('_','-')
 text=re.sub(r'\bcc\s+by\b','cc-by',text)
 text=re.sub(r'\b(cc-by(?:-nc|-sa|-nc-sa)?)\s+(\d)',r'\1-\2',text)
 text=re.sub(r'\bapache\s+(\d)',r'apache-\1',text)
 return sorted({re.sub(r' +','-',m.group(0)) for m in SPDX.finditer(text)})


def yaml_license(text):
 lines=text.splitlines()
 if not lines or lines[0].strip()!='---':return []
 result=[]
 for i in range(1,len(lines)):
  if lines[i].strip()=='---':break
  m=re.match(r'^license\s*:\s*(.*)$',lines[i],re.I)
  if not m:continue
  value=m.group(1).strip()
  pieces=[{'line_one_based':i+1,'text':lines[i]}]
  if not value:
   j=i+1
   while j<len(lines):
    if lines[j].strip()=='---' or re.match(r'^[A-Za-z_][\w-]*\s*:',lines[j]):break
    if re.match(r'^\s*-\s*\S',lines[j]):pieces.append({'line_one_based':j+1,'text':lines[j]})
    j+=1
  result.extend(pieces)
 return result


def main():
 if sha(SOURCE)!=EXPECTED:raise ValueError('source linkage index changed')
 rows=[json.loads(x) for x in SOURCE.read_text(encoding='utf8').splitlines()]
 if len(rows)!=50:raise ValueError('unexpected source family count')
 if OUT.exists():raise FileExistsError(OUT)
 checked=[]
 for row in rows:
  family=row['raw_family']; cards=[]; observed=set()
  for c in row['cards']:
   relative=Path(c['path']);p=(ROOT/relative).resolve()
   if relative.is_absolute() or ROOT not in p.parents:raise ValueError('unsafe card path')
   if not p.is_file():
    cards.append({'path':c['path'],'expected_sha256':c['sha256'],'status':'missing_on_this_host'})
    continue
   actual=sha(p)
   if actual!=c['sha256']:raise ValueError('card changed: '+c['path'])
   text=p.read_text(encoding='utf8');header=yaml_license(text)
   card_tokens=tokens(' '.join(x['text'] for x in header));observed.update(card_tokens)
   cards.append({'path':c['path'],'sha256':actual,
                 'status':'verified_card_bytes_with_header' if header else 'verified_card_bytes_no_parseable_license_header',
                 'license_header_lines':header,'recognized_header_tokens':card_tokens})
  config=set()
  for claim in row['config_claims']:config.update(tokens(claim.get('declared_license') or ''))
  if observed and config:
   comparison='token_sets_differ_review_manually' if config!=observed else 'recognized_tokens_agree_not_clearance'
  elif observed:comparison='header_found_config_missing_or_unrecognized'
  elif config:comparison='config_claim_no_recognized_header'
  else:comparison='no_recognized_license_token'
  checked.append({'raw_family':family,'linked_sources':row['linked_sources'],
    'cards':cards,'config_claims':row['config_claims'],
    'recognized_header_tokens':sorted(observed),'recognized_config_tokens':sorted(config),
    'metadata_comparison':comparison,'rights_privacy_and_use_decision':'pending',
    'training_or_final_test_approved':False})
 OUT.mkdir(parents=True)
 p=OUT/'families.jsonl';p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in checked),encoding='utf8')
 counts=collections.Counter(x['metadata_comparison'] for x in checked)
 file_counts=collections.Counter(c['status'] for x in checked for c in x['cards'])
 result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'license_metadata_screen_not_rights_clearance',
  'family_count':len(checked),'comparison_counts':dict(counts),'card_file_status_counts':dict(file_counts),
  'source_index_sha256':EXPECTED,'families_sha256':sha(p),'script_sha256':sha(Path(__file__)),
  'limitations':['Only the YAML license field in verified data-card bytes is parsed; license prose and embedded sources may be missed.',
   'Token detection is a narrow heuristic; differences and matches are leads, not legal interpretations.',
   'No header is not evidence of an absent license, and a root code license may not license data.',
   'Files/families may overlap. Model terms, original content, privacy, redistribution and split independence remain unresolved.',
   'Nothing is approved for training or final testing by this screen.']}
 (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

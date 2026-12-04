#!/usr/bin/env python3
"""Link raw folder families to source evidence, without legal clearance."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_audits/raw_source_processing_register_20261121_v0_1'
OUT = ROOT / 'outputs/data_audits/raw_source_links_20261121_v0_1'

# Entries refer to source identity and file role, never an approval to reuse.
LINKS = {
 'cnn_dailymail_1_0_subset_v0_7': {
  'sources': ['abisee/cnn_dailymail'], 'evidence': ['data/raw/cnn_dailymail_1_0_subset_v0_7/SOURCE.json'],
  'scope': 'Pinned 1.0.0 subset; one train shard plus validation and test. Related to cnn_dailymail_1_0; avoid double counting.'},
 'multiwoz22_quarantine_20261120_v0_1': {
  'sources': ['budzianowski/multiwoz'], 'evidence': ['data/raw/multiwoz22_quarantine_20261120_v0_1/manifest.json'],
  'scope': 'MultiWOZ 2.2 upstream test files plus databases; one file was partial. Quarantine and protect test.'},
 'multiwoz22_quarantine_20261121_v0_2_recovered': {
  'sources': ['budzianowski/multiwoz'], 'evidence': ['data/raw/multiwoz22_quarantine_20261121_v0_2_recovered/manifest.json'],
  'scope': 'Recovered MultiWOZ 2.2 upstream test files; one duplicates earlier folder. Quarantine and protect test.'},
 'process_source_quarantine_20261120_v0_1': {
  'sources': ['rungalileo/ragbench'], 'evidence': ['data/raw/process_source_recovered_20261120_v0_1/manifest.json'],
  'scope': 'CUAD train file appears as origin in recovered manifest. Source component rights pending.'},
 'process_source_quarantine_20261120_v0_2': {
  'sources': ['rungalileo/ragbench', 'SWE-bench/SWE-bench_Verified'],
  'evidence': ['data/raw/process_source_quarantine_20261120_v0_2/manifest.json'],
  'scope': 'Contains cards and partial files; manifest also records unsuccessful FinanceBench requests, not a downloaded data source.'},
 'process_source_recovered_20261120_v0_1': {
  'sources': ['rungalileo/ragbench'], 'evidence': ['data/raw/process_source_recovered_20261120_v0_1/manifest.json'],
  'scope': 'RAGBench CUAD train and emanual train/validation/test; recovered files may duplicate earlier attempts.'},
 'swe_bench_verified_quarantine_20261120_v0_3': {
  'sources': ['SWE-bench/SWE-bench_Verified'], 'evidence': ['data/raw/swe_bench_verified_quarantine_20261120_v0_3/manifest.json'],
  'scope': 'Recovered upstream test file; protect test and resolve dataset plus repository-level rights.'},
 'swe_calibration_seaborn_3187_base_20261120_v0_1': {
  'sources': ['mwaskom/seaborn'], 'evidence': ['data/raw/swe_calibration_seaborn_3187_base_20261120_v0_1/manifest.json'],
  'scope': 'Pinned base source files for one calibration item; not an independent dataset; issue and compilation rights pending.'},
 'wikiedits_multigec_quarantine_20261120_v0_1': {
  'sources': ['lang-uk/WikiEdits-MultiGEC'], 'evidence': ['data/raw/wikiedits_multigec_quarantine_20261120_v0_1/manifest.json'],
  'scope': 'Card, metadata, annotations and partial dataset. Wikipedia constituent rights pending.'},
 'wikiedits_multigec_quarantine_20261120_v0_2_ranges': {
  'sources': ['lang-uk/WikiEdits-MultiGEC'], 'evidence': ['data/raw/wikiedits_multigec_quarantine_20261120_v0_3_recovered/manifest.json'],
  'scope': 'Incomplete parts recorded as prior attempts in recovered manifest; not complete datasets.'},
 'wikiedits_multigec_quarantine_20261120_v0_3_recovered': {
  'sources': ['lang-uk/WikiEdits-MultiGEC'], 'evidence': ['data/raw/wikiedits_multigec_quarantine_20261120_v0_3_recovered/manifest.json'],
  'scope': 'Recovered dataset file; metadata and card in earlier folder, constituent rights pending.'},
}


def sha(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
   h.update(part)
 return h.hexdigest()


def evidence(path):
 p = ROOT / path
 if not p.is_file() or p.is_symlink():
  raise FileNotFoundError(path)
 return {'path': path, 'sha256': sha(p), 'bytes': p.stat().st_size}


def card_snippets(path):
 p = ROOT / path
 if not p.is_file() or p.is_symlink() or p.stat().st_size > 2 * 1024 * 1024:
  return []
 try:
  content = p.read_text(encoding='utf8')
 except UnicodeError:
  return []
 # Searchable leads, not a judgment that the excerpt governs all records.
 result = []
 for number, line in enumerate(content.splitlines(), 1):
  if re.search(r'license|licence|copyright|non.?commercial|share.?alike|attribution', line, re.I):
   result.append({'line': number, 'text': line[:600]})
 return result[:40]


def main():
 if OUT.exists():
  raise FileExistsError(OUT)
 manifest = json.loads((BASE / 'manifest.json').read_text(encoding='utf8'))
 family_path = BASE / 'families.jsonl'
 if sha(family_path) != manifest['families_sha256']:
  raise ValueError('family inventory digest mismatch')
 rows = [json.loads(s) for s in family_path.read_text(encoding='utf8').splitlines() if s]
 missing = {r['raw_family'] for r in rows if not r['exact_id_config_claims']}
 if missing != set(LINKS):
  raise ValueError('manual source links do not exactly cover previously unmatched families')
 output = []
 for row in rows:
  family = row['raw_family']
  config = row['exact_id_config_claims']
  linked = LINKS.get(family)
  cards = []
  for card in row['source_cards']:
   p = card['path']
   actual = evidence(p)
   if actual['sha256'] != card['sha256']:
    raise ValueError('card changed: ' + p)
   cards.append({**actual, 'license_keyword_snippets': card_snippets(p)})
  output.append({
   'raw_family': family, 'inventory_file_count': row['snapshot_files'],
   'link_kind': 'exact_config_id' if config else 'manual_manifest_or_source_evidence',
   'config_claims': config, 'linked_sources': linked['sources'] if linked else [c.get('repo') or c.get('card_url') for c in config],
   'link_evidence': [evidence(p) for p in linked['evidence']] if linked else [],
   'scope_notes': linked['scope'] if linked else 'See pinned config and source files; split and constituent rights need separate review.',
   'cards': cards, 'source_rights_decision': 'pending', 'semantics_decision': 'pending',
   'usable_for_training_by_this_link': False, 'usable_as_final_test_by_this_link': False,
  })
 OUT.mkdir(parents=True)
 out = OUT / 'families.jsonl'
 out.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in output), encoding='utf8')
 counts = Counter(x['link_kind'] for x in output)
 result = {
  'status': 'source_identity_links_created_rights_and_semantics_pending',
  'created_utc': datetime.now(timezone.utc).isoformat(), 'folder_families': len(output),
  'link_kinds': dict(counts), 'families_with_card': sum(bool(r['cards']) for r in output),
  'source_register_manifest_sha256': sha(BASE / 'manifest.json'), 'source_register_families_sha256': sha(family_path),
  'families_sha256': sha(out), 'script_sha256': sha(Path(__file__)),
  'limits': ['Family source linkage does not determine licensing or permission.',
   'Config claims and keyword excerpts require full context; absence of a match is not absence of terms.',
   'Folders, attempts and splits can duplicate one another and are not independent datasets.',
   'No protected test records, complete source rights, privacy or semantic reference were reviewed.']}
 (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'families': len(output), 'links': dict(counts)}))


if __name__ == '__main__':
 main()

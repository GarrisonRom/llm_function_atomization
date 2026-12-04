#!/usr/bin/env python3
"""Build a conservative, exact-key quarantine overlay from existing leads.

The overlay does not read protected answer text, modify sources, or replace any
older quarantine rules. It is effective only where a builder consumes it.
"""
import collections
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AYA_LEADS = ROOT / 'outputs/data_audits/protected_prompts_vs_raw_20261121_v0_1/protected_raw_match_leads.jsonl.gz'
ULTRA_LEADS = ROOT / 'outputs/data_audits/natural_holdout_20261120/frozen_candidate_indices_v0_2/direct_sft_overlap_leads.jsonl'
AYA_RAW = ROOT / 'data/raw/aya_dataset/data/train-00000-of-00001.parquet'
OUTPUT = ROOT / 'outputs/data_audits/known_prompt_overlap_quarantine_20261121_v0_1'
EXPECTED = {
    str(AYA_LEADS.relative_to(ROOT)): 'a802205c1a236666ddf69e29ce1c41eaa18c2c96ec4085a1af64fce7f2345ddf',
    str(ULTRA_LEADS.relative_to(ROOT)): '5803024d7c7c318a5af65b11eee5b19a85bbc5208840875fec8419e5c658ca1d',
    str(AYA_RAW.relative_to(ROOT)): '51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    for relative, digest in EXPECTED.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('missing or changed input: ' + relative)
    with gzip.open(AYA_LEADS, 'rt', encoding='utf8') as f:
        aya = [json.loads(x) for x in f]
    with ULTRA_LEADS.open(encoding='utf8') as f:
        ultra = [json.loads(x) for x in f]
    if len(aya) != 5 or len(ultra) != 4:
        raise ValueError('unexpected source lead count')
    entries = []
    for row in aya:
        if row['raw_source_path'] != AYA_RAW.relative_to(ROOT).as_posix() or row['raw_scope'] != 'source_train_review_only':
            raise ValueError('unexpected Aya source or scope')
        common = {'reason': 'exact_normalized_short_single_field_lead',
                  'is_confirmed_duplicate_or_leakage': False,
                  'paired_protected_sample_id': row['protected_sample_id']}
        entries.append({'key_kind': 'sample_id', 'sample_id': row['protected_sample_id'],
                        'partition_role': 'protected_candidate', **common})
        entries.append({'key_kind': 'raw_file_hash_and_row', 'source_path': row['raw_source_path'],
                        'source_sha256': EXPECTED[str(AYA_RAW.relative_to(ROOT))],
                        'row_index_zero_based': row['raw_row_index_zero_based'],
                        'partition_role': 'raw_training_source_row', **common})
    for row in ultra:
        if not row.get('saved_traces'):
            raise ValueError('missing UltraChat trace')
        common = {'reason': '40_character_normalized_substring_anchor_lead',
                  'is_confirmed_duplicate_or_leakage': False,
                  'paired_protected_sample_id': row['sample_id']}
        entries.append({'key_kind': 'sample_id', 'sample_id': row['sample_id'],
                        'partition_role': 'protected_candidate', **common})
        seen_history = set()
        for trace in row['saved_traces']:
            key = (trace['history_sample_id'], trace['history_split'])
            if key not in seen_history:
                seen_history.add(key)
                entries.append({'key_kind': 'sample_id', 'sample_id': key[0],
                                'partition_role': key[1], **common})
    keys = [(x['key_kind'], x.get('sample_id'), x.get('source_sha256'), x.get('row_index_zero_based')) for x in entries]
    if len(entries) != 18 or len(set(keys)) != 18:
        raise ValueError('unexpected count or duplicate key')
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    OUTPUT.mkdir(parents=True)
    data = OUTPUT / 'quarantine_keys.jsonl'
    data.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in entries),encoding='utf8')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
      'status': 'conservative_overlay_not_applied_to_existing_builds',
      'counts_by_partition_role': dict(collections.Counter(x['partition_role'] for x in entries)),
      'input_sha256': EXPECTED, 'quarantine_keys_sha256': sha(data),
      'script_sha256': sha(Path(__file__)),
      'limits': ['All matches are review leads; neither is established leakage.',
                 'Each exact key identifies only one view or raw row; derived data and other identifiers may not match.',
                 'The UltraChat traces retain history sample IDs but do not infer raw file row numbers.',
                 'All earlier quarantine rules continue to apply and must be loaded separately.',
                 'No source or historical builder changed; an unused overlay enforces nothing.',
                 'Prompt exposure, paraphrases, translations, other fields and pretraining are outside this overlay.',
                 'No final test is approved.']}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'entries':len(entries),'counts':manifest['counts_by_partition_role'],
                      'quarantine_keys_sha256':manifest['quarantine_keys_sha256']},ensure_ascii=False))


if __name__ == '__main__':
    main()

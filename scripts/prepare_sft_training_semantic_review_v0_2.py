#!/usr/bin/env python3
"""Freeze a stratified review queue for the actual v0.6 exploratory SFT set.

Selection sees only source metadata and IDs; it does not inspect reference
quality. The result is not an approved training dataset or a human audit.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'tmp/semantic_audit_remote_inputs_20261120/data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz'
SOURCE_MANIFEST = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/manifest.json'
DEST = ROOT / 'outputs/data_audits/sft_training_semantic_review_20261120_v0_2'
SEED = 'sft-v06-semantic-audit-20261120-v2'
OPERATIONS = ('produce', 'judge', 'choose', 'change')
DOMAINS = ('general', 'multilingual')
PER_STRATUM = 25


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rank(row):
    return hashlib.sha256((SEED + '|' + row['sample_id']).encode()).hexdigest()


def main():
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding='utf8'))
    expected = manifest['selection']['candidate_train']['sha256']
    if sha(INPUT) != expected:
        raise ValueError('training file digest differs from source manifest')
    by = defaultdict(list)
    ids = set()
    with gzip.open(INPUT, 'rt', encoding='utf8') as f:
        for line in f:
            row = json.loads(line)
            sid = row['sample_id']
            if sid in ids:
                raise ValueError('duplicate sample ID: ' + sid)
            ids.add(sid)
            key = (row['operation'], row['source_domain'])
            if key[0] not in OPERATIONS or key[1] not in DOMAINS:
                raise ValueError('unknown stratum: ' + str(key))
            if not row.get('prompt') or not row.get('target') or not row.get('context_group'):
                raise ValueError('missing prompt, target or context group: ' + sid)
            by[key].append(row)
    if len(ids) != manifest['selection']['candidate_train']['rows']:
        raise ValueError('row count differs from source manifest')
    selected = []
    seen_groups = set()
    rejects = Counter()
    for op in OPERATIONS:
        for domain in DOMAINS:
            key = (op, domain)
            taken = 0
            for row in sorted(by[key], key=lambda r: (rank(r), r['sample_id'])):
                if row['context_group'] in seen_groups:
                    rejects['duplicate_context_group'] += 1
                    continue
                seen_groups.add(row['context_group'])
                taken += 1
                selected.append({
                    'sample_id': row['sample_id'], 'selection_rank_within_stratum': taken,
                    'stratum': {'operation_as_used': op, 'source_domain_as_declared': domain,
                                'source_language_as_declared': row.get('source_language_field')},
                    'context_group': row['context_group'], 'source': row.get('source'),
                    'target_provenance': row.get('target_provenance'),
                    'prompt': row['prompt'], 'target': row['target'],
                    'review_status': 'not_reviewed', 'reviewer': None,
                    'operation_fit': None, 'reference_completion': None,
                    'evidence_support': None, 'reasoning_or_tradeoffs': None,
                    'edit_preservation': None, 'uncertainty_and_abstention': None,
                    'input_evidence_quotes': [], 'reference_evidence_quotes': [],
                    'language_competence': None, 'external_fact_check': 'not_done',
                    'notes': None,
                })
                if taken == PER_STRATUM:
                    break
            if taken != PER_STRATUM:
                raise ValueError('insufficient independent groups in stratum ' + str(key))
    DEST.mkdir(parents=True, exist_ok=False)
    with (DEST / 'review_queue.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    summary = {
        'status': 'stratified_queue_not_reviewed',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_file_sha256': expected, 'source_manifest_sha256': sha(SOURCE_MANIFEST),
        'script_sha256': sha(Path(__file__).resolve()), 'seed': SEED,
        'population_records': len(ids), 'selected_records': len(selected),
        'population_by_stratum': {f'{k[0]}/{k[1]}': len(v) for k, v in sorted(by.items())},
        'selected_by_stratum': {f'{op}/{domain}': PER_STRATUM for op in OPERATIONS for domain in DOMAINS},
        'declared_languages_selected': dict(Counter(x['stratum']['source_language_as_declared'] for x in selected)),
        'skips': dict(rejects), 'queue_sha256': sha(DEST / 'review_queue.jsonl'),
        'limitations': [
            'The eight strata are sampled equally; the result is not a proportionate population sample.',
            'The source operation, source domain and language fields may be wrong or ambiguous.',
            'All selected records await review; a queue is not an audit result.',
            'Group equality does not rule out paraphrases or shared upstream materials.',
            'No one source can by itself establish generalization across tasks or data sources.',
        ],
    }
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('TRAINING_REVIEW_QUEUE_CREATED', len(selected), flush=True)


if __name__ == '__main__':
    main()

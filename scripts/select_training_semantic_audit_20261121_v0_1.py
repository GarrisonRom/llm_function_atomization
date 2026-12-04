#!/usr/bin/env python3
"""Select previously unreviewed v0.6 SFT examples for a direct AI audit.

The input is a copy of the *historical training* file, not protected test
material. Selection uses only IDs, declared operation and declared language;
it does not assess quality. Existing reviewed sample IDs are excluded.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tmp/semantic_audit_remote_inputs_20261120/data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz'
SOURCE_MANIFEST = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/manifest.json'
AUDITS = ROOT / 'outputs/data_audits'
DEST = AUDITS / 'sft_training_extended_direct_ai_review_20261121_v0_1'
SEED = 'v06-direct-quality-audit-20261121-v1'
OPS = ('judge', 'choose', 'change')
LANGS = ('english', 'chinese')
PER_STRATUM = 5


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding='utf8'))
    if sha(SOURCE) != manifest['selection']['candidate_train']['sha256']:
        raise ValueError('historical training source checksum mismatch')
    previous = sorted(AUDITS.glob('sft_training_assistant_review_20261120_v0_*/reviews.jsonl'))
    seen_ids = {r['sample_id'] for p in previous for r in records(p) if r.get('sample_id')}
    data = []
    with gzip.open(SOURCE, 'rt', encoding='utf8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    if len(data) != manifest['selection']['candidate_train']['rows']:
        raise ValueError('historical training row count mismatch')
    if len({r['sample_id'] for r in data}) != len(data):
        raise ValueError('duplicate sample IDs')
    by = defaultdict(list)
    for row in data:
        op, lang = row['operation'], row.get('source_language_field')
        if row['sample_id'] not in seen_ids and op in OPS and lang in LANGS:
            by[op, lang].append(row)
    selected = []
    groups = set()
    available = {f'{op}/{lang}': len(by[op, lang]) for op in OPS for lang in LANGS}
    for op in OPS:
        for lang in LANGS:
            candidates = sorted(by[op, lang], key=lambda r: (
                hashlib.sha256((SEED + '|' + r['sample_id']).encode()).hexdigest(), r['sample_id']))
            chosen = []
            for row in candidates:
                if row['context_group'] in groups:
                    continue
                groups.add(row['context_group'])
                chosen.append(row)
                if len(chosen) == PER_STRATUM:
                    break
            if len(chosen) != PER_STRATUM:
                raise ValueError('insufficient unseen candidates for ' + op + '/' + lang)
            selected.extend(chosen)
    DEST.mkdir(parents=True, exist_ok=False)
    out = DEST / 'selected_historical_training_records.jsonl'
    out.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in selected),
                   encoding='utf8', newline='\n')
    result = {
        'status': 'selected_for_direct_ai_review_not_yet_reviewed',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'population': 'historical v0.6 SFT candidate_train; not new or independent test data',
        'seed': SEED, 'available_unreviewed_by_declared_stratum': available,
        'selected_by_declared_stratum': dict(Counter(r['operation'] + '/' + r['source_language_field'] for r in selected)),
        'selected_records': len(selected), 'source_sha256': sha(SOURCE),
        'source_manifest_sha256': sha(SOURCE_MANIFEST), 'selected_sha256': sha(out),
        'previous_review_files_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in previous},
        'script_sha256': sha(Path(__file__)),
        'limitations': ['Stratified selection is not a proportionate population sample.',
                        'Labels are source declarations, not verified operation or language.',
                        'Groups are historical training data and must not be called an independent test.',
                        'No semantic or rights conclusion follows from selection alone.'],
    }
    (DEST / 'selection_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'selected': len(selected), 'strata': result['selected_by_declared_stratum'], 'available': available}, ensure_ascii=False))


if __name__ == '__main__':
    main()

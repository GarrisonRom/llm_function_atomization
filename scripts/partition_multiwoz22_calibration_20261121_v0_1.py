#!/usr/bin/env python3
"""Reserve MultiWOZ dialogue groups before inspecting calibration content.

This produces unreviewed source materials, not test tasks or gold answers.
Only the dialogue_id field is used for assignment. Parsing JSON necessarily
loads all source records; protected text is not inspected or exported here.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tmp/multiwoz_local_ranges_20261120_v0_2'
DEST = ROOT / 'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')
FILES = {
    'dialogues_001.json': (11781808, 'd6f43876cf130fdb2dfa8f96bc056b0995354137f02122e004925d01264ed386', 'fd420005cc9dc259892f541b001d9d48608bd38d'),
    'dialogues_002.json': (10771758, '89af95d8f596a448e733d59b31be78f1dd1632eddd99d5cb298a3fcb1ac9d185', '8ce97bc17acc3d1105d92d8d936520b8c93892ba'),
}
SEED = 'multiwoz22-dialogue-partition-20261121-v1'
REVIEW_SEED = 'multiwoz22-calibration-review-order-20261121-v1'


def digest(path):
    size = path.stat().st_size
    sha = hashlib.sha256()
    blob = hashlib.sha1(('blob ' + str(size) + '\0').encode('ascii'))
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(block)
            blob.update(block)
    return size, sha.hexdigest(), blob.hexdigest()


def score(seed, value):
    return hashlib.sha256((seed + '|' + value).encode('utf8')).hexdigest()


def write_gz(path, records):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding='utf8', newline='\n') as out:
                for record in records:
                    out.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('partition destination or staging folder exists')
    documents, indices = {}, []
    for name, expected in FILES.items():
        path = SOURCE / name
        if digest(path) != expected:
            raise ValueError('source checksum mismatch: ' + name)
        records = json.loads(path.read_text(encoding='utf8'))
        if not isinstance(records, list):
            raise TypeError('source root must be a list: ' + name)
        documents[name] = records
        for offset, record in enumerate(records):
            dialogue_id = record.get('dialogue_id')
            if not isinstance(dialogue_id, str) or not dialogue_id:
                raise ValueError('missing dialogue_id: ' + name + ':' + str(offset))
            # Compare the 256-bit integer exactly: no floating point threshold.
            part = 'calibration' if int(score(SEED, dialogue_id), 16) * 5 < 2**256 else 'protected_candidate'
            indices.append({'dialogue_id': dialogue_id, 'source_file': name,
                            'source_array_index_0based': offset, 'partition': part})
    if len({r['dialogue_id'] for r in indices}) != len(indices):
        raise ValueError('repeated dialogue_id: group unification requires inspection')
    calibration = [r for r in indices if r['partition'] == 'calibration']
    protected = [r for r in indices if r['partition'] == 'protected_candidate']
    if {r['dialogue_id'] for r in calibration} & {r['dialogue_id'] for r in protected}:
        raise ValueError('dialogue group overlap')
    order = sorted(calibration, key=lambda r: (score(REVIEW_SEED, r['dialogue_id']), r['dialogue_id']))
    STAGE.mkdir(parents=True, exist_ok=False)
    write_gz(STAGE / 'calibration_index.jsonl.gz', calibration)
    write_gz(STAGE / 'protected_index.jsonl.gz', protected)
    write_gz(STAGE / 'calibration_review_order.jsonl.gz', order)
    # Only calibration records are accessed after the partition above is fixed.
    write_gz(STAGE / 'calibration_source_dialogues.jsonl.gz',
             ({'source_index': r, 'source_dialogue': documents[r['source_file']][r['source_array_index_0based']]}
              for r in order))
    outputs = {p.name: digest(p)[1] for p in STAGE.glob('*.gz')}
    manifest = {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'partitioned_unreviewed_not_an_independent_test',
        'source_repository': 'https://github.com/budzianowski/multiwoz',
        'source_revision': 'fe0c8e65cfcd8462bd33c86e35f21addc84ca82b',
        'source_partition': 'MultiWOZ_2.2/test',
        'source_files': {n: {'bytes': v[0], 'sha256': v[1], 'git_blob_sha1': v[2]} for n, v in FILES.items()},
        'algorithm': 'SHA256(seed|dialogue_id) as big-endian integer times 5 < 2^256 gives calibration, otherwise protected candidate',
        'seed': SEED, 'calibration_review_seed': REVIEW_SEED,
        'counts': dict(Counter(r['partition'] for r in indices)),
        'source_code_sha256': digest(Path(__file__))[1],
        'files_sha256': outputs,
        'caveats': [
            'Protected refers to procedural separation only, not an accepted or frozen independent test.',
            'Dialogue IDs cannot prevent the same entity, user goal, source, or near-duplicate appearing across partitions.',
            'History overlap, database entity grouping, privacy, constituent rights and task/reference quality remain unchecked.',
            'The dialogues are collected task-oriented research data, not confirmed real customer interactions.',
            'Only calibration text was accessed for export; protected JSON was parsed solely to obtain IDs.',
        ],
    }
    with (STAGE / 'manifest.json').open('x', encoding='utf8') as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write('\n')
    STAGE.rename(DEST)
    print(json.dumps({'status': manifest['status'], 'counts': manifest['counts'], 'output': str(DEST)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

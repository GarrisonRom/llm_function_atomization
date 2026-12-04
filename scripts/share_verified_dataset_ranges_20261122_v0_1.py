#!/usr/bin/env python3
"""Plan and share byte-identical aligned ranges of selected dataset versions.

The plan is read-only. Apply uses the kernel's byte-comparing FIDEDUPERANGE
ioctl; paths/inodes remain intact and later writes use filesystem copy-on-write.
This does not remove duplicate dataset records or modify their contents.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import struct
import sys

from share_identical_file_extents_20261122_v0_1 import (
    ROOT, FIDEDUPERANGE, REQUEST, append, available, digest_fd,
    open_inodes, path_for, snapshot, utc,
)

OUT = ROOT / 'outputs/data_audits/identical_large_files_20261122_v0_1'
PLAN = OUT / 'dataset_range_plan_20261122_v0_1.json'
LOG = OUT / 'dataset_range_sharing_20261122_v0_1.jsonl'
SUMMARY = OUT / 'dataset_range_sharing_20261122_v0_1_summary.json'
CHUNK = 1024 * 1024
MIN_RUN = 8 * CHUNK
MAX_IOCTL = 256 * CHUNK
PAIRS = [
    ('data/processed/functional_atoms/v0.7.1/master', 'data/processed/functional_atoms/v0.7.2/master'),
    ('data/processed/functional_atoms/v0.7.1/master', 'data/processed/functional_atoms/v0.8/master'),
    ('data/processed/functional_atoms/v0.9/master', 'data/processed/functional_atoms/v0.9.1/master'),
    ('data/processed/functional_atoms_scale/v0.4/views', 'data/processed/functional_atoms_scale/v0.5/views'),
    ('data/processed/functional_atoms_scale/v0.4/views', 'data/processed/functional_atoms_scale/v0.6/views'),
]


def regular_open(path, flags):
    if not path.resolve(strict=True).is_relative_to(ROOT):
        raise ValueError('path outside project')
    return os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC)


def plan_pair(source, dest):
    a = regular_open(source, os.O_RDONLY)
    b = regular_open(dest, os.O_RDONLY)
    try:
        sa, sb = snapshot(a), snapshot(b)
        if (sa['dev'], sa['inode']) == (sb['dev'], sb['inode']):
            return None
        limit = min(sa['bytes'], sb['bytes']) // CHUNK * CHUNK
        ha, hb = sha256(), sha256()
        ranges = []
        start = None
        for offset in range(0, limit, CHUNK):
            aa, bb = os.read(a, CHUNK), os.read(b, CHUNK)
            if len(aa) != CHUNK or len(bb) != CHUNK:
                raise RuntimeError('short read')
            ha.update(aa)
            hb.update(bb)
            if aa == bb and start is None:
                start = offset
            if aa != bb and start is not None:
                if offset - start >= MIN_RUN:
                    ranges.append([start, offset])
                start = None
        if start is not None and limit - start >= MIN_RUN:
            ranges.append([start, limit])
        for fd, h in ((a, ha), (b, hb)):
            while True:
                block = os.read(fd, 8 * CHUNK)
                if not block:
                    break
                h.update(block)
        if snapshot(a) != sa or snapshot(b) != sb:
            raise RuntimeError('file changed while planning')
        return {'source': str(source.relative_to(ROOT)), 'destination': str(dest.relative_to(ROOT)),
                'source_metadata': sa, 'destination_metadata': sb,
                'source_sha256': ha.hexdigest(), 'destination_sha256': hb.hexdigest(),
                'ranges': ranges, 'range_bytes': sum(e - s for s, e in ranges)}
    finally:
        os.close(a)
        os.close(b)


def plan():
    if PLAN.exists():
        raise RuntimeError('plan already exists')
    busy, inaccessible = open_inodes()
    pairs = []
    skips = []
    for src_dir, dst_dir in PAIRS:
        src, dst = ROOT / src_dir, ROOT / dst_dir
        for x in sorted(src.glob('*.jsonl')):
            y = dst / x.name
            if not x.is_file() or not y.is_file() or x.is_symlink() or y.is_symlink():
                continue
            if min(x.stat().st_size, y.stat().st_size) < MIN_RUN:
                continue
            sx, sy = x.stat(), y.stat()
            if (sx.st_dev, sx.st_ino) in busy or (sy.st_dev, sy.st_ino) in busy:
                skips.append({'source': str(x.relative_to(ROOT)), 'reason': 'open by another process'})
                continue
            rec = plan_pair(x, y)
            if rec is not None:
                pairs.append(rec)
                print('planned', rec['source'], '->', rec['destination'],
                      'MiB', round(rec['range_bytes'] / CHUNK, 1), flush=True)
    result = {'status': 'complete', 'created_utc': utc(), 'chunk_bytes': CHUNK,
              'minimum_run_bytes': MIN_RUN, 'pairs': pairs, 'skipped': skips,
              'uninspectable_proc_fds': inaccessible,
              'range_bytes': sum(p['range_bytes'] for p in pairs),
              'note': 'Ranges are byte-identical by direct comparison. Sizes are logical, not guaranteed reclaimable.'}
    with PLAN.open('x', encoding='utf8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('PLAN_COMPLETE', len(pairs), 'pairs,', round(result['range_bytes']/1024**3, 3), 'logical GiB', flush=True)


def share_range(src, dst, start, end):
    offset = start
    while offset < end:
        length = min(MAX_IOCTL, end - offset)
        req = bytearray(struct.pack(REQUEST, offset, length, 1, 0, 0,
                                    dst, offset, 0, 0, 0))
        fcntl.ioctl(src, FIDEDUPERANGE, req, True)
        r = struct.unpack(REQUEST, req)
        n, status = r[7], r[8]
        if status != 0 or n <= 0 or n > length:
            raise OSError('dedupe status=%d bytes=%d offset=%d' % (status, n, offset))
        offset += n


def apply():
    if LOG.exists() or SUMMARY.exists():
        raise RuntimeError('sharing audit already exists')
    raw = PLAN.read_bytes()
    p = json.loads(raw)
    if p['status'] != 'complete' or p['chunk_bytes'] != CHUNK or p['minimum_run_bytes'] != MIN_RUN:
        raise RuntimeError('unexpected plan')
    before = available()
    started = utc()
    counts = Counter()
    with LOG.open('x', encoding='utf8') as log:
        for record in p['pairs']:
            if not record['ranges']:
                continue
            item_a = dict(record['source_metadata'], path=record['source'])
            item_b = dict(record['destination_metadata'], path=record['destination'])
            event = {'source': record['source'], 'destination': record['destination'],
                     'source_sha256': record['source_sha256'], 'destination_sha256': record['destination_sha256']}
            src = dst = None
            try:
                busy, _ = open_inodes()
                if (item_a['dev'], item_a['inode']) in busy or (item_b['dev'], item_b['inode']) in busy:
                    raise ValueError('open by another process')
                src = regular_open(path_for(item_a), os.O_RDONLY)
                dst = regular_open(path_for(item_b), os.O_RDWR)
                if snapshot(src) != record['source_metadata'] or snapshot(dst) != record['destination_metadata']:
                    raise ValueError('metadata changed since plan')
                if digest_fd(src) != record['source_sha256'] or digest_fd(dst) != record['destination_sha256']:
                    raise ValueError('SHA-256 changed since plan')
                if snapshot(src) != record['source_metadata'] or snapshot(dst) != record['destination_metadata']:
                    raise ValueError('metadata changed during hashing')
                append(log, dict(event, status='intent', utc=utc(), ranges=record['ranges']))
                for s, e in record['ranges']:
                    if not (0 <= s < e <= min(item_a['bytes'], item_b['bytes']) and s % CHUNK == 0 and e % CHUNK == 0 and e-s >= MIN_RUN):
                        raise ValueError('invalid planned range')
                    share_range(src, dst, s, e)
                if digest_fd(src) != record['source_sha256'] or digest_fd(dst) != record['destination_sha256']:
                    raise RuntimeError('POST-OPERATION SHA-256 MISMATCH')
                if snapshot(src) != record['source_metadata'] or snapshot(dst) != record['destination_metadata']:
                    raise RuntimeError('POST-OPERATION FILE METADATA CHANGED')
                event.update(status='verified', range_bytes=record['range_bytes'], utc=utc())
                counts['verified_pairs'] += 1
                counts['verified_logical_bytes'] += record['range_bytes']
            except (OSError, ValueError, RuntimeError) as exc:
                event.update(status='skipped_or_failed', error=str(exc), utc=utc())
                counts['skipped_or_failed'] += 1
                if 'POST-OPERATION' in str(exc):
                    append(log, event)
                    raise
            finally:
                if src is not None:
                    os.close(src)
                if dst is not None:
                    os.close(dst)
            append(log, event)
            print(event['status'], event['source'], '->', event['destination'],
                  'MiB', round(event.get('range_bytes', 0)/CHUNK, 1), flush=True)
    after = available()
    summary = {'status': 'complete', 'started_utc': started, 'finished_utc': utc(),
               'plan_sha256': sha256(raw).hexdigest(), 'counts': dict(counts),
               'available_bytes_before': before, 'available_bytes_after': after,
               'observed_available_delta_bytes': after-before,
               'note': 'Logical shared bytes can include already-shared extents; available-space change also reflects concurrent activity.'}
    with SUMMARY.open('x', encoding='utf8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('SHARING_COMPLETE', json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    if Path.cwd().resolve() != ROOT or len(sys.argv) != 2 or sys.argv[1] not in ('--plan', '--apply'):
        raise SystemExit('Use --plan or --apply from the project root')
    plan() if sys.argv[1] == '--plan' else apply()

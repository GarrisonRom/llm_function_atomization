#!/usr/bin/env python3
"""Share extents of verified identical project files without changing their paths.

Linux FIDEDUPERANGE compares bytes in the kernel and uses copy-on-write extents.
This is a maintenance utility, not dataset record deduplication.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import stat
import struct

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
AUDIT = ROOT / 'outputs/data_audits/identical_large_files_20261122_v0_1'
GROUPS = AUDIT / 'identical_groups.jsonl'
MANIFEST = AUDIT / 'manifest.json'
LOG = AUDIT / 'extent_sharing_20261122_v0_1.jsonl'
SUMMARY = AUDIT / 'extent_sharing_20261122_v0_1_summary.json'
FIDEDUPERANGE = 0xC0189436
REQUEST = '=QQHHIqQQiI'


def utc():
    return datetime.now(timezone.utc).isoformat()


def available():
    s = os.statvfs(ROOT)
    return s.f_bavail * s.f_frsize


def digest_fd(fd):
    h = sha256()
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        block = os.read(fd, 8 * 1024 * 1024)
        if not block:
            break
        h.update(block)
    return h.hexdigest()


def snapshot(fd):
    s = os.fstat(fd)
    if not stat.S_ISREG(s.st_mode):
        raise ValueError('not a regular file')
    return {'dev': s.st_dev, 'inode': s.st_ino, 'bytes': s.st_size,
            'mtime_ns': s.st_mtime_ns, 'mode': stat.S_IMODE(s.st_mode),
            'uid': s.st_uid, 'gid': s.st_gid, 'links': s.st_nlink}


def verify_inventory(fd, item):
    s = snapshot(fd)
    for k in ('dev', 'inode', 'bytes', 'mtime_ns', 'mode', 'uid', 'gid', 'links'):
        if s[k] != item[k]:
            raise ValueError('inventory mismatch: ' + k)
    return s


def path_for(item):
    p = Path(item['path'])
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('invalid inventory path')
    full = ROOT / p
    if not full.resolve(strict=True).is_relative_to(ROOT):
        raise ValueError('path outside project')
    return full


def open_inodes():
    """Conservatively skip any candidate known to be open by another process."""
    inodes = set()
    inaccessible = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            fds = list((proc / 'fd').iterdir())
        except FileNotFoundError:
            continue
        except OSError as exc:
            inaccessible.append({'pid': proc.name, 'fd': '*', 'error': str(exc)})
            continue
        for fd in fds:
            try:
                s = fd.stat()
                if stat.S_ISREG(s.st_mode):
                    inodes.add((s.st_dev, s.st_ino))
            except FileNotFoundError:
                continue
            except OSError as exc:
                inaccessible.append({'pid': proc.name, 'fd': fd.name, 'error': str(exc)})
    return inodes, inaccessible


def append(log, event):
    log.write(json.dumps(event, ensure_ascii=False) + '\n')
    log.flush()
    os.fsync(log.fileno())


def share(src, dest, size):
    """Request sharing, retaining the inodes and independent future writes."""
    offset = 0
    while offset < size:
        request = bytearray(struct.pack(REQUEST, offset, size-offset, 1, 0, 0,
                                        dest, offset, 0, 0, 0))
        fcntl.ioctl(src, FIDEDUPERANGE, request, True)
        result = struct.unpack(REQUEST, request)
        n, status = result[7], result[8]
        if status != 0:
            raise OSError('kernel dedupe status %d after %d bytes' % (status, offset))
        if n <= 0 or n > size-offset:
            raise OSError('invalid deduplicated byte count %d' % n)
        offset += n
    return offset


def main():
    if Path.cwd().resolve() != ROOT or LOG.exists() or SUMMARY.exists():
        raise RuntimeError('unexpected working directory or existing audit')
    manifest = json.loads(MANIFEST.read_text(encoding='utf8'))
    raw = GROUPS.read_bytes()
    if manifest['status'] != 'complete' or sha256(raw).hexdigest() != manifest['identical_groups_sha256']:
        raise RuntimeError('inventory manifest mismatch')
    groups = [json.loads(line) for line in raw.splitlines()]
    if len(groups) != manifest['counts']['identical_groups']:
        raise RuntimeError('inventory group count mismatch')
    totals = Counter()
    inaccessible = []
    before = available()
    started = utc()
    with LOG.open('x', encoding='utf8') as log:
        for index, group in enumerate(groups):
            open_set, incomplete = open_inodes()
            inaccessible.extend(incomplete)
            unique = []
            seen = set()
            for item in group['files']:
                key = (item['dev'], item['inode'])
                if key in seen:
                    continue
                seen.add(key)
                if key in open_set:
                    totals['skipped_open'] += 1
                    append(log, {'group': index, 'status': 'skipped_open', 'path': item['path']})
                    continue
                unique.append(item)
            if len(unique) < 2:
                continue
            source = unique[0]
            for dest in unique[1:]:
                event = {'group': index, 'source': source['path'], 'destination': dest['path'],
                         'expected_sha256': group['sha256'], 'size_bytes': group['bytes_per_file']}
                src_fd = dst_fd = None
                try:
                    src_fd = os.open(path_for(source), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
                    dst_fd = os.open(path_for(dest), os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
                    src_meta = verify_inventory(src_fd, source)
                    dst_meta = verify_inventory(dst_fd, dest)
                    if digest_fd(src_fd) != group['sha256'] or digest_fd(dst_fd) != group['sha256']:
                        raise ValueError('pre-operation SHA-256 mismatch')
                    if snapshot(src_fd) != src_meta or snapshot(dst_fd) != dst_meta:
                        raise ValueError('file changed during hashing')
                    append(log, dict(event, status='intent', utc=utc()))
                    amount = share(src_fd, dst_fd, group['bytes_per_file'])
                    if digest_fd(src_fd) != group['sha256'] or digest_fd(dst_fd) != group['sha256']:
                        raise RuntimeError('POST-OPERATION SHA-256 MISMATCH')
                    if snapshot(src_fd) != src_meta or snapshot(dst_fd) != dst_meta:
                        raise RuntimeError('POST-OPERATION FILE METADATA CHANGED')
                    event.update(status='verified', bytes_requested=amount, utc=utc())
                    totals['verified_files'] += 1
                    totals['verified_logical_bytes'] += amount
                except (OSError, ValueError, RuntimeError) as exc:
                    event.update(status='skipped_or_failed', error=str(exc), utc=utc())
                    totals['skipped_or_failed'] += 1
                    if 'POST-OPERATION' in str(exc):
                        append(log, event)
                        raise
                finally:
                    if src_fd is not None:
                        os.close(src_fd)
                    if dst_fd is not None:
                        os.close(dst_fd)
                append(log, event)
            print('group', index + 1, '/', len(groups), 'verified', totals['verified_files'], flush=True)
    after = available()
    summary = {'status': 'complete', 'started_utc': started, 'finished_utc': utc(),
               'counts': dict(totals), 'available_bytes_before': before,
               'available_bytes_after': after, 'observed_available_delta_bytes': after-before,
               'uninspectable_proc_fds': list({(x['pid'],x['fd'],x['error']) for x in inaccessible}),
               'note': 'Logical dedupe bytes may already share extents. Free-space delta includes other concurrent disk activity. Future writes are copy-on-write.'}
    with SUMMARY.open('x', encoding='utf8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Make a conservative partition overlay from review-only similarity edges."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/gradient_process_candidates/matched_ultrafeedback_review_20261124_v1'
AUDIT = ROOT / 'outputs/data_audits/ultrafeedback_near_duplicate_clues_20261124_v1'
OUT = ROOT / 'outputs/data_audits/ultrafeedback_near_duplicate_grouping_20261124_v1'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    materials = DATA / 'candidate_materials.jsonl'
    clues = AUDIT / 'near_duplicate_clues.jsonl.gz'
    audit = json.loads((AUDIT / 'manifest.json').read_text(encoding='utf-8'))
    expected = audit['inputs_sha256'][str(materials.relative_to(ROOT)).replace('\\', '/')]
    if digest(materials) != expected or digest(clues) != audit['clues_sha256']:
        raise ValueError('candidate or clue file hash does not match the completed scan')
    ids = []
    with materials.open(encoding='utf-8') as f:
        for line in f:
            ids.append(json.loads(line)['material_id'])
    if len(ids) != len(set(ids)) or len(ids) != audit['candidate_group_count']:
        raise ValueError('candidate IDs are missing or duplicated')
    candidates = set(ids)
    adjacency = defaultdict(set)
    locations = defaultdict(list)
    counts = Counter()
    with gzip.open(clues, 'rt', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            a = 'C:' + row['candidate_material_id']
            if row['candidate_material_id'] not in candidates:
                raise ValueError('clue references a missing candidate')
            if row['comparison'] == 'candidate_candidate':
                other = row['other_candidate_material_id']
                if other not in candidates or other == row['candidate_material_id']:
                    raise ValueError('candidate-candidate clue invalid')
                bs = ['C:' + other]
            elif row['comparison'] == 'candidate_protected':
                bs = []
                for location in row['protected_locations']:
                    group = location.get('material_group_id')
                    if not group:
                        # A missing group does not identify an entire source; retain a
                        # stable, narrow record-specific node and flag the limitation.
                        group = 'missing-group:' + location['manifest'] + ':' + str(location['line_1based'])
                    b = 'P:' + str(group)
                    bs.append(b)
                    locations[b].append({**location, 'clue_line_1based': line_no})
                if not bs:
                    raise ValueError('protected clue has no source locations')
            else:
                raise ValueError('unknown comparison')
            for b in set(bs):
                adjacency[a].add(b)
                adjacency[b].add(a)
                counts['edges_written_before_duplicate_removal'] += 1
    for candidate in candidates:
        adjacency['C:' + candidate]  # include isolated candidates
    if counts['edges_written_before_duplicate_removal'] != (audit['counts'].get('candidate_candidate_clues', 0)
            + audit['counts'].get('candidate_protected_clue_locations', 0)):
        # One protected clue can list multiple locations in the same group, in which
        # case deduplication intentionally changes the edge count. Log rather than fail.
        counts['edge_location_count_differs_due_to_group_dedup'] = 1

    visited, components = set(), []
    for start in sorted(adjacency):
        if start in visited:
            continue
        stack, members = [start], []
        visited.add(start)
        while stack:
            node = stack.pop()
            members.append(node)
            for neighbor in sorted(adjacency[node], reverse=True):
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        members.sort()
        cand = [n[2:] for n in members if n.startswith('C:')]
        protected = [n for n in members if n.startswith('P:')]
        if not cand:
            raise ValueError('component without candidate')
        component_id = 'near-clue-component:' + hashlib.sha256('\n'.join(members).encode()).hexdigest()
        component = {'component_id': component_id, 'candidate_material_ids': cand,
            'protected_material_group_ids': [p[2:] for p in protected],
            'protected_locations': [x for p in protected for x in locations[p]],
            'edge_count': sum(len(adjacency[n]) for n in members) // 2,
            'disposition': ('hold_related_to_existing_data' if protected else
                            'hold_candidate_similarity_review' if len(cand) > 1 else 'no_clue_found_review_only'),
            'partition_status': 'not_assigned', 'training_approval': False}
        components.append(component)
        counts['components'] += 1
        counts[component['disposition'] + '_components'] += 1
        counts[component['disposition'] + '_candidates'] += len(cand)
    if sum(len(c['candidate_material_ids']) for c in components) != len(ids):
        raise ValueError('candidate group coverage mismatch')
    OUT.mkdir(parents=True, exist_ok=False)
    path = OUT / 'partition_constraints_review_only.jsonl'
    with path.open('x', encoding='utf-8', newline='\n') as f:
        for component in sorted(components, key=lambda x: x['component_id']):
            f.write(json.dumps(component, ensure_ascii=False, separators=(',', ':')) + '\n')
    manifest = {'status': 'review_only_partition_overlay_no_data_deleted_no_split_frozen',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'counts': dict(counts),
        'candidate_sha256': digest(materials), 'clues_sha256': digest(clues),
        'audit_manifest_sha256': digest(AUDIT / 'manifest.json'),
        'output_sha256': digest(path), 'script_sha256': digest(Path(__file__)),
        'limitations': ['connected paths conservatively link candidates, not prove semantic identity',
            'the underlying scan has false negatives, including cross-language and paraphrase cases',
            'all rows remain review-only; no training/test partition or rights approved',
            'missing protected material IDs use record-specific nodes and require further linkage']}
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

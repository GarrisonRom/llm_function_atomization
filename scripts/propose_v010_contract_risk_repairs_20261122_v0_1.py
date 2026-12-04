#!/usr/bin/env python3
"""Stage deterministic repairs for two measured synthetic-data risks.

Overlays and case proposals are separate files, never applied to source data.
They are not approved for training or for a final test set.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import copy
import json
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_REL = 'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl'
SOURCE = ROOT / SOURCE_REL
EXPECTED_SOURCE = 'e899e00857468195266046d6bcc433fdd16a1630bf04743b313070b07d4b19e6'
OUT = ROOT / 'data/processed/v010_contract_risk_repair_proposals_20261122_v0_1'
SALT = 'v010-label-order-repair-fixed-20261122-v1'
CLAIM = re.compile(r'Candidate ([A-Za-z0-9]+) has ([A-Za-z0-9_]+) equal to (-?\d+)\.')
MIN_SPEC = re.compile(r'Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.')


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def alternating(labels):
    if len(labels) != 4 or not set(labels) <= {'supported', 'contradicted'}:
        return False
    other = 'contradicted' if labels[0] == 'supported' else 'supported'
    return labels == [labels[0], other, labels[0], other]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if digest(SOURCE) != EXPECTED_SOURCE:
        raise ValueError('candidate train source hash differs')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    counts, before_positions, after_positions = Counter(), Counter(), Counter()
    with tempfile.TemporaryDirectory(prefix='.v010_repair_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        with (stage / 'judge_order_overlays.jsonl').open('w', encoding='utf-8', newline='\n') as jout, \
             (stage / 'minimum_case_additions.jsonl').open('w', encoding='utf-8', newline='\n') as mout, \
             SOURCE.open('r', encoding='utf-8') as source:
            for line_number, line in enumerate(source, 1):
                z = json.loads(line)
                fn = z['function_id']
                key = {'source_path': SOURCE_REL, 'source_sha256': EXPECTED_SOURCE,
                       'source_line_one_based': line_number, 'sample_id': z['sample_id']}
                if fn == 'itemized_response_check_synthetic':
                    claims = z['input']['candidate_response']
                    refs = z['reference']['items']
                    ids = [c['item_id'] for c in claims]
                    if len(ids) != 4 or len(set(ids)) != 4 or any(not CLAIM.fullmatch(c['text']) for c in claims):
                        raise ValueError(f'unexpected claim structure at {line_number}')
                    ref_by_id = {r['item_id']: r for r in refs}
                    if len(ref_by_id) != 4 or set(ref_by_id) != set(ids):
                        raise ValueError(f'claim-reference keys differ at {line_number}')
                    before = [ref_by_id[cid]['label'] for cid in ids]
                    counts['judge_rows'] += 1
                    counts['judge_alternating_before'] += alternating(before)
                    for pos, label in enumerate(before, 1):
                        before_positions[(pos, label)] += 1
                    def rank(pair):
                        pos, claim = pair
                        raw = '\0'.join((SALT, EXPECTED_SOURCE, z['sample_id'], claim['item_id'])).encode('utf-8')
                        return sha256(raw).digest(), pos
                    ordered = sorted(enumerate(claims), key=rank)
                    new_claims, new_refs, id_map = [], [], []
                    for new_pos, (_, old_claim) in enumerate(ordered, 1):
                        old_id, new_id = old_claim['item_id'], f's{new_pos}'
                        c, r = copy.deepcopy(old_claim), copy.deepcopy(ref_by_id[old_id])
                        c['item_id'] = r['item_id'] = new_id
                        new_claims.append(c); new_refs.append(r)
                        id_map.append({'old_item_id': old_id, 'new_item_id': new_id})
                    after = [r['label'] for r in new_refs]
                    counts['judge_alternating_after'] += alternating(after)
                    for pos, label in enumerate(after, 1):
                        after_positions[(pos, label)] += 1
                    overlay = {**key, 'item_id_map': id_map, 'candidate_response': new_claims,
                               'reference_items': new_refs, 'status': 'proposal_not_applied_or_approved'}
                    jout.write(json.dumps(overlay, ensure_ascii=False) + '\n')
                elif fn == 'executable_python_repair_synthetic':
                    m = MIN_SPEC.fullmatch(z['input']['specification'])
                    if not m:
                        continue
                    counts['minimum_rows'] += 1
                    a, b = map(int, m.groups())
                    cases = z['input']['public_tests'] + z['reference']['hidden_tests']
                    branches = set()
                    for case in cases:
                        x,y = case['args']; left,right = x+a,y+b
                        branches.add('x' if left < right else ('y' if left > right else 'tie'))
                    proposals = []
                    for branch, x, expected in [('x',b-a-1,b-1),('y',b-a+1,b),('tie',b-a,b)]:
                        if branch not in branches:
                            assert min(x+a, b) == expected
                            proposals.append({'args':[x,0], 'expected':expected, 'branch':branch})
                    counts['minimum_rows_with_case_additions'] += bool(proposals)
                    counts['minimum_case_additions'] += len(proposals)
                    if proposals:
                        mout.write(json.dumps({**key, 'offset_x':a, 'offset_y':b,
                                               'proposed_cases':proposals,
                                               'status':'proposal_no_split_not_applied_or_approved'}, ensure_ascii=False) + '\n')
        if digest(SOURCE) != EXPECTED_SOURCE:
            raise ValueError('source changed during scan')
        result = {'source_sha256': EXPECTED_SOURCE, 'shuffle_salt': SALT, 'counts': dict(counts),
                  'before_positions': [{'position': p, 'label': l, 'count': n} for (p,l),n in sorted(before_positions.items())],
                  'after_positions': [{'position': p, 'label': l, 'count': n} for (p,l),n in sorted(after_positions.items())],
                  'limits': ['Proposals only: no source changes, no training or test-set approval.',
                             'The shuffle reduces one measured ordering pattern but cannot remove all template or source shortcuts.',
                             'Additional cases follow the synthetic minimum specification; no source code was executed.',
                             'Case split assignment, independent semantic checks, rights and group isolation remain unresolved.',
                             'Existing training code does not automatically consume these overlays.']}
        (stage / 'proposal_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'script_sha256': digest(Path(__file__)),
                    'source_sha256': EXPECTED_SOURCE, 'status': 'draft_not_applied_not_training_approved',
                    'outputs': {name:{'sha256':digest(stage/name),'bytes':(stage/name).stat().st_size}
                                for name in ('judge_order_overlays.jsonl','minimum_case_additions.jsonl','proposal_summary.json')}}
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(counts)}, ensure_ascii=False))


if __name__ == '__main__':
    main()

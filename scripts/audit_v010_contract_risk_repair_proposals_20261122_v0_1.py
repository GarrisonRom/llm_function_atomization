#!/usr/bin/env python3
"""Check proposal-to-source mapping and mathematical case coverage, without execution."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import re
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl'
PROPOSALS = ROOT / 'data/processed/v010_contract_risk_repair_proposals_20261122_v0_1'
OUT = ROOT / 'outputs/data_audits/v010_contract_risk_repair_proposals_check_20261122_v0_1'
SPEC = re.compile(r'Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.')


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_by_line(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    result = {x['source_line_one_based']: x for x in rows}
    if len(result) != len(rows):
        raise ValueError('duplicate source line')
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    manifest_path = PROPOSALS / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if digest(SOURCE) != manifest['source_sha256']:
        raise ValueError('source hash mismatch')
    for name, meta in manifest['outputs'].items():
        if digest(PROPOSALS / name) != meta['sha256']:
            raise ValueError('proposal hash mismatch: ' + name)
    overlays = load_by_line(PROPOSALS / 'judge_order_overlays.jsonl')
    additions = load_by_line(PROPOSALS / 'minimum_case_additions.jsonl')
    counts, seen_overlay, seen_addition = Counter(), set(), set()
    with SOURCE.open('r', encoding='utf-8') as source:
        for line_number, line in enumerate(source, 1):
            z = json.loads(line)
            if z['function_id'] == 'itemized_response_check_synthetic':
                o = overlays[line_number]; seen_overlay.add(line_number)
                assert o['sample_id'] == z['sample_id'] and o['source_sha256'] == manifest['source_sha256']
                old_c = {x['item_id']: x for x in z['input']['candidate_response']}
                old_r = {x['item_id']: x for x in z['reference']['items']}
                new_c = {x['item_id']: x for x in o['candidate_response']}
                new_r = {x['item_id']: x for x in o['reference_items']}
                assert len(old_c) == len(old_r) == len(new_c) == len(new_r) == len(o['item_id_map']) == 4
                assert {v['old_item_id'] for v in o['item_id_map']} == set(old_c) == set(old_r)
                assert {v['new_item_id'] for v in o['item_id_map']} == set(new_c) == set(new_r) == {'s1','s2','s3','s4'}
                for mapping in o['item_id_map']:
                    a, b = mapping['old_item_id'], mapping['new_item_id']
                    assert {k:v for k,v in old_c[a].items() if k!='item_id'} == {k:v for k,v in new_c[b].items() if k!='item_id'}
                    assert {k:v for k,v in old_r[a].items() if k!='item_id'} == {k:v for k,v in new_r[b].items() if k!='item_id'}
                    counts['claim_reference_pairs_preserved'] += 1
                counts['judge_overlays_checked'] += 1
            elif z['function_id'] == 'executable_python_repair_synthetic':
                m = SPEC.fullmatch(z['input']['specification'])
                if not m:
                    continue
                counts['minimum_specs_checked'] += 1
                a,b = map(int, m.groups()); seen = set()
                cases = z['input']['public_tests'] + z['reference']['hidden_tests']
                if line_number in additions:
                    o = additions[line_number]; seen_addition.add(line_number)
                    assert o['sample_id'] == z['sample_id'] and (o['offset_x'],o['offset_y']) == (a,b)
                    for c in o['proposed_cases']:
                        x,y=c['args']; left,right=x+a,y+b
                        branch = 'x' if left<right else ('y' if left>right else 'tie')
                        assert c['expected'] == min(left,right) and c['branch'] == branch
                        counts['proposed_cases_checked'] += 1
                    cases = cases + o['proposed_cases']
                for c in cases:
                    x,y=c['args']; left,right=x+a,y+b
                    seen.add('x' if left<right else ('y' if left>right else 'tie'))
                assert seen == {'x','y','tie'}, line_number
                counts['minimum_specs_with_all_three_cases'] += 1
    assert seen_overlay == set(overlays) and seen_addition == set(additions)
    assert digest(SOURCE) == manifest['source_sha256']
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.proposal_check_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        result = {'created_utc':datetime.now(timezone.utc).isoformat(),
                  'status':'mechanical_preservation_and_case_coverage_only',
                  'source_sha256':manifest['source_sha256'], 'proposal_manifest_sha256':digest(manifest_path),
                  'script_sha256':digest(Path(__file__)), 'counts':dict(counts),
                  'limits':['Same-assistant mechanical check, not an independent semantic review.',
                            'No execution of source code and no validation of real-world usefulness.',
                            'Training, test isolation, rights, privacy and other template risks remain unresolved.']}
        (stage/'check_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'counts':dict(counts)},ensure_ascii=False))


if __name__ == '__main__':
    main()

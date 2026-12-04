#!/usr/bin/env python3
"""Execute bounded contract checks on two previously drafted Change examples.

The user requested verification of references. This reviews only the two
project-authored calibration examples; it does not execute dataset code,
modify the actual project module, or approve general model-generated code.
The checks are finite, not a proof of universal correctness.
"""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'data/processed/natural_function_holdout/operational_choice_change_calibration_20261121_v0_1'
MODULE = ROOT / 'src/assembly/skill_registry_v0_2.py'
DEST = ROOT / 'outputs/data_audits/code_calibration_reference_execution_20261121_v0_1'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p):
    return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines() if line]


def build_class(example, method):
    """Compile only known local class definitions, replacing one method in memory."""
    tree = ast.parse(MODULE.read_text(encoding='utf8'))
    original_class = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'SkillRegistry')
    spec = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'SkillSpec')
    replacement_tree = ast.parse(textwrap.dedent(example))
    if len(replacement_tree.body) != 1 or not isinstance(replacement_tree.body[0], ast.FunctionDef):
        raise ValueError('example is not a single method definition')
    replacement = replacement_tree.body[0]
    if replacement.name != method:
        raise ValueError('unexpected replacement method')
    original_class.body = [replacement if isinstance(x, ast.FunctionDef) and x.name == method else x
                           for x in original_class.body]
    imports = ast.parse('from __future__ import annotations\nfrom dataclasses import dataclass, field\nfrom typing import Iterable\n').body
    work = ast.fix_missing_locations(ast.Module(body=imports + [spec, original_class], type_ignores=[]))
    # Dataclasses resolves postponed annotations via sys.modules[__name__].
    scope = {'__name__': __name__}
    exec(compile(work, '<code-calibration>', 'exec'), scope)
    return scope['SkillSpec'], scope['SkillRegistry']


def raises(action, typ, text):
    try:
        action()
    except typ as exc:
        if text not in str(exc):
            raise AssertionError('wrong error text: ' + str(exc))
        return
    raise AssertionError('expected ' + typ.__name__)


def spec(SkillSpec, name, deps=(), inputs=('x',), outputs=('x',)):
    return SkillSpec(name, 'change', inputs, outputs, 'g', 'v', dependencies=deps)


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    requests = {r['sample_id']: r for r in load_jsonl(TASKS / 'requests.jsonl')}
    contracts = {r['sample_id']: r for r in load_jsonl(TASKS / 'provisional_contracts.jsonl')}
    name_id = 'operational_cal_change_registry_name'
    order_id = 'operational_cal_change_compose_dependency_order'
    for sid in [name_id, order_id]:
        if requests[sid]['source_group'] != sha(MODULE):
            raise ValueError('local module differs from the task snapshot: ' + sid)
    results = []

    def check(sid, label, action):
        try:
            detail = action()
            results.append({'sample_id': sid, 'check': label, 'status': 'pass', 'detail': str(detail or 'condition observed')})
        except Exception as exc:
            results.append({'sample_id': sid, 'check': label, 'status': 'fail',
                            'detail': type(exc).__name__ + ': ' + str(exc)})

    S, R = build_class(contracts[name_id]['illustrative_example_not_gold'], 'register')
    def empty_name():
        r = R()
        raises(lambda: r.register(spec(S, '')), ValueError, 'empty skill name')
        if r.names() != (): raise AssertionError('empty name was stored')
    def whitespace_name():
        r = R()
        raises(lambda: r.register(spec(S, ' \t\n')), ValueError, 'empty skill name')
        if r.names() != (): raise AssertionError('whitespace name was stored')
    def preserve_name():
        r = R(); r.register(spec(S, '  kept  '))
        if r.names() != ('  kept  ',) or r.get('  kept  ').name != '  kept  ': raise AssertionError('name normalized')
    def duplicate():
        r = R(); r.register(spec(S, 'a'))
        raises(lambda: r.register(spec(S, 'a')), ValueError, 'duplicate skill: a')
        if r.names() != ('a',): raise AssertionError('duplicate changed keys')
    def empty_contract():
        r = R()
        raises(lambda: r.register(spec(S, 'a', inputs=())), ValueError, 'empty contract: a')
        if r.names() != (): raise AssertionError('invalid skill stored')
    def name_priority():
        r = R()
        raises(lambda: r.register(spec(S, ' ', inputs=())), ValueError, 'empty skill name')
    for label, action in [('empty',empty_name),('whitespace',whitespace_name),('preserve_nonempty_spelling',preserve_name),
                          ('duplicate',duplicate),('empty_contract',empty_contract),('name_check_precedence',name_priority)]:
        check(name_id,label,action)

    S, R = build_class(contracts[order_id]['illustrative_example_not_gold'], 'compose')
    def reg(*skills): return R(skills)
    a = spec(S, 'a'); b = spec(S, 'b', deps=('a',)); c = spec(S, 'c', inputs=('missing',))
    def empty_sequence():
        if reg(a).compose(()) != (): raise AssertionError('empty sequence not tuple')
    def valid_generator():
        out = reg(a,b).compose((name for name in ('a','b')))
        if not isinstance(out,tuple) or tuple(s.name for s in out) != ('a','b'): raise AssertionError('wrong output')
    def later_dependency():
        raises(lambda: reg(a,b).compose(('b','a')), ValueError, 'dependency must precede')
    def self_dependency():
        self_dep = spec(S, 'self', deps=('self',))
        raises(lambda: reg(self_dep).compose(('self',)), ValueError, 'dependency must precede')
    def duplicate_valid():
        out = reg(a,b).compose(('a','b','b'))
        if tuple(s.name for s in out) != ('a','b','b'): raise AssertionError('duplicate lost')
    def missing():
        raises(lambda: reg(a,b).compose(('b',)), ValueError, "b missing dependencies: ['a']")
    def unknown():
        raises(lambda: reg(a).compose(('absent',)), KeyError, 'unknown skill: absent')
    def contract_break():
        raises(lambda: reg(a,c).compose(('a','c')), ValueError, 'contract break: a -> c')
    for label, action in [('empty_sequence',empty_sequence),('generator_and_order',valid_generator),
                          ('later_dependency',later_dependency),('self_dependency',self_dependency),
                          ('duplicate_allowed',duplicate_valid),('missing_dependency_error',missing),
                          ('unknown_skill_error',unknown),('adjacent_contract_error',contract_break)]:
        check(order_id,label,action)
    DEST.mkdir(parents=True, exist_ok=False)
    out = DEST / 'checks.jsonl'
    out.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in results),encoding='utf8',newline='\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'bounded_reference_check_not_proof',
        'python': sys.version, 'module_sha256': sha(MODULE), 'requests_sha256': sha(TASKS/'requests.jsonl'),
        'contracts_sha256': sha(TASKS/'provisional_contracts.jsonl'), 'script_sha256': sha(Path(__file__)),
        'checks_sha256': sha(out), 'checks': len(results), 'passed': sum(x['status']=='pass' for x in results),
        'failed': sum(x['status']=='fail' for x in results),
        'limitations': ['Project-authored calibration tasks and reference code, not external production patches.',
                        'The same assistant authored the earlier contracts and conducted these checks.',
                        'Only the enumerated scenarios were checked; no universal correctness proof.',
                        'Actual module was not modified; code executed from AST in memory.']}
    (DEST/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'checks':len(results),'passed':manifest['passed'],'failed':manifest['failed']}))


if __name__ == '__main__':
    main()

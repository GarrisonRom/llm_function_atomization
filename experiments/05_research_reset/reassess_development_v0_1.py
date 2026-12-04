#!/usr/bin/env python3
"""Re-read existing development predictions without executing model output.

This is a post-hoc descriptive diagnostic, not a replacement for human review.
It never opens the final-test split, runs a model, or modifies existing results.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/experiments/scale_four_operations_v0_1'
DEST = ROOT / 'outputs/experiments/research_reset_v0_1/development_reassessment'
PROTOCOL = ROOT / 'docs/research/evaluation_method_reset_v0_1.md'
OPS = ('produce', 'judge', 'choose', 'change')
LABELS = {
    'table_judge': {'supported', 'contradicted', 'insufficient_information'},
    'anli_judge': {'entailment', 'contradiction', 'neutral'},
    'scifact_judge': {'supported', 'refuted'},
}
NUMBER = re.compile(r'^[+-]?(?:\d[\d,]*)(?:\.\d+)?$')
ITEM = re.compile(r'^(s\d+)$', re.I)
CITATION = re.compile(r'^p\d+\.s\d+$', re.I)
FIELD = re.compile(r'^([a-f])\.([a-z_]+)$', re.I)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_unique(path):
    rows = [json.loads(s) for s in path.read_text(encoding='utf8').splitlines() if s.strip()]
    ids = [r['sample_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'duplicate sample ID in {path}')
    return rows


def states(value, target):
    if value is None:
        return 'unparseable'
    return 'match_reference' if value == target else 'disagree_reference'


def parse_number(value):
    value = value.strip()
    if not NUMBER.fullmatch(value):
        return None
    try:
        return Decimal(value.replace(',', ''))
    except InvalidOperation:
        return None


def mcq_value(row, text):
    ids = row['context']['ids']
    text = text.strip()
    if text in ids:
        return text, 'id_only'
    if '\nCandidates:\n' not in row['instruction']:
        return None, 'unparseable'
    options = {}
    for line in row['instruction'].rsplit('\nCandidates:\n', 1)[1].splitlines():
        m = re.fullmatch(r'([A-Z]):\s*(.*)', line.strip())
        if m and m.group(1) in ids:
            if m.group(1) in options:
                return None, 'ambiguous_candidates'
            options[m.group(1)] = m.group(2)
    m = re.fullmatch(r'([A-Z]):\s*(.*)', text)
    if m and m.group(1) in options and m.group(2) == options[m.group(1)]:
        return m.group(1), 'id_and_exact_candidate'
    return None, 'unparseable'


def code_format(text):
    text = text.strip()
    fenced = re.fullmatch(r'```(?:python)?\s*\n(.*?)```', text, re.I | re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return {'syntax_valid': False, 'sole_solve_function': False, 'fenced': bool(fenced)}
    only_solve = len(tree.body) == 1 and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) and tree.body[0].name == 'solve'
    return {'syntax_valid': True, 'sole_solve_function': only_solve, 'fenced': bool(fenced)}


def split_items(text):
    found = collections.defaultdict(list)
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('|') and line.endswith('|'):
            line = line[1:-1].strip()
        line = re.sub(r'^[-*]\s+', '', line)
        pieces = [part.strip() for part in line.split('|')]
        if pieces and ITEM.fullmatch(pieces[0]):
            found[pieces[0].lower()].append(pieces)
    return found


def judge_items(row, text):
    kind, ctx = row['task_kind'], row['context']
    found = split_items(text)
    expected_ids = {x['item_id'].lower() for x in ctx['items']}
    extra = sorted(set(found) - expected_ids)
    results = []
    for item in ctx['items']:
        iid = item['item_id'].lower()
        candidates = found.get(iid, [])
        base = {'item_id': iid, 'occurrences': len(candidates),
                'conclusion': 'unparseable', 'conclusion_value': None,
                'evidence': 'unparseable', 'reason_text': 'unparseable'}
        if kind == 'anli_judge':
            base['evidence'] = 'not_in_reference_contract'
        if kind == 'scifact_judge':
            base['reason_text'] = 'not_in_contract'
        if len(candidates) != 1:
            base['parse_issue'] = 'missing' if not candidates else 'duplicate'
            results.append(base)
            continue
        parts = candidates[0]
        label = parts[1].lower() if len(parts) >= 2 else None
        if label not in LABELS[kind]:
            label = None
        base['conclusion_value'] = label
        base['conclusion'] = states(label, item['label'].lower())
        if kind == 'anli_judge':
            base['reason_text'] = 'provided_unreviewed' if len(parts) >= 3 and '|'.join(parts[2:]).strip() else 'missing'
        elif kind == 'table_judge':
            evidence = None
            if len(parts) >= 4:
                match = FIELD.fullmatch(parts[2])
                value = parts[3].lower()
                if match and (value == 'null' or re.fullmatch(r'-?\d+', value)):
                    evidence = (match.group(1).upper(), match.group(2).lower(), None if value == 'null' else int(value))
            ev = item['evidence']
            target = (ev['candidate_id'], ev['field'].lower(), ev['observed'])
            base['evidence'] = states(evidence, target)
            base['reason_text'] = 'provided_unreviewed' if len(parts) >= 5 and '|'.join(parts[4:]).strip() else 'missing'
        else:
            citations = None
            if len(parts) >= 3:
                cited = [x.strip().lower() for x in parts[2].split(',')]
                if cited and all(CITATION.fullmatch(x) for x in cited) and len(cited) == len(set(cited)):
                    citations = set(cited)
            if citations is not None:
                allowed = [{(item['material_id'] + '.' + x).lower() for x in group} for group in item['evidence_sets']]
                valid = {(m['material_id'] + '.' + s['id']).lower() for m in ctx['materials'] for s in m['sentences']}
                base['citation_ids_exist'] = citations <= valid
                base['reference_set_covered'] = any(group <= citations for group in allowed)
                base['evidence'] = 'match_reference' if citations in allowed else 'disagree_reference'
        results.append(base)
    return results, extra


def assess(row, pred):
    kind, ctx, text, old = row['task_kind'], row['context'], pred['final_output'], pred['score']
    out = {'sample_id': row['sample_id'], 'task_kind': kind, 'language': row['language'],
           'stratum': row['stratum'], 'dataset_id': row['source']['dataset_id'],
           'retry_used': pred['retry_used'], 'old_format_valid': old.get('format_valid'),
           'old_proxy_success': old.get('proxy_success'), 'format': 'unassessed',
           'conclusion': 'not_applicable', 'evidence': 'not_applicable',
           'reason_text': 'not_in_contract'}
    items = []
    if kind in LABELS:
        out['format'] = 'valid' if old['format_valid'] else 'invalid'
        items, out['unexpected_item_ids'] = judge_items(row, text)
        out['conclusion'] = 'item_level'
        out['evidence'] = 'item_level'
        out['reason_text'] = 'item_level'
    elif kind == 'mcq':
        value, method = mcq_value(row, text)
        out['format'] = 'valid' if text.strip() in ctx['ids'] else 'invalid'
        out['conclusion'], out['conclusion_value'], out['parse_method'] = states(value, ctx['answer']), value, method
    elif kind == 'table_choice':
        bits = [x.strip().lower() for x in text.strip().split('|')]
        decision = bits[0].upper() if len(bits) == 2 and (bits[0].upper() in [c['id'] for c in ctx['case']['candidates']] or bits[0].upper() == 'ABSTAIN') else None
        reason = bits[1] if len(bits) == 2 and bits[1] in ('eligible', 'none', 'unknown') else None
        out['format'] = 'valid' if old['format_valid'] else 'invalid'
        out['conclusion'] = states(decision, ctx['decision'])
        out['reason_code'] = states(reason, ctx['reason'].lower())
        out['conclusion_value'], out['reason_code_value'] = decision, reason
    elif kind == 'number':
        val = parse_number(text)
        out['format'] = 'valid' if val is not None else 'invalid'
        out['conclusion'] = states(val, parse_number(ctx['answer']))
    elif kind == 'span':
        value = text.strip().strip('\"\'')
        normal = lambda s: ' '.join(s.strip().strip('\"\'').casefold().split())
        out['format'] = 'valid' if value and value in ctx['passage'] else 'invalid'
        out['conclusion'] = 'match_reference' if any(normal(value) == normal(a) for a in ctx['answers']) else 'disagree_reference'
    elif kind == 'redact':
        out['format'] = 'invalid' if not text else 'unassessed'
        out['conclusion'] = states(text, ctx['original'].replace(ctx['old'], ctx['replacement'], 1))
        out['format_note'] = 'nonempty output alone does not prove complete passage format'
    elif kind == 'python':
        check = code_format(text)
        out['code_format'] = check
        out['format'] = 'valid' if check['sole_solve_function'] else 'invalid'
        out['format_note'] = 'fences accepted for syntax diagnosis; original score conflated format and public tests'
        out['conclusion'] = 'match_recorded_tests' if old.get('public_pass') and old.get('hidden_pass') else 'does_not_match_recorded_tests'
        out['recorded_public_pass'], out['recorded_hidden_pass'] = old.get('public_pass'), old.get('hidden_pass')
        if out['recorded_public_pass'] is None or out['recorded_hidden_pass'] is None:
            out['conclusion'] = 'unassessed'
    else:
        raise ValueError(f'unsupported task {kind}')
    return out, items


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    if not PROTOCOL.is_file():
        raise FileNotFoundError(PROTOCOL)
    manifest = json.loads((SOURCE / 'data/manifest.json').read_text(encoding='utf8'))
    prepared = []
    sources = {}
    for op in OPS:
        p = SOURCE / 'data' / f'{op}_candidate_validation.jsonl'
        if sha(p) != manifest['files'][p.name]['sha256']:
            raise ValueError(f'source hash mismatch {p}')
        rows = read_unique(p)
        by_id = {r['sample_id']: r for r in rows}
        conditions = {'base': 'base', 'base_guidance_prompt': 'base_guidance_prompt', 'base_skill': 'base_skill',
                      'mixed_sft': 'mixed_sft', 'mixed_sft_skill': 'mixed_sft_skill', 'sft_skill': 'sft_skill'}
        for adapter in OPS:
            conditions[f'{adapter}_sft'] = 'sft' if adapter == op else f'cross_{adapter}_sft'
        sources[str(p.relative_to(ROOT))] = sha(p)
        for label, disk_name in conditions.items():
            d = SOURCE / 'evaluation' / op / disk_name
            pred_path, metrics_path = d / 'predictions.jsonl', d / 'metrics.json'
            preds = read_unique(pred_path)
            if set(by_id) != {r['sample_id'] for r in preds}:
                raise ValueError(f'prediction IDs differ {pred_path}')
            metrics = json.loads(metrics_path.read_text(encoding='utf8'))
            sources[str(pred_path.relative_to(ROOT))] = sha(pred_path)
            sources[str(metrics_path.relative_to(ROOT))] = sha(metrics_path)
            prepared.append((op, label, by_id, preds, metrics))
    DEST.mkdir(parents=True)
    group = collections.defaultdict(collections.Counter)
    cost = {}
    response_count = item_count = 0
    with (DEST / 'responses.jsonl').open('x', encoding='utf8', newline='\n') as response_file, (DEST / 'judge_items.jsonl').open('x', encoding='utf8', newline='\n') as item_file:
        for op, label, by_id, preds, metrics in prepared:
            cost[f'{op}/{label}'] = {k: metrics.get(k) for k in ('n', 'model_generations', 'retry_count', 'input_tokens', 'output_tokens', 'wall_seconds_batched', 'generation_limit_count')}
            for pred in preds:
                row = by_id[pred['sample_id']]
                result, items = assess(row, pred)
                result.update({'operation': op, 'condition': label})
                response_file.write(json.dumps(result, ensure_ascii=False) + '\n')
                response_count += 1
                keys = [('overall', 'all'), ('task', row['task_kind']), ('language', row['language']),
                        ('stratum', row['stratum']), ('source', row['source']['dataset_id'])]
                for category, value in keys:
                    counter = group[(op, label, category, value)]
                    counter['responses'] += 1
                    for field in ('format', 'conclusion', 'evidence', 'reason_text', 'reason_code'):
                        if field in result:
                            counter[field + '/' + str(result[field])] += 1
                    counter['old_proxy_success'] += int(bool(result['old_proxy_success']))
                    counter['old_format_valid'] += int(bool(result['old_format_valid']))
                    for item in items:
                        counter['items'] += 1
                        for field in ('conclusion', 'evidence', 'reason_text'):
                            counter['item_' + field + '/' + str(item[field])] += 1
                        counter['item_duplicate'] += int(item.get('parse_issue') == 'duplicate')
                        counter['item_missing'] += int(item.get('parse_issue') == 'missing')
                        if item.get('citation_ids_exist') is not None:
                            counter['item_citation_ids_exist'] += int(item['citation_ids_exist'])
                            counter['item_citation_ids_parsed'] += 1
                        if item.get('reference_set_covered') is not None:
                            counter['item_reference_set_covered'] += int(item['reference_set_covered'])
                for item in items:
                    item.update({'sample_id': row['sample_id'], 'operation': op, 'condition': label,
                                 'task_kind': row['task_kind'], 'language': row['language'], 'stratum': row['stratum']})
                    item_file.write(json.dumps(item, ensure_ascii=False) + '\n')
                    item_count += 1
    summary = {'status': 'complete', 'split': 'candidate_validation', 'post_hoc_exploratory': True,
               'response_count': response_count, 'judge_item_count': item_count,
               'groups': [{'operation': a, 'condition': b, 'group_type': c, 'group_value': d, 'counts': dict(sorted(v.items()))}
                          for (a, b, c, d), v in sorted(group.items())],
               'cost_from_original_metrics': cost,
               'limitations': ['Reference agreement is not independent verification.',
                               'Natural-language evidence and reasoning adequacy remain unreviewed.',
                               'Conservative parsing leaves ambiguous content unresolved.',
                               'Code outcomes reuse previous finite tests; no generated code is executed here.',
                               'Raw formats and existing predictions were observed before this protocol.']}
    (DEST / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    result_manifest = {'protocol_sha256': sha(PROTOCOL), 'scorer_sha256': sha(Path(__file__)),
                       'data_manifest_sha256': sha(SOURCE / 'data/manifest.json'), 'sources': sources,
                       'output_sha256': {p.name: sha(p) for p in (DEST / 'responses.jsonl', DEST / 'judge_items.jsonl', DEST / 'summary.json')}}
    (DEST / 'manifest.json').write_text(json.dumps(result_manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print('REASSESSMENT_COMPLETE', json.dumps({'responses': response_count, 'judge_items': item_count, 'destination': str(DEST)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

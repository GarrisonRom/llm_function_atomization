#!/usr/bin/env python3
"""Collect traceable natural decision/comparison candidates from existing data.

No new reference is generated and no source validation/test answer is read.
Keyword routing is deliberately not treated as semantic or license review.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import re
import sys
import unicodedata

import pyarrow.parquet as pq

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
import build_function_process_candidates_v0_2 as common

DEST = ROOT / 'data/processed/gradient_process_candidates/v0.7_natural_decision_review'
STAGE = DEST.with_name(DEST.name + '.partial')
SEED = 'natural-decision-candidates-20261119-v0.1'
PROMPT_CUE = re.compile(r'(?i)\b(?:choose|choosing|choice|decid(?:e|ing)|compar(?:e|ison)|pros and cons|trade.?off|recommend|which.{0,60}(?:better|prefer|should|suitable))\b|比较|选择|取舍|哪个.*(?:好|适合)')
OPTIONS_CUE = re.compile(r'(?i)\b(?:options|alternatives|candidates|approaches|plans|strategies|solutions|choices|between|pros and cons|versus|vs\.?)\b|方案|选项')
REASON_CUE = re.compile(r'(?i)\b(?:because|however|although|whereas|instead|pros|cons|option|depends|consider|trade.?off)\b|因为|但是|如果|优点|缺点')
EXCLUDE_CUE = re.compile(r'(?i)\b(?:multiple[ -]choice|which of the following|exam question|algebra|quadratic|solve the equation|math problem|puzzle|riddle)\b|选择题|考试题|数学题|脑筋急转弯')
PROTECTED = (
    'data/processed/functional_atoms/v0.9.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.10.1/master/candidate_validation.jsonl',
    'data/processed/functional_atoms/v0.9.1/final_test/requests.jsonl',
    'data/processed/functional_atoms/v0.10.2/final_test/requests.jsonl',
    'data/processed/gradient_process_candidates/v0.2_human_feedback_review/candidate_validation.jsonl.gz',
)


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def key(text):
    return hashlib.sha256(norm(text).encode('utf8')).hexdigest()


def eligible(prompt, answer):
    if not isinstance(prompt, str) or not isinstance(answer, str):
        return False
    head = prompt[:500]
    return (80 <= len(prompt) <= 4000 and 150 <= len(answer) <= 5000
            and bool(PROMPT_CUE.search(head)) and bool(OPTIONS_CUE.search(head))
            and bool(REASON_CUE.search(answer)) and not EXCLUDE_CUE.search(prompt))


def base(source, prompt, answer, origin, language, group, metadata):
    return {'schema_version': 'natural_decision_review_v0.1', 'sample_id': source['sample_id'],
            'operation': 'choose', 'candidate_subtask': 'natural_comparison_or_decision_keyword_candidate',
            'source': source, 'source_group': group, 'source_metadata': metadata,
            'input': {'original_user_request': prompt}, 'reference': {'original_response': answer},
            'language_field': language,
            'quality': {'semantic_review': 'not_reviewed', 'ready_for_training': False,
                        'reference_origin': origin, 'rights_review': 'not_independently_reviewed'},
            'limitations': ['Keyword match does not establish that options, constraints, elimination, or a correct decision are present.',
                            'Original response may be wrong, unsupported, incomplete, or influenced by other models.']}


def oasst_rows(hashes):
    directory = ROOT / 'data/raw/oasst1'
    path = next((directory / 'data').glob('train-*.parquet'))
    hashes[str(path.relative_to(ROOT))] = sha_file(path)
    columns = ['message_id', 'parent_id', 'message_tree_id', 'text', 'role', 'lang', 'rank',
               'synthetic', 'review_result', 'deleted', 'labels']
    rows = pq.read_table(path, columns=columns).to_pylist()
    by_id = {r['message_id']: r for r in rows}
    for row in rows:
        if (row['role'] != 'assistant' or row['synthetic'] is True or row['deleted'] is True
                or row['review_result'] is False or row['rank'] not in (0, None)):
            continue
        parent = by_id.get(row['parent_id'])
        if (not parent or parent['role'] != 'prompter' or parent['parent_id'] is not None
                or parent['synthetic'] is True or parent['deleted'] is True):
            continue
        labels = row.get('labels') or {}
        pii = dict(zip(labels.get('name') or [], labels.get('value') or [])).get('pii')
        if pii is not None and pii > 0:
            continue
        prompt, answer = parent['text'], row['text']
        if not eligible(prompt, answer):
            continue
        sid = 'oasst1:train:' + row['message_id']
        source = {'sample_id': sid, 'dataset_id': 'OpenAssistant/oasst1',
                  'revision': 'fdf72ae0827c1cda404aff25b6603abec9e3399b',
                  'url': 'https://huggingface.co/datasets/OpenAssistant/oasst1',
                  'source_file': str(path.relative_to(ROOT)), 'source_split': 'train',
                  'source_message_id': row['message_id'], 'parent_message_id': parent['message_id'],
                  'declared_license': 'Apache-2.0'}
        yield base(source, prompt, answer, 'source_flag_not_synthetic_not_independently_verified',
                   parent['lang'], row['message_tree_id'],
                   {'source_rank': row['rank'], 'source_review_result': row['review_result'],
                    'source_synthetic_flag': row['synthetic'], 'source_pii_label': pii})


def dolly_rows(hashes):
    path = ROOT / 'data/raw/dolly_15k/databricks-dolly-15k.jsonl'
    hashes[str(path.relative_to(ROOT))] = sha_file(path)
    with path.open(encoding='utf8') as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            prompt, answer = row['instruction'], row['response']
            if not eligible(prompt, answer):
                continue
            sid = f'dolly15k:source:{i}'
            source = {'sample_id': sid, 'dataset_id': 'databricks/databricks-dolly-15k',
                      'revision': 'bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a',
                      'url': 'https://huggingface.co/datasets/databricks/databricks-dolly-15k',
                      'source_file': str(path.relative_to(ROOT)), 'source_row_index': i,
                      'source_split': 'unsplit_original', 'declared_license': 'CC BY-SA 3.0'}
            record = base(source, prompt, answer, 'human_written_according_to_source_card', 'en',
                          'dolly:' + str(i), {'source_category': row['category']})
            record['input']['original_context'] = row['context']
            yield record


def ultrachat_rows(hashes):
    directory = ROOT / 'data/raw/ultrachat_200k/data'
    for path in sorted(directory.glob('train_sft-*.parquet')):
        hashes[str(path.relative_to(ROOT))] = sha_file(path)
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=['prompt_id', 'messages']):
            for row in batch.to_pylist():
                messages = row['messages']
                if len(messages) >= 2 and messages[0]['role'] == 'user' and messages[1]['role'] == 'assistant':
                    prompt, answer = messages[0]['content'], messages[1]['content']
                    if eligible(prompt, answer):
                        sid = 'ultrachat:train_sft:' + row['prompt_id'] + ':turn0'
                        source = {'sample_id': sid, 'dataset_id': 'HuggingFaceH4/ultrachat_200k',
                                  'revision': '8049631c405ae6576f93f445c6b8166f76f5505a',
                                  'url': 'https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k',
                                  'source_file': str(path.relative_to(ROOT)), 'source_row_index': index,
                                  'source_split': 'train_sft', 'declared_license': 'MIT (dataset card)'}
                        yield base(source, prompt, answer, 'source_model_generated', 'und',
                                   'ultrachat:' + row['prompt_id'], {'source_prompt_id': row['prompt_id']})
                index += 1
        print('SOURCE_SCANNED', path.name, flush=True)


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('refusing to overwrite decision candidate or staging directory')
    hashes = {}
    rows = list(oasst_rows(hashes)) + list(dolly_rows(hashes)) + list(ultrachat_rows(hashes))
    for source_dir in ('oasst1', 'dolly_15k', 'ultrachat_200k'):
        source_root = ROOT / 'data/raw' / source_dir
        metadata = json.loads((source_root / 'SOURCE.json').read_text(encoding='utf8'))
        if metadata.get('status') != 'complete':
            raise ValueError('source download is not complete: ' + source_dir)
        expected = {str((source_root / item['path']).relative_to(ROOT)): item['sha256']
                    for item in metadata['files']}
        for name, actual in hashes.items():
            if name.startswith('data/raw/' + source_dir + '/') and expected.get(name) != actual:
                raise ValueError('source checksum mismatch: ' + name)
    ids = set()
    index = defaultdict(set)
    for i, row in enumerate(rows):
        if row['sample_id'] in ids:
            raise ValueError('duplicate sample id')
        ids.add(row['sample_id'])
        for text in row['input'].values():
            if isinstance(text, str) and len(norm(text)) >= 40:
                index[key(text)].add(i)
    protected = set()
    protected_hashes = {}
    for name in PROTECTED:
        path = ROOT / name
        protected_hashes[name] = sha_file(path)
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt', encoding='utf8') as f:
            for line in f:
                item = json.loads(line)
                for text in common.project_strings(item.get('input', {})):
                    if len(norm(text)) >= 40:
                        protected.update(index.get(key(text), ()))
        print('PROTECTED_REQUESTS_SCANNED', name, 'hits', len(protected), flush=True)
    # Whole exact input groups share a split, including across upstream datasets.
    blocked_keys = {key(rows[i]['input']['original_user_request']) for i in protected}
    STAGE.mkdir(parents=True)
    counts = Counter()
    by_split = defaultdict(list)
    quarantine = []
    for row in rows:
        group_key = key(row['input']['original_user_request'])
        row['content_group'] = 'exact_request_sha256:' + group_key
        if group_key in blocked_keys:
            row['candidate_split'] = 'quarantined_protected_exact_input_overlap'
            quarantine.append(row)
        else:
            split_num = int(hashlib.sha256((SEED + group_key).encode('utf8')).hexdigest()[:8], 16) % 10
            row['candidate_split'] = 'candidate_validation' if split_num == 0 else 'candidate_train'
            by_split[row['candidate_split']].append(row)
        counts[row['candidate_split'] + '/' + row['source']['dataset_id']] += 1
    files = {}
    for split in ('candidate_train', 'candidate_validation', 'quarantined_protected_exact_input_overlap'):
        selected = quarantine if split.startswith('quarantined') else by_split[split]
        path = STAGE / (split + '.jsonl.gz')
        with gzip.open(path, 'wt', encoding='utf8', newline='\n') as out:
            for row in selected:
                out.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
        files[path.name] = {'records': len(selected), 'bytes': path.stat().st_size, 'sha256': sha_file(path)}
    samples = sorted(by_split['candidate_train'], key=lambda r: hashlib.sha256((SEED + r['sample_id']).encode()).hexdigest())
    counter = Counter()
    with (STAGE / 'candidate_train_review_examples.jsonl').open('x', encoding='utf8') as out:
        for row in samples:
            source = row['source']['dataset_id']
            if counter[source] >= 4:
                continue
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            counter[source] += 1
    manifest = {'status': 'unreviewed_keyword_routed_decision_candidates',
                'created_utc': datetime.now(timezone.utc).isoformat(), 'seed': SEED,
                'source_files_sha256': hashes, 'protected_input_files_sha256': protected_hashes,
                'counts': dict(sorted(counts.items())), 'files': files,
                'limitations': ['Original source response and prompt are preserved; no project reference generation.',
                    'Source-specific human or model-generated origins differ; OASST synthetic flag is not an independent provenance guarantee.',
                    'Keyword matches include general comparisons and may not contain specific candidates, constraints or an actual choice.',
                    'Project validation/final request exact matches are quarantined; paraphrases and translations may still overlap.',
                    'Candidate validation is a research development split, not an independent final test.',
                    'Licenses, factual correctness, cited evidence and applicable source rights need further review.']}
    (STAGE / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    STAGE.rename(DEST)
    print('DECISION_CANDIDATES_COMPLETE', json.dumps(dict(counts), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

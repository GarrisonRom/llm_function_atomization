#!/usr/bin/env python3
"""Create a source-addressed Parquet review overlay, never a training set.

Only the 13 already-indexed train/development/review candidate files are in
scope. Keep protected tests closed. Mechanical leads are review priorities,
not semantic judgments, and direct observations are linked only after the
original input and reference match the reviewed copy exactly.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import shutil
import time
import traceback

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/data_audits'
INDEX = BASE / 'full_candidate_row_index_20261121_v0_2'
OUT = BASE / 'candidate_review_overlay_20261121_v0_2'
RESERVE = 35 * 1024**3
BATCH = 8192


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def lines(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf8')
    os.replace(tmp, path)


def payload(row):
    return (row.get('prompt') if 'prompt' in row else row.get('input'),
            row.get('target') if 'target' in row else row.get('reference'))


def load_review_candidates():
    """Return candidate review links; input+target comparison happens later."""
    candidates = defaultdict(list)
    for folder, kind in [
        ('expanded_source_direct_review_20261121_v0_1', 'expanded'),
        ('anli_rationale_direct_review_20261121_v0_1', 'anli'),
        ('process_source_direct_review_20261121_v0_1', 'expanded'),
    ]:
        directory = BASE / folder
        manifest = load(directory / 'manifest.json')
        selected_path = directory / 'selected_records.jsonl'
        reviews_path = directory / 'reviews.jsonl'
        if sha(selected_path) != manifest['selection_sha256'] or sha(reviews_path) != manifest['reviews_sha256']:
            raise ValueError('review selection or review digest mismatch: ' + folder)
        reviews = {row['sample_id']: row for row in lines(reviews_path)}
        for selected in lines(selected_path):
            original = selected['original_record']
            sid = original['sample_id']
            if sid not in reviews:
                raise ValueError('no observation for selected record: ' + sid)
            pool = selected['stratum']['pool'] if kind == 'expanded' else selected['lead']['pool']
            wanted_line = None if kind == 'expanded' else selected['lead']['source_line']
            ref = (BASE / folder / 'reviews.jsonl').relative_to(ROOT).as_posix() + '#' + sid
            candidates[(pool, sid)].append({'original': original, 'wanted_line': wanted_line, 'reference': ref})
    return candidates


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free < RESERVE + 2 * 1024**3:
        raise RuntimeError('less than 37 GiB available before output')
    OUT.mkdir(parents=True)
    started = time.monotonic()
    state = {'status': 'verifying_inputs', 'rows': 0}
    save(OUT / 'status.json', state)
    try:
        index_manifest = load(INDEX / 'manifest.json')
        index_path = INDEX / 'record_index.jsonl.gz'
        if sha(index_path) != index_manifest['record_index_sha256']:
            raise ValueError('record index digest mismatch')
        sources = {x['pool']: x for x in index_manifest['sources']}
        if len(sources) != len(index_manifest['sources']):
            raise ValueError('duplicate pool')
        flags, expected_ids = defaultdict(set), {}
        input_hashes = {'record_index.jsonl.gz': sha(index_path)}

        def add(key, sid, flag):
            if key in expected_ids and expected_ids[key] != sid:
                raise ValueError('different sample IDs for one pool/line')
            expected_ids[key] = sid
            flags[key].add(flag)

        for name, flag in [
            ('function_contract_leads_20261121_v0_1', 'mechanical_contract_lead'),
            ('coedit_preservation_leads_20261121_v0_1', 'coedit_number_or_negation_lead'),
            ('anli_rationale_leads_20261121_v0_1', 'anli_rationale_lexical_lead'),
        ]:
            folder = BASE / name
            m = load(folder / 'manifest.json')
            p = folder / 'leads.jsonl.gz'
            digest = sha(p)
            if digest != m['leads_sha256']:
                raise ValueError('lead digest mismatch: ' + name)
            input_hashes[name + '/leads.jsonl.gz'] = digest
            for row in lines(p):
                if row['pool'] not in sources or row['source_path'] != sources[row['pool']]['path']:
                    raise ValueError('lead source mismatch: ' + name)
                if row.get('source_sha256') and row['source_sha256'] != sources[row['pool']]['sha256']:
                    raise ValueError('lead source digest mismatch: ' + name)
                add((row['pool'], row['source_line']), row['sample_id'], flag)

        quarantine = BASE / 'candidate_cross_split_quarantine_20261121_v0_1'
        qm = load(quarantine / 'manifest.json')
        qpath = quarantine / 'quarantine_records_by_group.jsonl.gz'
        if sha(qpath) != qm['files_sha256'][qpath.name]:
            raise ValueError('quarantine digest mismatch')
        input_hashes['quarantine_records_by_group.jsonl.gz'] = sha(qpath)
        for row in lines(qpath):
            add((row['pool'], row['source_line']), row['sample_id'], 'existing_cross_split_quarantine')

        reviews = load_review_candidates()
        review_positions = defaultdict(list)
        # Discover exact source positions. A repeated sample ID is never assumed unique.
        for row in lines(index_path):
            key = (row['pool'], row['sample_id'])
            if key in reviews:
                for item in reviews[key]:
                    if item['wanted_line'] is None or item['wanted_line'] == row['source_line']:
                        review_positions[row['pool']].append((row['source_line'], row['sample_id'], item))

        linked = defaultdict(list)
        review_result = Counter()
        for pool, positions in review_positions.items():
            source = sources[pool]
            path = ROOT / source['path']
            if sha(path) != source['sha256']:
                raise ValueError('review source digest mismatch: ' + pool)
            by_line = defaultdict(list)
            for line, sid, item in positions:
                by_line[line].append((sid, item))
            opener = gzip.open if path.suffix == '.gz' else open
            with opener(path, 'rt', encoding='utf8') as f:
                for number, line in enumerate(f, 1):
                    if number not in by_line:
                        continue
                    actual = json.loads(line)
                    for sid, item in by_line[number]:
                        if actual.get('sample_id') == sid and payload(actual) == payload(item['original']):
                            linked[(pool, number)].append(item['reference'])
                            review_result['input_and_reference_exact'] += 1
                        else:
                            review_result['mismatch_not_linked'] += 1
                    if number == max(by_line):
                        break
        review_result['selected_review_records'] = sum(len(v) for v in reviews.values())
        review_result['located_candidate_occurrences'] = sum(len(v) for v in review_positions.values())

        schema = pa.schema([
            ('pool', pa.string()), ('source_path', pa.string()), ('source_sha256', pa.string()),
            ('source_line', pa.int64()), ('sample_id', pa.string()), ('split_as_recorded', pa.string()),
            ('operation_as_recorded_json', pa.string()), ('source_dataset_as_recorded', pa.string()),
            ('declared_license_as_recorded', pa.string()), ('source_language_as_recorded', pa.string()),
            ('recorded_group_keys', pa.list_(pa.string())), ('canonical_input_representation_sha256', pa.string()),
            ('target_kind', pa.string()), ('contains_replacement_character', pa.bool_()),
            ('review_leads', pa.list_(pa.string())), ('existing_cross_split_quarantine', pa.bool_()),
            ('direct_observation_references', pa.list_(pa.string())),
            ('historical_review_link_type', pa.string()), ('historical_review_observation_count', pa.int32()),
            ('semantic_status', pa.string()), ('rights_status', pa.string()),
            ('eligible_for_training', pa.bool_()), ('eligible_for_final_test', pa.bool_()),
        ])
        counts, per_pool, seen_keys = Counter(), defaultdict(Counter), set()
        writer = None
        active_pool = None
        buffer = []

        def flush():
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema), row_group_size=BATCH)
                buffer.clear()

        for row in lines(index_path):
            pool, number = row['pool'], row['source_line']
            if pool not in sources or row['source_path'] != sources[pool]['path'] or row['source_sha256'] != sources[pool]['sha256']:
                raise ValueError('index source does not agree with manifest')
            if pool != active_pool:
                if writer is not None:
                    flush()
                    writer.close()
                if pool in seen_keys:
                    raise ValueError('pool records are not contiguous')
                seen_keys.add(pool)
                active_pool = pool
                writer = pq.ParquetWriter(OUT / (pool + '.parquet'), schema, compression='zstd', use_dictionary=True)
            key = (pool, number)
            if key in expected_ids and expected_ids[key] != row['sample_id']:
                raise ValueError('lead/quarantine sample ID mismatch')
            lead_set = sorted(flags.pop(key, set()))
            refs = sorted(linked.pop(key, []))
            history = row.get('historical_direct_review_link') or {}
            history_exact = (history.get('match_type') == 'exact_input_target_text_sha256'
                             and int(history.get('observation_count') or 0) > 0)
            semantic = ('direct_observation_unadjudicated' if refs or history_exact else 'pending')
            is_q = 'existing_cross_split_quarantine' in lead_set
            entry = {
                'pool': pool, 'source_path': row['source_path'], 'source_sha256': row['source_sha256'],
                'source_line': number, 'sample_id': row['sample_id'], 'split_as_recorded': row['split'],
                'operation_as_recorded_json': json.dumps(row['operation_as_recorded'], ensure_ascii=False, sort_keys=True),
                'source_dataset_as_recorded': row.get('source_dataset'),
                'declared_license_as_recorded': row.get('declared_license'),
                'source_language_as_recorded': row.get('source_language_field'),
                'recorded_group_keys': row['recorded_group_keys'],
                'canonical_input_representation_sha256': row.get('canonical_input_representation_sha256'),
                'target_kind': row['target_kind'],
                'contains_replacement_character': row['contains_unicode_replacement_character'],
                'review_leads': lead_set, 'existing_cross_split_quarantine': is_q,
                'direct_observation_references': refs,
                'historical_review_link_type': history.get('match_type'),
                'historical_review_observation_count': int(history.get('observation_count') or 0),
                'semantic_status': semantic, 'rights_status': 'not_cleared',
                'eligible_for_training': False, 'eligible_for_final_test': False,
            }
            buffer.append(entry)
            counts['rows'] += 1
            per_pool[pool]['rows'] += 1
            for label, yes in [('existing_cross_split_quarantine', is_q), ('any_mechanical_lead', bool(lead_set)),
                               ('exact_direct_observation', semantic != 'pending'),
                               ('replacement_character', entry['contains_replacement_character'])]:
                if yes:
                    counts[label] += 1
                    per_pool[pool][label] += 1
            if len(buffer) >= BATCH:
                flush()
            if counts['rows'] % 100000 == 0:
                if shutil.disk_usage(ROOT).free < RESERVE:
                    raise RuntimeError('35 GiB disk reserve reached')
                state.update(status='writing', rows=counts['rows'], pool=pool)
                save(OUT / 'status.json', state)
                print(json.dumps(state), flush=True)
        if writer is not None:
            flush()
            writer.close()
        if flags or linked:
            raise ValueError('some lead or review positions did not occur in the index')
        if counts['rows'] != index_manifest['rows'] or seen_keys != set(sources):
            raise ValueError('row or pool coverage mismatch')
        if counts['existing_cross_split_quarantine'] != qm['unique_pool_record_positions']:
            raise ValueError('quarantine count mismatch')
        outputs = {}
        for pool in sorted(sources):
            path = OUT / (pool + '.parquet')
            rows = pq.ParquetFile(path).metadata.num_rows
            if rows != per_pool[pool]['rows']:
                raise ValueError('Parquet row count mismatch: ' + pool)
            outputs[path.name] = {'rows': rows, 'bytes': path.stat().st_size, 'sha256': sha(path)}
        result = {
            'status': 'candidate_review_overlay_complete_not_semantically_approved',
            'created_utc': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': round(time.monotonic() - started, 1), 'counts': dict(counts),
            'by_pool': {k: dict(v) for k, v in sorted(per_pool.items())},
            'review_linkage': dict(review_result), 'input_sha256': input_hashes,
            'index_manifest_sha256': sha(INDEX / 'manifest.json'),
            'quarantine_manifest_sha256': sha(quarantine / 'manifest.json'),
            'script_sha256': sha(Path(__file__)), 'outputs': outputs,
            'limitations': [
                '13 previously indexed candidate files only; no protected or final test content is read.',
                'All rows remain unapproved for training and final testing; this is an index overlay, not a cleaned dataset.',
                'Applying existing quarantine in this overlay does not modify the source data or unrelated builders.',
                'Mechanical leads are not errors; no lead is not semantic approval.',
                'Direct observations are single-assistant opinions, not independent adjudication or full reference repair.',
                'Candidate pools and historical versions can overlap; row counts are not distinct sample counts.',
                'No per-record legal permission is inferred from source license declarations.',
                'Near-duplicate, paraphrase, translation, external evidence and privacy checks remain incomplete.',
            ],
        }
        save(OUT / 'manifest.json', result)
        save(OUT / 'status.json', result)
        print('COMPLETE ' + json.dumps({'counts': counts, 'review_linkage': review_result}), flush=True)
    except BaseException as exc:
        state.update(status='failed_or_interrupted', error=str(exc), traceback=traceback.format_exc())
        save(OUT / 'status.json', state)
        raise


if __name__ == '__main__':
    main()

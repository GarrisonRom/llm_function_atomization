#!/usr/bin/env python3
"""Locate mechanically checkable review leads across the v0.6 SFT set.

No flag establishes semantic correctness or accepts/rejects a training item.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'tmp/semantic_audit_remote_inputs_20261120/data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/candidate_train.jsonl.gz'
SOURCE_MANIFEST = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration/manifest.json'
DEST = ROOT / 'outputs/data_audits/sft_training_structural_leads_20261120_v0_1'
QUOTED = re.compile(r'"([^"\n]{8,160})"|“([^”\n]{8,160})”')
SCOPE = re.compile(r'(?i)\b(?:riddle|riddles|brain teaser|math problem|mathematics problem)\b|谜语|謎語|猜谜|猜謎|脑筋急转弯|腦筋急轉彎|数学题|數學題')
NEGATIVE_COMPARISON = re.compile(r'(?i)\b(?:does not|doesn\x27t|did not|didn\x27t|fails to|failed to)\s+(?:mention|include|provide|contain|address)\b')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def main():
    manifest = json.loads(SOURCE_MANIFEST.read_text(encoding='utf8'))
    if sha(SOURCE) != manifest['selection']['candidate_train']['sha256']:
        raise ValueError('source hash mismatch')
    out, counts, seen = [], Counter(), set()
    with gzip.open(SOURCE, 'rt', encoding='utf8') as f:
        for row in map(json.loads, f):
            sid = row['sample_id']
            if sid in seen:
                raise ValueError('duplicate sample id')
            seen.add(sid)
            prompt, target = row['prompt'], row['target']
            prompt_norm = norm(prompt)
            absent = []
            for m in QUOTED.finditer(target):
                quote = m.group(1) or m.group(2)
                if norm(quote) not in prompt_norm:
                    absent.append({'target_start': m.start(), 'target_end': m.end(),
                                   'quoted_text': quote, 'literal_match_in_prompt': False})
            scope = [m.group(0) for m in SCOPE.finditer(prompt)]
            negative = [m.group(0) for m in NEGATIVE_COMPARISON.finditer(target)]
            odd_ticks = bool(target.count('`') % 2)
            signals = {'quoted_fragments_absent_from_prompt': absent,
                       'riddle_or_math_keyword_leads': scope,
                       'negative_comparison_claims': negative,
                       'odd_number_of_backticks': odd_ticks}
            op = row['operation']
            counts['records'] += 1
            counts['operation/' + op] += 1
            for key, value in signals.items():
                if value:
                    counts['records_with/' + key] += 1
                    counts['operation_with/' + op + '/' + key] += 1
            out.append({'sample_id': sid, 'operation_as_used': op,
                        'source_language_as_declared': row.get('source_language_field'),
                        'context_group': row['context_group'], 'signals': signals,
                        'semantic_review_status': 'not_reviewed_by_this_script'})
    if len(out) != manifest['selection']['candidate_train']['rows']:
        raise ValueError('source row count mismatch')
    DEST.mkdir(parents=True, exist_ok=False)
    with (DEST / 'review_leads.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False, separators=(',', ':')) + '\n')
    result = {'status': 'mechanical_leads_only_not_semantic_approval',
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_sha256': sha(SOURCE), 'source_manifest_sha256': sha(SOURCE_MANIFEST),
              'script_sha256': sha(Path(__file__).resolve()), 'leads_sha256': sha(DEST / 'review_leads.jsonl'),
              'counts': dict(sorted(counts.items())),
              'rules': {'quoted_fragments': 'straight or curly double quotes, 8–160 characters, compared after NFKC/casefold/space normalization',
                        'odd_backticks': 'number of literal backtick characters modulo two',
                        'riddle_or_math': SCOPE.pattern, 'negative_comparison': NEGATIVE_COMPARISON.pattern},
              'limitations': [
                  'Absent quotation can be a valid paraphrase, external source, or description rather than a literal citation.',
                  'A matching quotation can still be misinterpreted; lack of flags does not mean the reference is correct.',
                  'Keyword scope signals and backtick parity have false positives and miss many errors.',
                  'Counts are whole records in a single selected SFT set, not population error or quality rates.',
              ]}
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    print('STRUCTURAL_LEADS_CREATED', len(out), json.dumps(result['counts'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

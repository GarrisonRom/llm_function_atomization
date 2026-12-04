from collections import Counter, defaultdict
from pathlib import Path
import gzip
import hashlib
import json

root = Path('/root/autodl-tmp/llm_function_atomization')
old = root/'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
source = root/'data/processed/gradient_process_candidates/v0.4_helpsteer_sft_views_review/candidate_validation.jsonl.gz'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


source_manifest = json.loads((source.parent/'manifest.json').read_text(encoding='utf8'))
old_manifest = json.loads((old/'manifest.json').read_text(encoding='utf8'))
if sha(source) != source_manifest['files'][source.name]['sha256']:
    raise ValueError('development candidate checksum mismatch')
used = set()
for split in ('candidate_train', 'candidate_validation'):
    path = old/(split+'.jsonl.gz')
    if sha(path) != old_manifest['selection'][split]['sha256']:
        raise ValueError('previous selection checksum mismatch: '+split)
    with gzip.open(path, 'rt', encoding='utf8') as f:
        used.update(json.loads(line)['context_group'] for line in f)
rows = Counter()
groups = defaultdict(set)
forms = defaultdict(set)
skips = Counter()
with gzip.open(source, 'rt', encoding='utf8') as stream:
    for line in stream:
        x = json.loads(line)
        if x['context_group'] in used:
            skips['previous_v06_context'] += 1
            continue
        if not x['selection_flags'].get('has_selected_target'):
            skips['no_selected_target'] += 1
            continue
        op, domain = x['operation'], x['source_domain']
        if op not in {'produce','judge','choose','change'}:
            raise ValueError('unexpected operation')
        rows[(op,str(domain))] += 1
        groups[(op,str(domain))].add(x['context_group'])
        forms[x['context_group']].add(op)
print(json.dumps({
    'status':'existing_development_candidate_metadata_only_not_final_test',
    'source_path':str(source.relative_to(root)),
    'source_sha256':source_manifest['files'][source.name]['sha256'],
    'previous_input_sha256':{split:old_manifest['selection'][split]['sha256']
                             for split in ('candidate_train','candidate_validation')},
    'previous_v06_groups_excluded':len(used),
    'rows_by_operation_domain':{'/'.join(k):v for k,v in sorted(rows.items())},
    'distinct_recorded_groups_by_operation_domain':{'/'.join(k):len(v) for k,v in sorted(groups.items())},
    'groups_any_operation':len(forms),
    'groups_with_all_four_operations':sum(len(v)==4 for v in forms.values()),
    'skips':dict(skips),
    'limitations':['Existing development candidates, not a fresh blind final test.',
      'Metadata checks only; references, task fitness, truth, language and grouping are not certified.',
      'Only v0.6 exact context groups excluded; other project exposure and semantic duplicates remain to be checked.',
      'One source and the source tasks are confounded with operation.',
      'No final-test references read.']}, ensure_ascii=True), flush=True)

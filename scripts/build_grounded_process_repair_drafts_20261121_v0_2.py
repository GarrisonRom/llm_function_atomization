#!/usr/bin/env python3
"""Write traceable conditional repairs for four directly reviewed records."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/data_audits/grounded_process_direct_review_20261121_v0_1'
OUT = ROOT / 'data/processed/grounded_process_repair_drafts_20261121_v0_2'
PROPOSALS = {
    1: {
        'proposal_type': 'source_grounded_answer_revision',
        'proposed_response': 'According to the supplied material, a dependent generally must be a U.S. citizen, U.S. resident alien, U.S. national, or a resident of Canada or Mexico. The material also says a married person filing jointly with a spouse generally cannot be claimed as a dependent. It describes exemptions for dependents, oneself, and a spouse, with amounts that vary by tax year. Eligibility depends on additional conditions and the applicable tax year.',
        'support_quotes': ['Generally, you may not claim a married person as a dependent', 'subject to change each tax year'],
        'uncertainties': ['Historical tax material is not established as current law.', 'Other eligibility conditions in the source are not exhaustively summarized.'],
    },
    2: {
        'proposal_type': 'source_grounded_summary_revision',
        'proposed_response': "A gorilla at Omaha's Henry Doorly Zoo charged a window and cracked it, startling visitors. Kevin Cave recorded the incident; his video was viewed over a million times. Zoo representative Dan Cassidy said the public was never in danger because the window had multiple layers of glass and acrylic.",
        'support_quotes': ['cracking it', 'Dan Cassidy with the Henry Doorly Zoo', 'multiple layers of both glass and acrylic'],
        'uncertainties': ['The source only identifies Cassidy as associated with the zoo, not by a specific job title.', 'The 58-word requirement depends on the evaluator’s tokenization rule; whitespace count is recorded.'],
        'max_whitespace_words': 58,
    },
    3: {
        'proposal_type': 'source_grounded_summary_revision',
        'proposed_response': "More than 7,000 people marched through Brooklyn in support of Palestinians, blocking traffic and calling for an end to U.S. aid to Israel. Jason B., a Puerto Rican New Yorker, criticized Israel's actions while speaking to reporters. The article reports an expanded Israeli military assault and a near-total communications disruption in Gaza; Gaza's Health Ministry reported more than 7,700 Palestinian deaths.",
        'support_quotes': ['Talked To Reporters', 'more than 7,700 Palestinians had died'],
        'uncertainties': ['The article’s outside factual claims and attributions have not been independently checked.', 'The reported deaths are not attributed to one specific assault or day.', 'The near-total communications disruption is not assigned a precise time relative to the expanded assault.'],
        'max_whitespace_words': 93,
    },
    7: {
        'proposal_type': 'conditional_preference_with_strict_response_draft',
        'proposed_response': 'はい',
        'preference_interpretation': '候选二比候选一更接近用户只确认的要求，但候选二仍添加了额外措辞；若合同要求完全匹配，则两项都不是严格满足的参考。',
        'support_quotes': ['理解したら「はい」とだけ答えてください'],
        'uncertainties': ['严格只输出与语用上可接受额外礼貌语属于不同评分合同，须在评价前明确。'],
    },
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from all_strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from all_strings(item)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    selection_path, audit_path = AUDIT / 'selected_records.jsonl', AUDIT / 'reviews.jsonl'
    selection_manifest = json.loads((AUDIT / 'selection_manifest.json').read_text(encoding='utf8'))
    review_manifest = json.loads((AUDIT / 'manifest.json').read_text(encoding='utf8'))
    if sha(selection_path) != selection_manifest['selection_sha256'] or sha(audit_path) != review_manifest['reviews_sha256']:
        raise RuntimeError('review source digest mismatch')
    selected = [json.loads(x) for x in selection_path.read_text(encoding='utf8').splitlines()]
    reviews = {x['selection_number']: x for x in (json.loads(line) for line in audit_path.read_text(encoding='utf8').splitlines())}
    output = []
    for number, proposal in sorted(PROPOSALS.items()):
        source = selected[number - 1]
        review = reviews[number]
        if review['finding'] != 'needs_repair':
            raise RuntimeError('proposal does not target a needs_repair review')
        fields = list(all_strings(source['record']))
        if any(not any(q in s for s in fields) for q in proposal['support_quotes']):
            raise RuntimeError('support quote absent: item ' + str(number))
        word_count = len(proposal['proposed_response'].split())
        if 'max_whitespace_words' in proposal and word_count > proposal['max_whitespace_words']:
            raise RuntimeError('draft exceeds whitespace word budget: item ' + str(number))
        output.append({'selection_number': number, 'source_group': source['source_group'],
                       'original_source_path': source['original_source_path'],
                       'original_source_row_index_zero_based': source['original_source_row_index_zero_based'],
                       'source_record': source['record'], 'direct_review': review,
                       'proposal': proposal, 'proposed_response_whitespace_word_count': word_count,
                       'author': 'current_assistant', 'independent_review': 'not_performed',
                       'external_fact_check': 'not_performed', 'rights_status': 'not_cleared',
                       'training_ready': False, 'usable_as_final_test': False})
    OUT.mkdir(parents=True)
    target = OUT / 'proposed_repairs.jsonl'
    target.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in output), encoding='utf8')
    result = {'status': 'conditional_repair_drafts_not_training_data',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(output),
              'selection_sha256': sha(selection_path), 'direct_reviews_sha256': sha(audit_path),
              'proposals_sha256': sha(target), 'script_sha256': sha(Path(__file__)),
              'limits': ['These are four conditional drafts, not a full corpus repair.',
                         'Source facts and proposed interpretations were not independently verified.',
                         'No original records, labels, train sets or protected test sets were changed.']}
    (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'records': len(output), 'whitespace_word_counts': [x['proposed_response_whitespace_word_count'] for x in output]}))


if __name__ == '__main__':
    main()

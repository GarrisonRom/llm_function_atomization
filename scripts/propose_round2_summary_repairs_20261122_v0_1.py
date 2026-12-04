#!/usr/bin/env python3
"""Draft evidence-linked summaries without modifying the reference dataset."""
from datetime import datetime, timezone
from pathlib import Path
import json
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
REVIEW = ROOT / 'outputs/data_audits/ai_semantic_review_round2_remaining_20261122_v0_1'
OUT = ROOT / 'data/processed/ai_review_summary_repair_drafts_20261122_v0_1'

# Proposed wording and supporting excerpts were selected by the same assistant.
DRAFTS = {
    382: ("Arab League finance ministers recommended sanctions against Syria, including flight restrictions and asset freezes; foreign ministers were due to consider the proposal on Sunday. Syrian state media criticized the measures, while an opposition group said 29 civilians were killed on Saturday; CNN could not independently verify reports from either side.",
          ['finance ministers recommended Saturday', 'foreign ministers from the regional alliance will meet at 11 a.m. Sunday', 'all assets belonging to the Syrian government and its officials would be frozen', 'at least 29 civilians', 'CNN cannot independently verify reports from either side']),
    392: ("Jason Dinant is changing his diet and exercise routine in pursuit of six-pack abs, eating 16 egg whites and about 1¼ pounds of meat a day. Dietitian Jim White says the diet can help with that goal but suggests less protein and more healthy fats and fruit.",
          ['16 hard-boiled egg whites, one and a quarter pound of meat', 'you can definitely get a six-pack with this diet', 'add more fat', 'add fruits to the diet', 'cuts back his egg whites to six']),
    395: ("The page introduces the day's CNN Student News program, including Olympics security, the Rosetta spacecraft, One World Trade Center and a teenager helping her community. It links to a transcript and daily curriculum and invites feedback.",
          ['terrorist threats surrounding the upcoming Olympic Games', 'European spacecraft', 'tallest building in the U.S.', 'a teenager who\'s making a positive impact in her world', 'Click here to access the transcript', 'a printable version of the Daily Curriculum', 'leave us comments about today\'s program']),
    398: ("Authorities say four people were killed in two shootings in upstate New York, and police arrested Frank Garcia, a former hospital worker who knew the victims. Another woman was wounded; two teenagers at the second scene were not injured.",
          ['shot and killed four people', 'Frank Garcia, 34, was arrested Saturday afternoon', 'Garcia knew all four victims', 'Another woman was wounded', 'The teens were not wounded']),
    404: ("Cameroonian troops and allied security services freed German citizen Robert Nitsch Eberhard, who had been held by Boko Haram for six months, Cameroon's president said. The president did not say how, when or where the rescue took place; Eberhard thanked those who helped him survive.",
          ['have freed a German man who was held for six months', 'Robert Nitsch Eberhard', 'He did not detail how, when or where the rescue operation took place', 'He said he was grateful to all those who worked to secure his release']),
}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if BASE['digest'](BASE['SAMPLE']) != BASE['SAMPLE_SHA']:
        raise ValueError('frozen sample hash mismatch')
    manifest = json.loads((REVIEW / 'review_manifest.json').read_text(encoding='utf-8'))
    reviews_file = REVIEW / 'reviews.jsonl'
    if BASE['digest'](reviews_file) != manifest['outputs']['reviews.jsonl']:
        raise ValueError('review hash mismatch')
    reviews = {r['round2_review_item']: r for r in map(json.loads, reviews_file.read_text(encoding='utf-8').splitlines())}
    samples = {r['review_item']: r for r in map(json.loads, BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
    drafts = []
    for item, (proposed, quotes) in DRAFTS.items():
        r, review = samples[item], reviews[item]
        z = r['record']
        assert z['function_id'] == 'summarization_given_material' and review['review']['status'] == 'issue'
        assert all(q in z['input']['material'] for q in quotes), item
        drafts.append({'round2_review_item': item, 'sample_id': r['sample_id'],
                       'source_path': r['source_path'], 'source_sha256': r['source_sha256'],
                       'source_line_1based': r['source_line_one_based'],
                       'reference_pointer': '/reference/output_text',
                       'original_value': z['reference']['output_text'], 'proposed_value': proposed,
                       'source_evidence': [{'pointer': '/input/material', 'quote': q} for q in quotes],
                       'reason': review['review']['finding'],
                       'review_status': 'draft_same_ai_reviewer_not_independent',
                       'automatic_application': False, 'approval_for_training_or_test': False})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.summary_repair_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        BASE['write_jsonl'](stage / 'proposed_repairs.jsonl', drafts)
        result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'draft_count': len(drafts),
                  'sample_sha256': BASE['digest'](BASE['SAMPLE']),
                  'review_manifest_sha256': BASE['digest'](REVIEW / 'review_manifest.json'),
                  'script_sha256': BASE['digest'](Path(__file__)),
                  'proposed_repairs_sha256': BASE['digest'](stage / 'proposed_repairs.jsonl'),
                  'limits': ['Drafts by the same assistant that identified the issues; no independent review.',
                             'No raw reference has been changed; no training/test approval.',
                             'Rights, privacy, and scoring contract remain unresolved.']}
        (stage / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'drafts': len(drafts), 'automatic_application': False}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Record two evidence-linked AI repairs found in the duplicate sample."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'outputs/data_audits/candidate_duplicate_ai_sample_20261122_v0_1/sampled_groups.jsonl'
OUT=ROOT/'data/processed/duplicate_sample_semantic_repairs_20261122_v0_1'
EXPECTED='4728ac7e3ab1adc9561516726ca88525859606a0e986b0c8941c6b0fb9460140'


def digest(p):return sha256(p.read_bytes()).hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if digest(SAMPLE)!=EXPECTED:raise ValueError('sample hash mismatch')
    groups=[json.loads(x) for x in SAMPLE.read_text(encoding='utf-8').splitlines()]
    edits=[]
    for item in (34,35):
        g=groups[item-1];records=[r['record'] for r in g['records']]
        if g['kind']!='same_input_same_contract' or records[0]['input']!=records[1]['input'] or records[0]['reference']!=records[1]['reference']:
            raise ValueError('sample duplicate assumptions changed')
        z=records[0];material=z['input']['material'];old=z['reference']['output_text']
        if item==34:
            evidence=['killed at least 20 people Friday night, according to a hospital.',
                      'At least two people survived','started around 10 p.m.',
                      'within a half-hour','the cause of the fire was not known']
            replacement=('A fire at a karaoke bar and discotheque in Medan, Indonesia, killed at least 20 people, '
                         'according to a hospital. At least two people survived. A fire official said the blaze '
                         'started around 10 p.m., was extinguished within half an hour, and its cause was unknown.')
            reason='The old summary omitted the reported deaths, the central consequence of this short article.'
        else:
            evidence=['formerly the finance chief at Bernard Madoff\'s investment advisory business']
            if old.count('fiance chief')!=1:raise ValueError('expected typo absent')
            replacement=old.replace('fiance chief','finance chief')
            reason='Correct the finance/fiance typo using the role explicitly stated in the article.'
        if any(x not in material for x in evidence):raise ValueError('evidence quotation missing')
        edits.append({'sample_item':item,'input_hash_sha256':g['group_sha256'],
            'source_identities':g['identities'],'target_json_pointer':'/reference/output_text',
            'original':old,'replacement':replacement,'input_evidence_quotes':evidence,'reason':reason,
            'reviewer':'same_assistant_as_data_repair','independent_review':False,
            'status':'evidence_linked_ai_repair_no_human_review'})
    OUT.mkdir(parents=True)
    target=OUT/'patches.jsonl'
    target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in edits),encoding='utf-8')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'sample_sha256':EXPECTED,
      'script_sha256':digest(Path(__file__)),'patches_sha256':digest(target),'patches':len(edits),
      'limits':['The same AI reviewer proposed and checked the changes.',
                'These two repairs do not establish the semantic quality of other records.']}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'patches':len(edits),'sha256':manifest['patches_sha256']}))


if __name__=='__main__':main()

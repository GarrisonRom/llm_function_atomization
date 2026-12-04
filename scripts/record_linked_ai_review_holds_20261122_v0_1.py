#!/usr/bin/env python3
"""Review specific linked records using source identifiers and supplied evidence."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'outputs/data_audits/real_training_ai_review_sample_20261122_v0_1/sampled_records.jsonl'
REVIEW=ROOT/'outputs/data_audits/real_training_ai_semantic_review_20261122_v0_1'
LINKS=ROOT/'outputs/data_audits/real_review_recorded_group_overlap_20261122_v0_1'
OUT=ROOT/'outputs/data_audits/linked_real_ai_review_20261122_v0_1'
SELECTED={(32,54651),(35,54658),(36,54687),(37,54751),(50,1145743)}
NOTES={
 32:'同一原始主张与同一摘要被组装为 s2；引用的 s3 仍只描述骨量和血管，未直接说明成熟成骨细胞维持。',
 35:'同一原始主张与同一摘要被组装进逐项核对；仅 s2 没有明确 Aire 表达，需联合 s0 或其他合适依据。',
 36:'同一原始主张与同一摘要被组装进逐项核对；s3 的不依赖上游激酶不能直接证明去磷酸化状态。',
 37:'同一原始主张与同一摘要被组装进逐项核对；s2-s3 描述 RHBDL4，未建立其与所称 signal peptide peptidase 等同。',
 50:'同材料问题中 A 为 Wayne Huizenga，B 为 H. Wayne Huizenga founded AutoNation；两者都得到材料支持。原始 A 单选不应视为唯一正确选择。'}


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    lm=json.loads((LINKS/'manifest.json').read_text(encoding='utf-8'))
    rm=json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf-8'))
    if digest(SAMPLE)!=lm['sample_sha256'] or digest(SAMPLE)!=rm['sample_sha256']:
        raise ValueError('sample hash mismatch')
    if digest(LINKS/'matches.jsonl')!=lm['matches_sha256'] or digest(REVIEW/'reviews.jsonl')!=rm['outputs']['reviews.jsonl']:
        raise ValueError('link or review hash mismatch')
    parents={x['review_item']:x for x in map(json.loads,SAMPLE.read_text(encoding='utf-8').splitlines())}
    parent_reviews={x['review_item']:x for x in map(json.loads,(REVIEW/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    matches=[x for x in map(json.loads,(LINKS/'matches.jsonl').read_text(encoding='utf-8').splitlines())
             if (x['review_item'],x['matching_source_line_one_based']) in SELECTED]
    if len(matches)!=len(SELECTED):raise ValueError('selected link count mismatch')
    by_path={}
    for m in matches:by_path.setdefault(m['matching_source_path'],{})[m['matching_source_line_one_based']]=m
    reviews=[];holds=[]
    for path,positions in by_path.items():
        source=ROOT/path;expected={m['matching_source_sha256'] for m in positions.values()}
        if len(expected)!=1 or digest(source)!=next(iter(expected)):raise ValueError('source hash mismatch')
        found=set()
        with source.open(encoding='utf-8') as f:
            for line_no,line in enumerate(f,1):
                if line_no not in positions:continue
                m=positions[line_no];p=m['review_item'];parent=parents[p]['record'];z=json.loads(line);found.add(line_no)
                if z['sample_id']!=m['matching_sample_id'] or parent_reviews[p]['review']['status']!='issue':
                    raise ValueError('source link mismatch '+str(line_no))
                if p in (32,35,36,37):
                    refs=[x for x in z['reference']['items'] if x.get('source_sample_id')==parent['sample_id']]
                    if len(refs)!=1:raise ValueError('expected exactly one linked reference')
                    ref=refs[0];cs=[x for x in z['input']['candidate_response'] if x['item_id']==ref['item_id']]
                    mats=[x for x in z['input']['materials'] if x['material_id']==ref['material_id']]
                    if (len(cs)!=1 or len(mats)!=1 or cs[0]['text']!=parent['input']['claim']
                        or ref['label']!=parent['reference']['label'] or ref['evidence_sets']!=parent['reference']['evidence_sets']
                        or mats[0]['sentences']!=parent['input']['sentences']):
                        raise ValueError('linked item/material differs '+str(line_no))
                    detail={'linked_item_id':ref['item_id'],'source_sample_id':ref['source_sample_id'],
                            'candidate_text':cs[0]['text'],'label':ref['label'],'evidence_sets':ref['evidence_sets']}
                else:
                    if z['input']['material']!=parent['input']['material'] or z['input']['question']!=parent['input']['question']:
                        raise ValueError('linked choice context differs')
                    candidates={c['id']:c['text'] for c in z['input']['candidates']}
                    if candidates!={'A':'Wayne Huizenga','B':'H. Wayne Huizenga founded AutoNation.'} or z['reference']['answer_id']!='A':
                        raise ValueError('unexpected choice candidates')
                    if 'Founded by H. Wayne Huizenga in 1996' not in z['input']['material']:
                        raise ValueError('missing evidence')
                    detail={'candidate_texts':candidates,'source_answer_id':'A',
                            'evidence_quote':'Founded by H. Wayne Huizenga in 1996',
                            'suggested_acceptable_answer_ids':['A','B']}
                identity={'parent_review_item':p,'source_path':path,'source_sha256':next(iter(expected)),
                          'source_line_1based':line_no,'sample_id':z['sample_id'],'operation':z['operation'],
                          'source_dataset_id':z['source']['dataset_id']}
                reviews.append({**identity,'review':{'status':'issue','finding':NOTES[p],'item_check':detail,
                              'recommended_action':'暂缓该组合记录，修订合同或证据并复核'},
                              'reviewer':'current_assistant_single_ai_reviewer',
                              'approval_for_training_or_test':False})
                holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','parent_review_item')}
                             | {'review_status':'issue','reason':NOTES[p],'action':'hold_pending_resolution'})
        if found!=set(positions) or digest(source)!=next(iter(expected)):raise ValueError('incomplete source scan')
    reviews.sort(key=lambda r:r['parent_review_item']);holds.sort(key=lambda r:r['parent_review_item'])
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.linked_ai_review_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        for name,content in (('reviews.jsonl',reviews),('semantic_hold_keys.jsonl',holds)):
            (stage/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in content),encoding='utf-8')
        summary={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'targeted_linked_ai_review_not_independent_not_training_approval',
          'sample_sha256':digest(SAMPLE),'parent_review_manifest_sha256':digest(REVIEW/'review_manifest.json'),
          'link_manifest_sha256':digest(LINKS/'manifest.json'),'script_sha256':digest(Path(__file__)),
          'review_count':len(reviews),'hold_count':len(holds),
          'counts_by_operation':dict(Counter(r['operation'] for r in reviews)),
          'outputs':{n:digest(stage/n) for n in ('reviews.jsonl','semantic_hold_keys.jsonl')},
          'limits':['Purposefully selected linked examples, not another random sample.',
                    'One AI reviewer; preserved input equality does not independently prove semantic correctness.',
                    'All other linked records remain leads, not automatically wrong.',
                    'No source data, training set or scoring contract changed.']}
        (stage/'review_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'review_count':len(reviews),'hold_count':len(holds),'counts_by_operation':summary['counts_by_operation']},ensure_ascii=False))


if __name__=='__main__':main()

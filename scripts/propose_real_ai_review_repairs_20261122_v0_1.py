#!/usr/bin/env python3
"""Save evidence-linked repair proposals for issues in a frozen AI review."""
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'outputs/data_audits/real_training_ai_review_sample_20261122_v0_1/sampled_records.jsonl'
REVIEW=ROOT/'outputs/data_audits/real_training_ai_semantic_review_20261122_v0_1'
OUT=ROOT/'data/processed/real_ai_review_repair_proposals_20261122_v0_1'
EXPECTED_SAMPLE='1de878c7834db9e27697060bf5020a7c287b287144b024558255e0e34bd3bb5a'

# Each proposal preserves the original record; different contracts can admit
# different acceptable outputs. Evidence strings are checked only for presence.
PROPOSALS=[
 {'item':2,'kind':'reference_text','pointer':'/reference/edited_text',
  'proposal':'james stirling (april 22, 1692–december 5, 1770) was a Scottish mathematician.',
  'evidence':'was an important scottish mathematician',
  'reason':'删除评价词并修复冠词；保留人物与日期。其他可接受措辞不受此草案限制。'},
 {'item':4,'kind':'reference_text','pointer':'/reference/edited_text',
  'proposal':'Around the world, mortgages are the most common way of purchasing one’s own housing.',
  'evidence':'mortgages mean the most common way of purchasing your own housing',
  'reason':'恢复购买和自有住房关系；不额外核实原陈述的外部事实。'},
 {'item':6,'kind':'reference_text','pointer':'/reference/edited_text',
  'proposal':'For a Member State that has no railway system and no immediate prospect of having one, the obligation to transpose and implement this Directive would be disproportionate and pointless.',
  'evidence':'no immediate prospect of having one',
  'reason':'保留无近期前景、条件语气和指令实施两个动作。'},
 {'item':16,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'allowed_outcome':'neither_is_adequate','reason':'A omits the hash implementation and leaves list_of_data undefined; B supplies no working example.'},
  'evidence':'small but functional Python example',
  'reason':'建议在允许拒选的合同下同时指出两个候选未满足功能示例要求；此项需要改变原有二选一任务和评分器。'},
 {'item':18,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'allowed_outcome':'neither_is_adequate','reason':'Neither candidate establishes a fixed-length type; List[int] alone does not encode length three.'},
  'evidence':'unknown number of values',
  'reason':'可以记录相对偏好，但若要求解决类型问题，不能把被选回答当作完整正确答案；需要允许拒选。'},
 {'item':19,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'allowed_outcome':'insufficient_information','reason':'Employment duration and income alone do not establish whether compensation is unfair; farmers and farmworkers are not automatically identical.'},
  'evidence':'earns between $5,000 and $7,499 annually',
  'reason':'建议新合同允许证据不足并在候选中提供该选项；不是只改现有 A/B 标签。'},
 {'item':24,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'if_strict_location_phrase':['A'],'if_full_sentence_also_allowed':['A','B'],
              'reason':'Both answers give kitchen, while A is a location word and B is a full sentence.'},
  'evidence':'Answer should be a word/phrase',
  'reason':'在模型回答前固定严格格式或允许完整句两种不同评分合同。'},
 {'item':32,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'conditional_label':'insufficient','caveat':'Only under a new three-way material-only contract; bone mass and vasculature are not direct evidence of mature osteoblast maintenance.'},
  'evidence':'lower trabecular and cortical bone mass',
  'reason':'原题只有支持或反驳；建议增加不足以判断的状态，不能仅凭缺证据将其标为反驳。'},
 {'item':35,'kind':'reference_evidence','pointer':'/reference/evidence_sets',
  'proposal':[['s0','s2']],
  'evidence':'regulated the cellularity of mTEC',
  'reason':'s2 提供 RANKL/RANK 与 mTEC 关系；s0 提供 autoimmune regulator 表达。需复核两句联合是否足以覆盖 development。'},
 {'item':36,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'conditional_label':'insufficient','caveat':'The cited sentence states kinase-independent synergistic activation, not directly a dephosphorylated AMPK state.'},
  'evidence':'independent of upstream kinases',
  'reason':'建议补直接证据或增设证据不足类别；未对真实生化结论下断言。'},
 {'item':37,'kind':'contract_and_reference','pointer':'/reference',
  'proposal':{'conditional_label':'insufficient','caveat':'The supplied evidence names RHBDL4; it does not establish that the named signal peptide peptidase is the same protein.'},
  'evidence':'RHBDL4 cleaves single-spanning and polytopic',
  'reason':'需要核对所涉蛋白身份或增加可支持该蛋白的证据；原二类任务需相应修改。'},
 {'item':38,'kind':'reference_text','pointer':'/reference/output_text',
  'proposal':'Tourism Queensland received more than 34,000 applications for a six-month island caretaker post paying $100,000. The shortlist has been reduced to 50 and will be narrowed to 11. The final selection process will take place on Hamilton Island in May, and the job begins in July.',
  'evidence':'The final selection process will take place on Hamilton Island',
  'reason':'去掉材料未明说的面试方式，保留申请人数、职位、筛选与时间。'},
 {'item':39,'kind':'reference_text','pointer':'/reference/output_text',
  'proposal':'Cheryl Cwele, the wife of South Africa’s state security minister, was sentenced to 12 years in prison for drug dealing, authorities said. She was convicted alongside an accomplice. Opposition parties called for minister Siyabonga Cwele to resign.',
  'evidence':'sentenced Friday to 12 years in prison for drug dealing',
  'reason':'恢复刑期和罪名；将共同判刑改为材料明确的共同定罪。'},
 {'item':50,'kind':'reference_label','pointer':'/reference/label','proposal':'non_hallucinated',
  'evidence':'Founded by H. Wayne Huizenga in 1996',
  'reason':'在只依据提供材料的合同下，回答中“创立 AutoNation”有明确支持；保留原来源标签与修订记录。'},
]


def digest(path):return sha256(path.read_bytes()).hexdigest()


def texts(obj):
    if isinstance(obj,str):yield obj
    elif isinstance(obj,list):
        for v in obj:yield from texts(v)
    elif isinstance(obj,dict):
        for v in obj.values():yield from texts(v)


def get_pointer(obj,pointer):
    for part in pointer.lstrip('/').split('/'):
        obj=obj[part.replace('~1','/').replace('~0','~')]
    return obj


def main():
    if OUT.exists():raise FileExistsError(OUT)
    rm=json.loads((REVIEW/'review_manifest.json').read_text(encoding='utf-8'))
    if digest(SAMPLE)!=EXPECTED_SAMPLE or digest(REVIEW/'reviews.jsonl')!=rm['outputs']['reviews.jsonl']:
        raise ValueError('sample or review hash mismatch')
    samples={r['review_item']:r for r in map(json.loads,SAMPLE.read_text(encoding='utf-8').splitlines())}
    reviews={r['review_item']:r for r in map(json.loads,(REVIEW/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    rows=[]
    for p in PROPOSALS:
        i=p['item'];r=samples[i];z=r['record'];review=reviews[i]
        if review['review']['status']!='issue':raise ValueError('proposal is not linked to issue '+str(i))
        if not any(p['evidence'] in s for s in texts(z['input'])):raise ValueError('missing evidence '+str(i))
        original=get_pointer(z,p['pointer'])
        rows.append({'review_item':i,'sample_id':r['sample_id'],'source_path':r['source_path'],
          'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
          'operation':z['operation'],'kind':p['kind'],'target_json_pointer':p['pointer'],
          'original':original,'proposed':p['proposal'],'input_evidence_quote':p['evidence'],
          'reason':p['reason'],'status':'draft_by_same_ai_reviewer_not_applied_or_approved',
          'requires_scoring_contract_change':p['kind']=='contract_and_reference',
          'independent_semantic_review':False})
    if len({r['review_item'] for r in rows})!=len(rows):raise ValueError('duplicate proposal')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.real_ai_repairs_',dir=OUT.parent) as tmp:
        stage=Path(tmp);target=stage/'proposed_repairs.jsonl'
        target.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'proposals_only_no_data_or_contract_changed','sample_sha256':EXPECTED_SAMPLE,
          'review_manifest_sha256':digest(REVIEW/'review_manifest.json'),'script_sha256':digest(Path(__file__)),
          'proposal_count':len(rows),'contract_change_count':sum(r['requires_scoring_contract_change'] for r in rows),
          'proposed_repairs_sha256':digest(target),
          'limits':['Same AI reviewed and proposed repairs; no independent verification.',
                    'Presence of quoted evidence does not establish that a proposed answer is semantically correct.',
                    'Conditional labels require changing the task and scoring contract before evaluation.',
                    'Original source and training data remain unchanged; no rights/privacy/split approval.']}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'proposal_count':len(rows),'contract_change_count':manifest['contract_change_count']},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Record a second scoped reading of draft repairs by the same AI reviewer."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]
PROPOSALS=ROOT/'data/processed/real_ai_review_repair_proposals_20261122_v0_1'
SAMPLE=ROOT/'outputs/data_audits/real_training_ai_review_sample_20261122_v0_1/sampled_records.jsonl'
OUT=ROOT/'outputs/data_audits/real_ai_repair_recheck_20261122_v0_1'

# A second reading by the same assistant; it is not an independent reviewer.
CHECKS={
 2:('conditional_consistent','保留姓名、日期和数学家身份，去掉 important 并修正冠词；未审核外部事实或许可。'),
 4:('conditional_consistent','改写仍表达通过抵押贷款购买自有住房；没有加入额外因果或保证。'),
 6:('conditional_consistent','保留没有铁路、没有近期前景、假设性义务及 transpose/implement；未把前景变成确定预言。'),
 16:('hold','原任务强制选择两个候选之一；neither 作为新输出前必须改输入合同、候选和评分逻辑。'),
 18:('hold','两回答不解决固定长度类型并不自动决定相对偏好；若要求均不合格必须先增加拒选合同。'),
 19:('hold','需要先明确题目是判断材料蕴含还是真实世界公平性，并提供可选的证据不足状态。'),
 24:('hold','必须先固定短语是否为硬性格式；若完整句允许，两项都可接受，不能事后挑选合同。'),
 32:('hold','材料未直接覆盖成熟成骨细胞维持；原合同没有 insufficient，增设前不得替换二分类标签。'),
 35:('hold','s0 加 s2 补足表达对象，但 mTEC 细胞数量调节是否足以表述为发育仍需进一步审查；不能自动应用。'),
 36:('hold','不依赖上游激酶不必然等于去磷酸化；证据不足选项与新的评分范围须先确定。'),
 37:('hold','所引证据没有建立 RHBDL4 与 signal peptide peptidase 的同一性；需补依据或先定义不足状态。'),
 38:('conditional_consistent','修订稿只说最终遴选在岛上进行，没有再写面试；申请量、候选数、期限和薪资均有材料依据。'),
 39:('conditional_consistent','修订稿保留她因毒品犯罪被判 12 年，并将同伙关系限于共同定罪；未断言同伙判刑情况。'),
 50:('conditional_consistent','材料与回答均说 H. Wayne Huizenga 创立 AutoNation，在已给二分类合同下原幻觉标签不合适。'),
}


def digest(path):return sha256(path.read_bytes()).hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    manifest=json.loads((PROPOSALS/'manifest.json').read_text(encoding='utf-8'))
    if digest(PROPOSALS/'proposed_repairs.jsonl')!=manifest['proposed_repairs_sha256'] or digest(SAMPLE)!=manifest['sample_sha256']:
        raise ValueError('proposal or sample hash mismatch')
    samples={x['review_item']:x for x in map(json.loads,SAMPLE.read_text(encoding='utf-8').splitlines())}
    proposals=[json.loads(x) for x in (PROPOSALS/'proposed_repairs.jsonl').read_text(encoding='utf-8').splitlines()]
    if set(CHECKS)!={p['review_item'] for p in proposals}:raise ValueError('proposal coverage mismatch')
    rows=[]
    for p in proposals:
        i=p['review_item'];sample=samples[i];status,finding=CHECKS[i]
        if p['sample_id']!=sample['sample_id']:raise ValueError('sample id mismatch')
        if p['requires_scoring_contract_change'] and status!='hold':raise ValueError('contract change must remain held')
        rows.append({'review_item':i,'sample_id':p['sample_id'],'status':status,'finding':finding,
                     'reviewer':'same_current_assistant_second_reading',
                     'independent_review':False,'release_from_hold':False,'approval_for_training_or_test':False})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.repair_recheck_',dir=OUT.parent) as tmp:
        stage=Path(tmp);path=stage/'rechecks.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        summary={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'same_reviewer_scoped_recheck_only_no_release',
          'proposals_manifest_sha256':digest(PROPOSALS/'manifest.json'),'sample_sha256':digest(SAMPLE),
          'script_sha256':digest(Path(__file__)),'count':len(rows),
          'counts_by_status':dict(Counter(r['status'] for r in rows)),'rechecks_sha256':digest(path),
          'limits':['Same assistant as original review and proposals; not an independent or blinded assessment.',
                    'Conditional consistency applies only to aspects mentioned, not overall training approval.',
                    'Contract-change proposals and unclear evidence remain held.',
                    'No change to source records or hold flags.']}
        (stage/'manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'count':len(rows),'counts_by_status':summary['counts_by_status']},ensure_ascii=False))


if __name__=='__main__':main()

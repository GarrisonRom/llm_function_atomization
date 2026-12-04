#!/usr/bin/env python3
"""Record the same assistant's scoped review of a stratified duplicate sample."""
from collections import Counter
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
SAMPLE=ROOT/'outputs/data_audits/candidate_duplicate_ai_sample_20261122_v0_1/sampled_groups.jsonl'
OUT=ROOT/'outputs/data_audits/candidate_duplicate_ai_review_20261122_v0_1'
EXPECTED='4728ac7e3ab1adc9561516726ca88525859606a0e986b0c8941c6b0fb9460140'

COMMENTS={
 7:('conflicting_references','证据说基于 30 名评论者，支持“少于 35 条”的判断依赖评论者与评论数对应；另一标签反驳，继续暂缓。',['based on 30 critics']),
 8:('conflicting_references','按题目所给证据，1821 年被直接写明，支持标签与材料一致；这是材料内判断，不断言真实历史。',['founded in 1821']),
 9:('conflicting_references','材料明确为 75% 和 162 条评论，支持“少于 165 条”；同输入另一参考写反驳。',['75 % , based on 162 reviews']),
 10:('conflicting_references','主张年份为 1976，材料为 1973；按材料应反驳，同输入另一参考写支持。',['August 30 , 1973']),
 11:('different_summaries','两版摘要只差空格；本次不因此认定全文事实均已核实。',[]),
 12:('different_summaries','两版“亚利桑那州”表述不同，材料确有该州提起联邦诉讼；仍不等于对摘要其他句子完成全面审核。',['the state of Arizona filed a federal lawsuit']),
 13:('different_summaries','两版有 that/than 差异；材料说复合材料使飞机更轻，未看到摘要所写的铝，需复核额外比较。',['made mostly of composite materials']),
 14:('different_summaries','两版年龄为 33 和 32，材料写 32；两版都添加“自 2003 年在伊朗生活”，材料中未找到 2003。',['a smiling Saberi, 32']),
 28:('material_only_consistent','材料直接称其为 alternative rock band，所检标签支持与材料一致；未核实外部事实。',['American alternative rock band']),
 29:('material_only_consistent','材料称该电影为 American action comedy film，所检标签支持与材料一致；未核实外部事实。',['2010 American action comedy film']),
 30:('material_only_consistent','材料列出多个影视及舞台角色，反驳“未出演任何作品”；未核实外部事实。',['his stage role as Hamlet']),
 31:('material_only_consistent','材料写该电影为 2017 年电影，所检标签支持与材料一致；这不证明外部历史事实。',['is a 2017 British biographical film']),
 32:('duplicate_only','已核对该对任务和参考相同；未将整篇摘要标为全面语义通过。',[]),
 33:('duplicate_only','已核对该对任务和参考相同；未将整篇摘要标为全面语义通过。',[]),
 34:('ai_repaired','原摘要漏掉材料所述至少 20 人死亡；已写出有证据的替换摘要，同一 AI 复核。',['killed at least 20 people Friday night, according to a hospital.']),
 35:('ai_repaired','原摘要把 finance chief 写成 fiance chief，材料明确为 finance chief；已修正，同一 AI 复核。',["formerly the finance chief at Bernard Madoff's investment advisory business"]),
}


def digest(p):return sha256(p.read_bytes()).hexdigest()


def all_strings(obj):
    if isinstance(obj,str):yield obj
    elif isinstance(obj,list):
        for v in obj:yield from all_strings(v)
    elif isinstance(obj,dict):
        for v in obj.values():yield from all_strings(v)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if digest(SAMPLE)!=EXPECTED:raise ValueError('sample mismatch')
    groups=[json.loads(s) for s in SAMPLE.read_text(encoding='utf-8').splitlines()]
    if len(groups)!=35:raise ValueError('unexpected sample count')
    reviews=[];counts=Counter()
    for item,g in enumerate(groups,1):
        a,b=[x['record'] for x in g['records']]
        same_input=a['input']==b['input']
        same_contract=(a.get('reference')==b.get('reference') and
                       ('evaluation' in a)==('evaluation' in b) and a.get('evaluation')==b.get('evaluation'))
        if g['kind']=='same_input_same_contract' and not (same_input and same_contract):raise ValueError('unexpected same-contract group')
        if g['kind']=='same_input_different_contract' and not (same_input and not same_contract):raise ValueError('unexpected conflicting group')
        if g['kind']=='normalized_input_lead':
            if same_input:raise ValueError('normalized lead has equal inputs')
            label='normalized_review_lead'
            note='归一化后相同、原始输入不同；不能自动视为重复，保留差异供复核。'
            evidence=[]
        elif 15<=item<=27:
            text=a['input']['passage'];fn=a['function_id'];ref=a['reference']
            if fn=='choose_exact_quote_in_passage':
                options={x['id']:x['text'] for x in a['input']['candidates']}
                target=options[ref['answer_id']]
                if [k for k,v in options.items() if v in text]!=[ref['answer_id']]:raise ValueError('choice text mismatch')
            elif fn=='exact_quote_in_passage':
                target=a['input']['quote']
                if target not in text or ref['label']!='present':raise ValueError('quote presence mismatch')
            else:raise ValueError('unexpected literal control function')
            if any(text[s['start_char']:s['end_char']]!=target for s in ref['evidence_spans']):raise ValueError('span mismatch')
            label='literal_task_contract_checked';note='目标字符串及所列字符位置与材料一致；任务是字面匹配控制，不能代表复杂判断。'
            evidence=[target]
        else:
            label,note,evidence=COMMENTS[item]
        texts=list(all_strings(a['input']))
        if any(not any(q in t for t in texts) for q in evidence):raise ValueError('evidence missing '+str(item))
        row={'sample_item':item,'kind':g['kind'],'operation':g['operation'],'dataset':g['dataset'],
          'source_identities':g['identities'],'group_sha256':g['group_sha256'],
          'same_input':same_input,'same_complete_reference_and_evaluation':same_contract,
          'review_status':label,'finding':note,'input_evidence_quotes':evidence,
          'reviewer':'same_assistant_as_repair','independent_review':False}
        reviews.append(row);counts[label]+=1
    OUT.mkdir(parents=True)
    target=OUT/'reviews.jsonl'
    with target.open('w',encoding='utf-8',newline='\n') as f:
        for row in reviews:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'sample_sha256':EXPECTED,
      'script_sha256':digest(Path(__file__)),'reviews_sha256':digest(target),'counts':dict(counts),
      'limits':['Same AI reviewer as the repair; no independent review.',
                'The sample is stratified by kind, operation and source; it cannot estimate overall error rate.',
                'Pair equality and short evidence checks do not establish the correctness of all aspects of each record.']}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'counts':dict(counts),'reviews_sha256':manifest['reviews_sha256']},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Directly review a frozen batch; record mechanical checks separately."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT/'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1'


def r(status,scope,finding,anchors,action):
    return {'status':status,'review_scope':scope,'finding':finding,
            'anchors':[{'pointer':a,'quote':b} for a,b in anchors], 'recommended_action':action}


DIRECT={
1:r('issue','代码验证覆盖','修正的 min 对应规格，但六个给出的测试均由 y 分支决定，没有覆盖 x 分支和相等。',[('/input/specification','smaller of x'),('/reference/corrected_code','return min(')],'加入边界、相等和 x 分支测试；有限测试不证明完全正确。'),
2:r('issue','代码验证覆盖','修正的 min 对应规格，但六个给出的测试均由 y 分支决定，没有覆盖 x 分支和相等。',[('/input/specification','smaller of x'),('/reference/corrected_code','return min(')],'加入边界、相等和 x 分支测试。'),
22:r('issue','简化与保义','原句的 not believe ... for a second 强调完全不相信；参考变成在一秒钟内无法相信，可能改变断言与时间范围。',[('/input/instruction_and_text',"don't believe that for a second"),('/reference/edited_text',"For one second, I can't believe it")],'保留明确的不相信，例如 I do not believe that at all。'),
23:r('conditional','简化与保义','原文与参考均表示开始时他似乎没听到她，主要是时态和词序变化。',[('/input/instruction_and_text',"didn't appear to hear her at first"),('/reference/edited_text','At first he did not seem')],'允许其他语义相近且更简洁的改写。'),
24:r('defer','简化与时态','原句过去时 saw，参考变为 present perfect；do murder 表述也不自然，是否保持原句事件视角需核对。',[('/input/instruction_and_text','i saw somebody else commit the murder'),('/reference/edited_text',"I've seen someone else do murder")],'保留事件及时间指向，另给自然的简化版本。'),
25:r('defer','简化与保义','means of defeat 可能指打败对手的方式，也可能指自身被击败的方式；参考固定为后者。',[('/input/instruction_and_text','the means of defeat'),('/reference/edited_text','to be defeated that way')],'回查上下文并保留原句歧义，不能仅凭流畅确认。'),
26:r('issue','改写因果与范围','原句说融资组合未解决，因此私人资金占比高；参考的 lacking 可能同时支配后面的 high share，变成缺乏高占比。',[('/input/instruction_and_text','hence the share of private sources of finance is relatively high'),('/reference/edited_text','lacking sustainable mixed funding and therefore a relatively high share')],'改写为独立分句，明确私有来源占比高而不是缺乏。'),
27:r('defer','代码修改可验证性','latest TorchVision 模型取决于版本与导出清单；通配导入及清理逻辑是否保留旧公开 API 未在材料中给出。',[('/input/commit_description','latest TorchVision models'),('/reference/edited_code','from torchvision.models import *')],'补版本、目标模型及公共 API 测试；本次未运行项目。'),
28:r('issue','代码行为与提交合同','提交描述要求检查 distutils 是否已在 sys.modules，参考却检查 sys.path；两者不是同一容器。',[('/input/commit_description',"'distutils' is not already in sys.modules"),('/reference/edited_code',"if 'distutils' in sys.path:")],'暂缓参考，修复条件并在隔离环境中覆盖预导入与路径恢复行为。'),
29:r('conditional','阅读题选择','三段分别涉及绵羊、鱼与蝴蝶的研究，Nature 是给定选项中的可解释分类。',[('/input/question','Butterflies are disappearing'),('/input/candidates/3/text','Nature')],'这是辅助阅读题；不独立验证研究结论。'),
30:r('conditional','阅读题选择','材料称冰缩小后北极熊要游更远觅食，C 对应材料。',[('/input/question','Swimming hundreds of miles'),('/input/candidates/2/text','swim farther')],'限定为材料中的叙述及背景。'),
31:r('conditional','阅读题选择','材料说父母担心带来 bad luck，D 对应给定原因。',[('/input/question','afraid that he would bring bad luck'),('/input/candidates/3/text','afraid of bad luck')],'不把材料中的偏见当作事实背书。'),
32:r('issue','数量与推断','29,000,000 的约 30% 是全部法裔加拿大人约 8,700,000；材料只说多数居住魁北克，不能推为全部 870 万都住在那里。',[('/input/question','Most of the French-Canadians live in the province of Quebec'),('/input/candidates/3/text','8,700,000 French-Canadians')],'补充魁北克比例或将题目标为无法唯一确定。'),
33:r('conditional','偏好与理由','A 在沟通、信息、工作、文化等方面展开，B 较抽象；若标准为具体覆盖面，可条件性偏 A。',[('/input/candidates/0/text','Acceso a la información'),('/input/candidates/1/text','miedo y confusión')],'允许其他有依据的评价；外部社会影响未逐项查证。'),
34:r('issue','偏好多解','两个候选都说玩具无生命因而不喝水，B 更简短但 A 也完成主要回答；题目未定义唯一取舍标准。',[('/input/candidates/0/text','Toys are inanimate objects'),('/input/candidates/1/text','Toys do not drink water')],'允许并列，或提供明确且可辩护的风格标准。'),
35:r('conditional','逐字匹配','A 与材料中的句子一致，B 将 establish 拼成 eatablish。',[('/input/candidates/0/text','cannot establish that a product'),('/input/candidates/1/text','cannot eatablish')],'该任务只衡量精确字符匹配。'),
36:r('conditional','文本关系','材料写学生决定抵制考试；假设无论代价如何都要完成考试与这一决定存在冲突。',[('/input/premise','boycott different exams'),('/input/hypothesis','no matter the cost')],'保留同一批学生和同一考试的语境。'),
37:r('issue','文本关系与指代','金色大钟存在不排斥同一城镇里另有小餐车；假设也未明确说钟就是餐车。',[('/input/premise','A large, golden clock'),('/input/hypothesis','A small food cart')],'按文本可共存处理；若假设为同一对象，需补充指代合同。'),
38:r('conditional','文本关系','材料说男孩戴红帽，假设说男孩没有戴帽；同一人和时点下矛盾。',[('/input/premise','wearing a red hat'),('/input/hypothesis','not wearing a hat')],'记录同一人及时点的前提。'),
39:r('issue','证据指代','证据只称 the film 有 101 条评论，截取内容未明确说这部片就是 Blindspotting。',[('/input/claim','Blindspotting'),('/input/evidence','the film has an approval rating')],'补回来源上下文中的片名；否则不应仅据该截取材料断言支持。'),
40:r('conditional','证据充分性','材料支持两人同意挽救比赛，但未提及死亡愿望；整句按严格合同信息不足合理。',[('/input/claim',"fulfilling Bonnar 's Death Wish"),('/input/evidence','agreed to save the card')],'分开标注已支持的部分及缺失的部分。'),
41:r('issue','证据与类型','证据称 miniseries 而未给出标题；miniseries 本身是 series 的一种，无法由此反驳主张。',[('/input/evidence','The miniseries'),('/input/claim','The Night Of is a TV series'),('/reference/label','refuted')],'补足片名及媒介证据；现有材料不足以支持 refuted。'),
42:r('issue','证据指代与类别','材料只说两家俱乐部统治苏格兰足球，没有明确 Celtic 的指代，足球活动也不自动排除同名篮球俱乐部。',[('/input/claim','Celtic F. C.'),('/input/evidence','The two clubs')],'补足球队身份与判定合同；现有材料不足以直接反驳。'),
43:r('conditional','摘要与依据','材料称 IOC 委员会建议格斗和举重之外不设体重分级，参考对应这一威胁原因。',[('/input/material','there should not be weight category events'),('/reference/output_text','only combat sports and weightlifting')],'需要完整经过时，可补充理事会推翻该建议。'),
44:r('conditional','材料问答','材料直接称红色普遍关联 danger and warning，参考相符。',[('/input/passage','association with danger and warning'),('/reference/output_text','danger and warning')],'只核对所给材料，不验证其外部历史或科学解释。'),
45:r('defer','年份与事件','材料把 A Kind of Alaska 称作 1985 play，但题目问 performed 时间；作品年份不一定唯一限定每次演出的年份。',[('/input/passage','a 1985 play'),('/input/question','When was'),('/reference/output_text','1985')],'明确题目问创作、首演或特定演出时间并补证据。'),
46:r('issue','输入清洁与多语问答','段落夹带 data-parsoid HTML 标签；材料中 1981 年的改组可作为答案线索，但标签会污染输入。',[('/input/passage',"<b data-parsoid="),('/reference/output_text','1981年')],'保留原始文本，审慎清理 HTML 并重算坐标；再复核日文语义。'),
47:r('conditional','多语材料问答','日文材料写全长 242km，问题询问拉恩河全长，参考对应。',[('/input/passage','全長242km'),('/reference/output_text','242km')],'限定为材料内答案，不声称外部地理数据已核实。'),
48:r('issue','摘要完整性与指代','参考说 That much pot 却没有交代本次查获 743 磅大麻，使摘要脱离原文后缺乏指代与核心事件。',[('/input/material','743 pounds of pot'),('/reference/output_text','That much pot')],'补查获数量与油罐车藏匿等核心事件，保留警方归因。'),
49:r('defer','摘要与来源一致性','文章正文称比赛记作 1-0 或 1-1，图片说明又提到 0-0；参考采用三种比分，来源内部存在差异。',[('/input/material','either 1-0 wins or 1-1 draws'),('/reference/output_text','1-0, 1-1 or 0-0')],'保留来源内部冲突，必要时查规则或原始报道。'),
}


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def resolve(obj,p):
    for part in p.lstrip('/').split('/'):
        part=part.replace('~1','/').replace('~0','~')
        obj=obj[int(part)] if isinstance(obj,list) else obj[part]
    return obj


def mechanical(rec,n):
    inp=rec['input']; ref=rec['reference']; problems=[]; detail={}
    if 3<=n<=7:
        source,old,new=inp['original_text'],inp['old_text'],inp['replacement']
        sp=ref['original_span']; a,b=sp['start_char'],sp['end_char']
        detail={'old_occurrences':source.count(old),'span_matches':source[a:b]==old==sp['text'],
                'exact_replacement':ref['output_text']==source[:a]+new+source[b:]}
        if detail['old_occurrences']!=1 or not detail['span_matches'] or not detail['exact_replacement']:
            problems.append('exact_redaction_mismatch')
    elif 8<=n<=14:
        case=inp['case']; fields=case['fields']; lim=case['limits']
        specs=[(fields['cost'],'<=',lim['maximum_cost']),
               (fields['minimum'],'>=',lim['minimum_requirement']),
               (fields['maximum'],'<=',lim['maximum_requirement'])]
        actual={x['candidate_id']:x for x in ref['candidate_assessments']}
        expected_status={}; eligible=[]
        for c in case['candidates']:
            cid=c['id']; checks=[]
            for field,op,limit in specs:
                value=c[field]; passed=None if value is None else (value<=limit if op=='<=' else value>=limit)
                checks.append({'field':field,'observed':value,'operator':op,'limit':limit,'passes':passed})
            status='ineligible' if any(x['passes'] is False for x in checks) else ('unknown' if any(x['passes'] is None for x in checks) else 'eligible')
            expected_status[cid]=status
            if status=='eligible':eligible.append((c[fields['cost']],cid))
            if cid not in actual or actual[cid]['checks']!=checks or actual[cid]['status']!=status:
                problems.append('candidate_checks_or_status:'+cid)
        if set(actual)!=set(expected_status):problems.append('candidate_set_mismatch')
        if 'unknown' in expected_status.values():decision,reason=None,'insufficient_data'
        elif not eligible:decision,reason=None,'no_eligible_candidate'
        else:decision,reason=min(eligible)[1],'lowest_cost_eligible_then_id'
        if ref['decision']!=decision or ref['abstain']!=(decision is None) or ref['reason']!=reason:
            problems.append('decision_or_reason_mismatch')
        detail={'expected_candidate_statuses':expected_status,'expected_decision':decision,'expected_reason':reason}
    else:
        candidates={c['id']:c for c in inp['case']['candidates']}
        claims={x['item_id']:x['text'] for x in inp['candidate_response']}
        observed=[]
        for item in ref['items']:
            claim=claims[item['item_id']]
            match=re.fullmatch(r'Candidate ([A-Z]) has ([a-z_]+) equal to (-?\d+)\.',claim)
            if not match:problems.append('unparsed_claim:'+item['item_id']);continue
            cid,field,number=match.groups(); number=int(number); value=candidates[cid][field]
            if value is None:problems.append('unhandled_missing_value:'+item['item_id']);continue
            label='supported' if value==number else 'contradicted'
            evidence={'candidate_id':cid,'field':field,'observed':value}
            expected_explanation=f'The table reports {cid}.{field} as {value}; the claim states {number}.'
            if item['label']!=label or item['evidence']!=evidence or item['explanation']!=expected_explanation:
                problems.append('claim_reference_mismatch:'+item['item_id'])
            observed.append({'item_id':item['item_id'],'expected_label':label,'expected_evidence':evidence})
        if set(claims)!={x['item_id'] for x in ref['items']}:problems.append('claim_set_mismatch')
        detail={'checked_claims':observed}
    return {'status':'mechanical_issue' if problems else 'mechanical_match_only',
            'review_scope':'有限规则检查', 'finding':'仅核验给定字符串或合成字段合同；不等于语义质量或训练许可审核。',
            'problems':problems,'mechanical_checks':detail,'anchors':[],
            'recommended_action':'保留为合成或精确替换辅助任务；来源、权利及广泛语义质量另审。'}


def main():
    source=DIR/'selected_records.jsonl'; m=json.loads((DIR/'selection_manifest.json').read_text(encoding='utf-8'))
    if digest(source)!=m['selected_sha256']:raise ValueError('sample mismatch')
    rows=[json.loads(x) for x in source.read_text(encoding='utf-8').splitlines()]
    if len(rows)!=49:raise ValueError('unexpected row count')
    out=DIR/'reviews.jsonl'; holds=DIR/'semantic_hold_keys.jsonl'; manifest=DIR/'review_manifest.json'
    if any(p.exists() for p in (out,holds,manifest)):raise FileExistsError('output exists')
    results=[]; held=[]; counts=defaultdict(Counter); anchors=0
    for row in rows:
        n=row['direct_review_item']; rec=row['record']
        review=mechanical(rec,n) if 3<=n<=21 else DIRECT[n]
        for a in review['anchors']:
            if not isinstance(resolve(rec,a['pointer']),str) or a['quote'] not in resolve(rec,a['pointer']):
                raise ValueError(f'item {n} invalid quote: {a}')
            anchors+=1
        result={'direct_review_item':n,'round2_review_item':row['review_item'],'pool':row['pool'],
                'source_path':row['source_path'],'source_sha256':row['source_sha256'],
                'source_line_1based':row['source_line_one_based'],'sample_id':row['sample_id'],
                'operation':rec['operation'],'source_dataset_id':(rec.get('source') or {}).get('dataset_id'),
                'review':review,'rights_status':'not_decided_by_this_review',
                'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False}
        results.append(result); counts[row['pool']+'/'+rec['operation']][review['status']]+=1
        if review['status'] in ('issue','defer','mechanical_issue'):
            held.append({k:result[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','direct_review_item')} |
                        {'reason':review['finding'],'review_status':review['status'],'action':'hold_pending_resolution'})
    out.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in results),encoding='utf-8')
    holds.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in held),encoding='utf-8')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'selected_sample_sha256':digest(source),
            'selection_manifest_sha256':digest(DIR/'selection_manifest.json'),'script_sha256':digest(Path(__file__)),
            'direct_semantic_review_count':len(DIRECT),'mechanical_only_count':19,
            'direct_review_anchored_quotes_checked':anchors,'hold_count':len(held),
            'counts_by_stratum':{k:dict(sorted(v.items())) for k,v in sorted(counts.items())},
            'outputs':{p.name:digest(p) for p in (out,holds)},
            'limits':['The other 399 round-two samples remain unreviewed.',
                      'Mechanical match is not semantic approval or evidence of realistic task diversity.',
                      'Single AI reviewer, not independent confirmation.',
                      'Holds are keys only and have not yet been applied to training scripts.',
                      'Rights, privacy, full split isolation and external facts remain undecided.']}
    manifest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'counts_by_stratum':result['counts_by_stratum'],'holds':len(held),'anchors':anchors},ensure_ascii=False))


if __name__=='__main__':main()

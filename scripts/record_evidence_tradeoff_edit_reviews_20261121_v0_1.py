#!/usr/bin/env python3
"""Record this assistant's direct, source-anchored review of 21 selected rows.

The code verifies references and quotes, not the correctness of semantic judgments.
It does not edit source records or approve records for training or evaluation.
"""
import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'outputs/data_audits/evidence_tradeoff_edits_direct_review_20261121_v0_1'
SOURCE = DIRECTORY / 'selected_records.jsonl'
EXPECTED = '86fd03340a084a26ec12fd237ddab6da834cbbdb73189957a822d63b4530788a'


def item(status, findings, acceptable, unresolved):
    return {'disposition': status, 'findings': findings,
            'acceptable_alternatives_or_conditions': acceptable, 'unresolved': unresolved}


def finding(axis, conclusion, *anchors):
    return {'axis': axis, 'conclusion_and_reason': conclusion,
            'anchors': [{'json_pointer': pointer, 'quote': quote} for pointer, quote in anchors]}


R = {
1: item('revise', [
 finding('营业时间','回答把周五周六的时间推广到了每天；周日至周四关闭时间不同。',('/context',"'Sunday': '11:0-23:0'"),('/context',"'Friday': '11:0-0:0'"),('/output','Monday to Sunday from 11 am to midnight')),
 finding('停车与氛围','材料标明停车场存在、trendy 为 false；回答与材料冲突。',('/context',"'lot': True"),('/context',"'trendy': False"),('/output','They do not have parking facilities'),('/output','casual and trendy')),
 finding('证据不足与评论','touristy 为 null 不能推断为不存在；给出的评论含负面服务体验，笼统声称 excellent service 不足以由这些评论支持。',('/context',"'touristy': None"),('/context','Terrible customer service'),('/output','touristy vibe'),('/output','excellent service'))],
 ['分别指出时间、停车及 trendy 冲突；touristy 和总体服务声誉应保留未知或限定给定评论范围。'],['仅核对给定材料，未核验现实商户信息；服务结论属于材料不足，非证明所有服务均差。']),
2: item('conditional',[
 finding('材料支持','圆、下巴、对称与辅助线有材料对应；眼睛、眉毛和鼻子具体位置/形状未见材料依据。',('/context','Draw a large circle'),('/output','place the eyes slightly above the center of the face'),('/output','drawing the nose larger'))],
 ['可判具体细节为“材料未支持”，保留已有圆形和辅助线等支持项。'],['没有判定绘画建议在现实中一定错误；材料遗漏不等于事实为假。']),
3: item('revise',[
 finding('营业时间、团体和停车','每天 21:00 关闭、适合团体和仅街边停车均与给定字段不一致。',('/context',"'Friday': '11:0-2:0'"),('/context',"'RestaurantsGoodForGroups': False"),('/context',"'lot': True"),('/output','Monday through Sunday from 11 am to 9 pm'),('/output','good for groups'),('/output','parking is street only')),
 finding('评论与归因','所给评论没有称赞食物或喜欢户外座位的证据；一位顾客自述食物中毒不能直接改写为已证实因果。',('/context','Food poisoning yesterday'),('/output','some customers praising the food'),('/output','customers seem to enjoy the outdoor seating'))],
 ['指出所给评论均为负面及室外座位字段存在；对未提供的其他顾客观点应标未支持。'],['无法由三条评论推出全部顾客评价；食物中毒的因果关系未经核实。']),
4: item('conditional',[
 finding('依据与切题分开','重命名过程及模拟频道限制有材料依据，但问题中的 change channel 也可能指切换频道。',('/question','How do I change channel?'),('/documents/2','Changing a channel name.'),('/response','Rename Channel'),('/documents/2','analog channels only'))],
 ['若用户意指改名，回答可由所给文档支持；若意指切台，应澄清或说明当前资料不足。'],['来源反馈主要核对文档支持，不能单独证明理解用户意图正确。']),
5: item('conditional',[
 finding('有省略的引用','材料列有该设置；回答用省略号跨过其他菜单项，属于节选，不应要求整段逐字连续。',('/documents/1','Auto Motion Plus Settings Try Now'),('/response','... Auto Motion Plus Settings Try Now'))],
 ['接受忠实标明省略的引用及“材料列出此设置”；可提醒具体型号和地区需确认。'],['相邻限制性句子指代存在歧义，不能直接断言所有型号支持或具体某型号不支持。']),
6: item('conditional',[
 finding('逐组证据','摘要末句把 Egr2 和 Egr3 一起归于稳态调节，直接支持带此限定的综合结论；联合删除和 and/or 等句子单独归因于 Egr3 的强度较弱。',('/source_claim/claim','Egr3 regulates the homeostasis'),('/linked_cited_or_evidence_documents/0/abstract/2','deletion of both transcription factors Egr2 and Egr3'),('/linked_cited_or_evidence_documents/0/abstract/4','Egr2 and/or Egr3'),('/linked_cited_or_evidence_documents/0/abstract/5','Egr2 and Egr3 regulate B and T cell function'))],
 ['可使用 0 起始句索引 5 的结论句；索引 2、3、4 应说明联合缺失、缺陷或 and/or 的限制，不能自动视为独立效应已证。'],['四组原始证据在来源均标 SUPPORT，单句对独立效应的充分性需结合全文和证据合同判断。']),
7: item('conditional',[
 finding('研究范围','来源观察到升高舒张压与腹主动脉瘤结局的关系；这是研究中的关联和相对比较，不自动证明干预因果。',('/source_claim/claim','is associated with abdominal aortic aneurysm'),('/linked_cited_or_evidence_documents/0/abstract/9','raised diastolic blood pressure had a greater effect on abdominal aortic aneurysm'))],
 ['可引用句 9 支持研究范围内的关联，并说明它相对收缩压进行比较。'],['未检查全文中该结局的完整估计、方向和适用人群，不能据此推断降压导致何种变化。']),
8: item('conditional',[
 finding('复合终点与研究人群','证据为接受 HAART 的队列中进展到 AIDS 或死亡的复合终点，不能无条件当作单独 AIDS 终点。',('/source_claim/claim','a slower progression from HIV to AIDS'),('/linked_cited_or_evidence_documents/0/abstract/7','progression to AIDS or death'),('/linked_cited_or_evidence_documents/0/abstract/9','patients receiving HAART'))],
 ['严格合同可判为部分支持并指出终点及人群不匹配；允许更宽合同保留来源 SUPPORT，但必须显式写明这些限制。'],['未查看全文中是否单独报告 AIDS 终点；观察性关联不代表稳定伴侣造成进展变慢。']),
9: item('conditional',[
 finding('比较依据','候选 1 对 No True Scotsman 的说明未表达遇反例后缩小定义，并遗漏其他议题；候选 2 覆盖更多概念。',('/context/0/content','this shows that Angus is not a true Scotsman'),('/response1','claiming that the other person is not actually making the proposition'),('/response2','modifying a claim to exclude any counterexamples'))],
 ['以准确且简短覆盖材料为目标时，偏向候选 2；其他更短且准确的概括也可接受。'],['不以是否使用列表、粗体作为未被要求的硬性条件；不把短摘要当成全面论证。']),
10: item('conditional',[
 finding('取舍','候选 1 大量重复，候选 2 简短且替换杯子；但 2 将 close-up 改为 medium shot，并省去 steam，非严格最小编辑。',('/context/1/content','steam, reflective surfaces, close-up shot'),('/context/2/content','replace the cup with a water tub'),('/response1','10. '),('/response2','medium shot'))],
 ['以简洁且主体满足为主可倾向 2；以最小编辑和原镜头保留为主，可选 1 中第一个单独结果，或只将原 prompt 的 teacup 改为 water tub。'],['来源偏好评的是两个完整候选；把候选 1 的一项拆出来是修复建议，不能改称原偏好选项。']),
11: item('defer',[
 finding('缺失题干与依据','最终问题只见 image.png 和选项，两个候选都对 0.01% 作无依据断言；无法因其中一个描述较像领域推理就确定更好。',('/context/4/content','image.png'),('/response1','probability of a stock price remaining below its initial value'),('/response2','smallest percentage option provided')),
 finding('历史上下文','此前回答还错误地声称三数相加为 208.65，历史对话不能作为本题正确依据。',('/context/1/content','20.00 + 60.47 + 188.65 = 208.65'))],
 ['应要求补充图片内容或题干，明确目前无法选择；可指出两种候选的理由都不充分。'],['原始图片若存在尚未获取；不把参考偏好当作正确答案或全局偏好真值。']),
12: item('conditional',[
 finding('硬约束与主观偏好','用户要求两个分开的代码块；候选 1 把两条放在一个块里，候选 2 分成两个。两个候选均使用与所给 PREFIX 字面不同的开头。',('/context/0/content','each in a separate code block'),('/context/0/content','{PREFIX} is /imagine prompt: a sexy girl::'),('/response1','/imagine prompt: Pin-up Girl::2'),('/response2','/imagine prompt: Catwoman::2'))],
 ['若两块更关键，可以条件性偏向 2，同时指出严格字面前缀需要修改；创造性是偏好，存在多个可接受结果。'],['参考反馈提到编号 1/2/3，但当前两个候选均无此编号，不能把不存在的编号当依据；前缀和示例存在不一致。']),
13: item('defer',[
 finding('开放续写与外部设定','两项均接续对话并给出困倦角色；哪项更自然具有主观性。对来源世界观是否准确不能仅凭上游偏好断言。',('/context/0/content','there’s Enerfly'),('/response1','Baku'),('/response2','Drowzee'))],
 ['允许依据连贯、语气和用户是否要求遵守设定作不同偏好；也可说设定未核实而不作事实比较。'],['未核对外部作品角色设定；上游所谓完全准确缺少可追溯来源。']),
14: item('conditional',[
 finding('风险和取舍','候选 2 建议不确定时填 No 或 N/A，有把未知写成否定/不适用的风险；候选 1 更符合请对方尽力填写，但也假设有 Unsure 选项及延误后果。',('/response2','filling in "No" or "N/A"'),('/response1',"selecting 'Unsure'"),('/response1','may delay the processing'))],
 ['倾向不编造答案的回复：请尽力填写；不确定的题目先询问负责人，并按表格实际规则处理。'],['是否允许留空、是否有说明栏或 Unsure 选项、是否延误，题目未提供。']),
15: item('revise',[
 finding('修改与保留','改为日文并列出两类选择，但没有充分体现原答建议做实际对照；模型名称拼写不一致。',('/context/0/content','どちらが良いでしょうか'),('/original_response','experimenting with both options'),('/edited_response','DaVinchi 003'),('/edited_response','DaVinchを選ぶ場合')),
 finding('时间有效性','编辑版写两项都是可选方案，反馈称某版本已不可用；当前材料无法独立确认具体可用期和适用接口。',('/feedback/0','not available any more'),('/edited_response','DaVinch 003を選ぶ場合'))],
 ['保留以目标数据和成本对照的建议，并注明先核实两个具体模型版本与接口是否可用；可在不确认可用性时给条件性比较。'],['模型实际可用性、下线时间和版本拼写未外查；不能把反馈本身当成已验证的外部事实。']),
16: item('conditional',[
 finding('修正目标','修改删除原回答把“大跃进”作为科技创新目标的段落，增加团结协作与奉献等主题；这属于纠错与重写，不应机械要求保留该可疑断言。',('/original_response','科技创新推动大跃进'),('/edited_response','团结协作与科技跨界创新')),
 finding('表达质量','编辑稿含“展现林团结协作”的明显字面异常；新增历史与价值表述应有证据，不宜由上一轮对话中的陈述自动背书。',('/edited_response','展现林团结协作'))],
 ['可作为有条件的纠错草稿；修正字词并在需要历史细节时提供可靠依据，保留学习心得及科技创新的意图。'],['对话源文本还含替换字符；本次未外查历史细节或断言其归因。']),
17: item('revise',[
 finding('预期修改','编辑版将生日字符串改为 datetime 对象，原版测试还引用了仅在 setUp 局部定义的 author1/author2。',('/original_response',"birth_date='1980-01-01'"),('/original_response','self.assertIn(author1, authors)'),('/edited_response','birth_date= datetime.datetime(1980,1,1)')),
 finding('可验证行为','编辑版断言按 authors[0]、authors[1] 的结果顺序检查姓名；查询无 order_by，且只有两个正例，没有无匹配或多个作品等案例。',('/edited_response',"filter(Book.title.like('%Chocolate%')).all()"),('/edited_response','authors[0].name'),('/edited_response','authors[1].name'))],
 ['可比较无序作者标识集合、加入无匹配与多书等明确定义的行为检查；标题大小写语义需要明确。'],['当前环境无 SQLAlchemy；未执行原例，不宣称运行成功、失败或跨数据库一致。']),
18: item('conditional',[
 finding('保留与修正','代码仍按年份和月份分组并求和，删去了原解释中只按月份分组的建议；跨年同月不应混合。',('/original_response','removing the `EXTRACT(YEAR FROM charged_at)`'),('/edited_response','EXTRACT(YEAR FROM charged_at)'),('/edited_response','SUM(amount)')),
 finding('验证边界','修改假定 TIMESTAMP 或 DATETIME，显式排除空日期；月界与时区应由合同定义。',('/edited_response','TIMESTAMP or DATETIME'),('/edited_response','charged_at IS NOT NULL'))],
 ['保留按年、月合计；接受等价的年月截断写法，前提是同一时区、空值和边界合同一致。'],['未连接 BigQuery 执行，不能把静态阅读当实际运行验证；TIMESTAMP 月边界依时区约定。']),
19: item('revise',[
 finding('实体保留','改写将 Belle Isle 写为 Belle Isla，无法依据上下文断定两者是同一地名；a few months 被压成 a couple of months 也可能缩窄时间。',('/src','Belle Isle a few months back'),('/tgt','A couple of months ago'),('/tgt','Belle Isla'))],
 ['例如 “I saw him in Belle Isle a few months ago.”，保留原人称、地点和时间的模糊程度。'],['若有可靠地名映射或时间上下文，可另行处理；当前没有。']),
20: item('conditional',[
 finding('中性化与信息变化','删除带评价的 great，保留山、景观与城市关系；但删除程度修饰也减少了原有强度信息。',('/src','a hill with a great view over the city'),('/tgt','a hill with a view over the city'))],
 ['如任务就是去除主观修饰，可接受该改写；也可改写为从山上可看到城市，保留核心可观察关系。'],['未核实 Uetliberg 地理事实；不能将删去评价词视为严格逐词保义。']),
21: item('conditional',[
 finding('词义和指向','vessel 改 ship 通常可接受，但 followers 到 supporters、bring up 到 bring in 存在语义差异或地点含义不确定。',('/src',"Once we control your vessel, we'll bring up our followers."),('/tgt','bring in our supporters'))],
 ['若合同要求保留关系和动作，可用 “Once your vessel is under our control, we will bring up our followers.”；允许经上下文确认的同义变体。'],['未给上下文，无法确定 bring up 的具体方向与 followers 的关系；不应自动判定参考绝对错误。'])
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(obj, pointer):
    value = obj
    for raw in pointer.lstrip('/').split('/'):
        key = raw.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def main():
    if sha(SOURCE) != EXPECTED:
        raise ValueError('selected source hash mismatch')
    selected = [json.loads(line) for line in SOURCE.read_text(encoding='utf8').splitlines()]
    if len(selected) != 21 or set(R) != set(range(1, 22)):
        raise ValueError('selection/review count mismatch')
    outpath = DIRECTORY / 'reviews.jsonl'
    if outpath.exists():
        raise FileExistsError(outpath)
    outputs = []
    for idx, row in enumerate(selected, 1):
        review = R[idx]
        for finding_ in review['findings']:
            if not finding_['anchors']:
                raise ValueError(f'item {idx} finding missing anchors')
            for anchor in finding_['anchors']:
                value = resolve(row['record'], anchor['json_pointer'])
                if not isinstance(value, str) or anchor['quote'] not in value:
                    raise ValueError(f'item {idx} nonmatching anchor: {anchor}')
        meta = {key: row[key] for key in ('group','review_file','review_file_row_index_zero_based','review_file_sha256','source_path','source_row_index_zero_based')}
        outputs.append({'item': idx, **meta, **review, 'reviewer': 'current_assistant_single_pass',
                        'semantic_status': 'working_opinion_not_independent_validation',
                        'approved_for_training_or_final_test': False})
    outpath.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in outputs), encoding='utf8')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'direct_assistant_review_not_final_approval',
        'selected_sha256': EXPECTED, 'review_count': len(outputs),
        'by_disposition': dict(collections.Counter(x['disposition'] for x in outputs)),
        'by_group': dict(collections.Counter(x['group'] for x in outputs)),
        'quotes_checked': sum(len(f['anchors']) for x in outputs for f in x['findings']),
        'reviews_sha256': sha(outpath), 'script_sha256': sha(Path(__file__)),
        'limitations': ['Nonrepresentative source quotas and selection filters; not corpus error rates.',
                        'One assistant performed the semantic review; quote matching validates only occurrence.',
                        'No new protected answers read, no source modified, no record approved for use.',
                        'Sources, licenses, privacy, splitting and external facts need separate review.']}
    (DIRECTORY / 'review_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()

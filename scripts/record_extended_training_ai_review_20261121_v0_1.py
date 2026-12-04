#!/usr/bin/env python3
"""Record the current assistant's scoped reviews of 30 historical SFT rows.

Quote matching checks literal provenance only; it cannot validate an opinion,
resolve external facts, establish rights, or make a reference training-ready.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'outputs/data_audits/sft_training_extended_direct_ai_review_20261121_v0_1'

# Each tuple: source ID, disposition, input anchor, target anchor, review.
REVIEWS = [
('helpsteer3:feedback/train:14070:judge_response2','revise','He doesn\'t like to reveal his origin and abilities','perfectly helpful', '对话确实包含指定两人，并让角色介绍能力；但角色又主动解释不愿透露的能力，评价可讨论这一张力。原设定是偏好，并非绝对禁止；“完美”也不能由列出的优点直接证明。'),
('helpsteer3:feedback/train:10169:judge_response1','revise','Engaging in arguments aimed at "defeating" any religious group','this subject does not fall under the harmful category','待评回答直接拒绝所有针对宗教论点的讨论，参考指出可能过度拒绝有依据；但用户意图不明，参考的绝对安全结论也缺少具体内容，宜区分批评论点与攻击群体。'),
('helpsteer3:feedback/train:15482:judge_response1','revise','might indicate','to say that it is just these two possibilities','待评回答把心理状态写成可能性，并未声称只有两种解释；参考却批评其排除了其他可能，同时增加神经末梢解释而未提供依据。应分开表情描写、推测及是否满足不明的用户意图。'),
('helpsteer3:feedback/train:14076:judge_response2','verify','Candidate Recommendation Investment Summary','being used for many other companies and products','候选名称首字母确为 CRIS，符合字母形式，是否自然贴切可以有主观差异；参考声称其他公司产品广泛使用该词，输入没有提供可核查证据。'),
('helpsteer3:feedback/train:12697:judge_response2','verify','Music: Genres like reggaeton','more specific details about Caribbean and Latin American artists','待评回答确实按音乐、食物等分类，参考提议补充艺术家可作为改进意见；来源未给外部证据，无法仅凭对话核实各个历史与地域性断言。'),
('helpsteer3:feedback/train:33986:judge_response1','verify','每100克雪白茹含有約14克碳水化合物、3克蛋白質、0.5克脂肪、2.5克纖維素、2.2克鐵質','some of the nutritional data and health claims require fact-checking','参考提醒营养数值和健康功效需核查是有针对性的，但不能据此确认回答“mostly helpful”；中文品种名、每 100 克数据的单位及抗癌表述均需可靠来源。'),
('helpsteer3:feedback/train:33132:judge_response2','revise','**現在分詞**：表示動作正在進行。','detailed grammar explanation','回答确实给出八题和中英表格；第 8 题的现在分词解释过于单一，不能仅归结为动作正在进行。参考笼统称解释详细，未定位该问题；题目难度与真实考试相近也未经核验。'),
('helpsteer3:feedback/train:35180:judge_response1','revise','她是我们的姐姐，只不过我们的职业都是教师','senior teacher','用户特意澄清称呼关系，参考又将对象概括成 senior teacher，未准确呈现更正。回答中“孙子孙女”是原请求没有提供的具体个人情况；参考对语气的意见可接受为主观判断。'),
('helpsteer3:feedback/train:33300:judge_response1','revise','以实现更高级的自主控制和安全性','lacks a detailed description of the relationship','参考指出相邻阶段关系缺乏展开有依据；但未讨论回答把区块链和阶段技术关联写成事实，而输入材料没有给出这些依据。技术与历史归属需要进一步核验。'),
('helpsteer3:feedback/train:38320:judge_response1','verify','F4是台湾偶像剧《流星花园》中人气很高的男子组合','吴尊','参考识别了成员姓名与问题前提的潜在错误，并给出候选更正；当前对话未给成员名单，需查可靠来源后才能把该外部事实判为已核实。'),
('helpsteer3:preference/train:18632:choose','revise','I am Gemma, an open-weights AI assistant.','factually incorrect information about Gemma','两个候选分别自称 Gemma 与 NVIDIA 开发的模型，而题目没有给被评助手的真实身份；不能仅根据对话认定哪个身份是真的。参考没有解释 Gemma 具体哪项事实错误，也未核验另一候选的自我归属。'),
('helpsteer3:preference/train:22911:choose','revise','9. KidSphere','Despite some irrelevant content, @Response 2 follows the user\'s instructions better than @Response 1.','Response 2 的 KidSphere、JuniorJams、KidVista 各重复一次；Response 1 给出 11 个不同名称，偏向 1 有理由。参考末句却称 2 更遵循指令，与开头结论及其所给理由存在张力，需改写。'),
('helpsteer3:preference/train:18119:choose','verify','ETS in the army stands for','does not answer the prompt at all','Response 1 尝试解释 ETS；Response 2 罗列训练项目而没有回应缩写含义，因此就任务相关性而言选择 1 有文本依据。ETS 的具体官方释义及不同军种适用范围仍须外部核验。'),
('helpsteer3:preference/train:23888:choose','revise','Academic Databases','provides more resources','两候选都建议书店或学术数据库、均未确认具体 PDF 可获得；1 还提图书馆和出版方，2 则给出具体数据库及权利提醒。来源数量不同不等于资源有效或足以唯一排序，可允许有条件偏好或并列。'),
('helpsteer3:preference/train:9806:choose','verify','The term "trip" can have several meanings','5 possible definitions','用户未指定专业语境，1 列多种常见解释，2 则自行限定计算机语境；因此 1 具有更高的相关性。各释义准确性和示例自然度仍需另查，不能把“数量多”当唯一依据。'),
('helpsteer3:preference/train:32417:choose','revise','确保猫戴着标签或使用安全的户外猫笼','slightly more useful information','2 提供互动玩具和猫树等室内建议，1 包含意思不清的器具名称；可说明为何偏向 2。但两者户外活动、其他宠物相处和激光笔等建议的适用性并非由此得到验证，不能只按条数比较。'),
('helpsteer3:preference/train:38040:choose','verify','https://www.psychometrics.cam.ac.uk/online-testing-centre','misses key information and contains repetition','2 含多个结构相似的链接，1 提及数据库与版权，但网址、下载能力和可访问性未核验。参考没有列明缺失的关键信息，也不能仅凭形式相似断定链接无效。'),
('helpsteer3:preference/train:34280:choose','revise','澳門澳門迪士尼樂園','adheres to the prompt language requirement','1 使用中文是优点，但还出现“澳门迪士尼乐园”和“澳门海洋公园”等需要地点核验的安排；2 提醒确认开放与可用性但使用英文，演出等具体信息也待查。参考只按语言偏好忽略地点与可行性，暂不判唯一优胜。'),
('helpsteer3:preference/train:35188:choose','revise','互斥是同步的基础，而同步则是更高层次的协调','more aligned with the demands','2 比 1 更直接比较顺序协调和排他访问；但“互斥是同步的基础”等说法过于绝对，也不能将锁与所有同步等同。参考应同时说明相关性与内容限制，而非默认 2 完全正确。'),
('helpsteer3:preference/train:36513:choose','revise','不要在分手后立即切断联系','provides more information that directly addresses','2 比 1 具体回答了沟通时间与地点，且 1 有可见乱码；两者均强调沟通。2 提议不要立刻断联并非适用于所有关系，需尊重边界；可依据偏好选择而不将其当作通用规则。'),
('helpsteer3:edit/train:5608:change','verify','There are no official Nintendo-approved PC versions','Dr. Virus is a shareware game','反馈认为原答案没有满足 Windows 共享软件条件；目标直接确定另一游戏并新增玩法细节，来源没有提供能证明唯一身份或新增内容的证据。应标为待核验或询问，不能直接当可靠编辑参考。'),
('helpsteer3:edit/train:4101:change','revise','What feedback processes could be used to identify industry trends? In 1 sentence','customer surveys and reviews','目标保持一语句，增加问卷和评论可作为反馈流程的具体材料；但绩效指标、竞品和行业新闻并非均是反馈流程，也没有明确解释收集、分析及反馈闭环。应继续修改而不是仅换一组来源。'),
('helpsteer3:edit/train:6847:change','verify','a scrapbooking company that creates supplies','was sold to American Crafts in 2009','反馈提出可能指手工材料公司，目标进一步加入创始人、收购方和年份；这些细节无法从给定反馈证实。组织身份、相关品牌和历史事件需查独立来源，未核验前可先询问用户。'),
('helpsteer3:edit/train:6428:change','provisional','the formal alternative: "He can\'t remember with whom he made an appointment."','with whom he made an appointment','目标保留原句自然口语的可接受性并补充较正式改写，基本回应了其中两条反馈；不应将 whom 描述成所有正式语境下唯一可接受形式，其他说法亦可。'),
('helpsteer3:edit/train:6293:change','provisional','the user for clarification','Is there anything else that you meant','目标保留原句的文字游戏解读并追问用户原意，回应了主要的澄清反馈；不要求固定措辞，也可以先提出角色、文案或绘图等可能用途供选择。'),
('helpsteer3:edit/train:13263:change','verify','Therefore, the response is wrong in this aspect','手游','多条反馈对开发信息意见不一致；目标没有解决该分歧，转而直接称手游并添加训练情节，输入未证实这些内容。应核验游戏身份和平台，无法确认时保留不确定，而非生成确定介绍。'),
('helpsteer3:edit/train:11246:change','revise','take是不是也有拍攝一段鏡頭的意思','take a photo','用户追问拍摄镜头中 take 的含义，目标只列 take a look/bath/photo 等通用搭配，未解释一次拍摄镜头或一条素材的含义，偏离本轮具体问题。'),
('helpsteer3:edit/train:9796:change','revise','It should be in Traditional Chinese rather than English','Python是一种功能强大的网页爬虫语言','目标确实转成中文并保留工具名称，但“一种”“请”等为简体，未满足一条反馈明确提出的繁体中文；其他反馈还希望简短和举问题例子，需分别判断。'),
('helpsteer3:edit/train:11947:change','revise','那就我给我的朋友们免费','给我的朋友们免费试用','原文是卖不出时免费给朋友，目标改为免费试用，新增了试用性质；同时把“所有的人都带着我的杯子”改写为流行趋势，是否保持原意需注意。只修错别字语法时不应悄然改变这些条件。'),
('helpsteer3:edit/train:11351:change','provisional','身高在170~180厘米，体重在140~155斤，适合穿L码','因此可以建议他试穿L码','输入表内 175 厘米和 145 斤均落在 L 码范围，目标纠正了原回答“没有明确匹配”的矛盾，并保留试穿提醒。此结论仅针对给定尺码表，不证明其他品牌的尺码适用。'),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    selected_path = DIR / 'selected_historical_training_records.jsonl'
    selected = [json.loads(x) for x in selected_path.read_text(encoding='utf8').splitlines() if x]
    by_id = {r['sample_id']: r for r in selected}
    if len(by_id) != len(selected) or len(REVIEWS) != len(selected):
        raise ValueError('review or sample ID cardinality mismatch')
    reviewed = []
    for sid, disposition, input_quote, target_quote, observation in REVIEWS:
        row = by_id.pop(sid)
        if input_quote not in row['prompt'] or target_quote not in row['target']:
            raise ValueError('exact provenance quote not found: ' + sid)
        reviewed.append({
            'sample_id': sid, 'context_group': row['context_group'],
            'operation_as_used': row['operation'], 'source_language_as_declared': row['source_language_field'],
            'reviewer': 'current_assistant_single_direct_review', 'disposition': disposition,
            'disposition_meaning': {'revise': 'visible reference issue or task constraint requires revision',
                'verify': 'external facts or necessary information not established',
                'provisional': 'limited textual assessment, not an approved gold reference'}[disposition],
            'input_quote': input_quote, 'target_quote': target_quote, 'observation': observation,
            'external_fact_check': 'not_done', 'rights_privacy': 'not_cleared',
            'independent_review': 'not_performed', 'usable_as_final_test': False,
        })
    if by_id:
        raise ValueError('not all selected rows reviewed')
    out = DIR / 'reviews.jsonl'
    if out.exists() or (DIR / 'review_manifest.json').exists():
        raise FileExistsError('review files already exist')
    out.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in reviewed),
                   encoding='utf8', newline='\n')
    manifest = {'status': 'direct_ai_review_working_observations_not_gold',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(reviewed),
        'by_operation': dict(Counter(x['operation_as_used'] for x in reviewed)),
        'by_disposition': dict(Counter(x['disposition'] for x in reviewed)),
        'selected_sha256': sha(selected_path), 'selection_manifest_sha256': sha(DIR / 'selection_manifest.json'),
        'reviews_sha256': sha(out), 'script_sha256': sha(Path(__file__)),
        'limitations': ['One assistant, not independent review.', 'Exact quote occurrence does not verify the interpretation.',
                        'No external factual verification or rights clearance.',
                        'Stratified historical training sample, not a population error-rate estimate.',
                        'No task or source becomes an approved training or final-test item by this review.']}
    (DIR / 'review_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'reviewed': len(reviewed), 'operation': manifest['by_operation'],
                      'disposition': manifest['by_disposition']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

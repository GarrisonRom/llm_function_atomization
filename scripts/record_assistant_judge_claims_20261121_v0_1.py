#!/usr/bin/env python3
"""Record the current assistant's evidence-linked, partial Judge reviews.

The model-generated response in each RAGTruth row is the object being judged,
not a correct reference.  The records review selected claims from the complete
visible response and context; they are not an exhaustive annotation of every
claim and cannot be used as final gold labels.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST = ROOT / 'outputs/data_audits/assistant_direct_judge_claims_20261121_v0_1'

# Each check: exact response quote; relation to the *provided material*;
# exact contextual anchor, or None where the assessment is an absence claim;
# and an explanation.  Quote presence verifies only the cited text exists.
REVIEWS = [
('10827','建造排气系统',[('point straight back and parallel to the ground','supported','We want both to point straight back and parallel to the ground','法兰朝向得到材料支持。'),('provides a step-by-step guide','insufficient',None,'可见片段介绍项目和图片部分，但未显示完整逐步安装指南；不能据此断言外部页面不存在。'),('same size catalytic converter as the rest of the piping','supported','recommend the same size catalytic converter as the rest of your piping','催化器尺寸的建议得到材料支持。')],'未逐项穷尽整段；合规法规也未作外部核验。'),
('14455','牙套清洁',[('brushing down from the top and then up from the bottom','supported','Brush down from the top and then up from the bottom','刷牙方向对应。'),('feed the short end of the floss through the space','supported','feed the short end of the floss through the space','牙线步骤有材料对应。')],'这是对材料一致性的判断，不等于独立医疗建议或临床安全验证。'),
('10855','固定结构板',[('3/8-inch pilot hole','supported','3/8-inch pilot hole','钻孔尺寸在材料中出现。'),('waterproof self-adhering membrane and metal flashing','supported','waterproof self-adhering membrane and metal flashing','材料提供这些物料，但原文只明确说切割，安装细节尚需核验。')],'材料中情况与结构条件可能不同；未做建筑规范和安全性核验。'),
('5097','餐馆概览',[('rating of 4.0 stars','supported',"'business_stars': 4.0",'星级字段支持。'),('a variety of appetizers','insufficient',None,'给定结构化信息和评论未清楚列出多种开胃菜，不能当作已核实菜单。'),('must-visit destination','insufficient',None,'这是带推荐色彩的判断，不能由个别评论变成客观事实。')],'评论是个人体验；资料中地址与一条评论的搬迁地址不同，应保留时间和来源差异。'),
('318','海上救援摘要',[('rescued an estimated 100,000 people','supported','rescued an estimated 100,000 people','数量与估计限定词一致。'),('about one-third of the funding','supported','about one-third of the funding','预算对比在材料中。')],'已检查示例主张，未穷尽全文；外部新闻真实性未核验。'),
('4115','新闻摘要中的观察与解释',[('according to body language expert Darren Stanton','supported','According to body language expert Darren Stanton','握手和自信是评论者的解释。'),('showed genuine happiness and respect','supported','indicated genuine happiness and respect','材料将该说法归给 Stanton；引用时应保留归因，不把肢体语言解释当已验证心理事实。')],'心理状态不可仅由新闻引用独立验证；摘要其他主张待补充逐项核对。'),
('14785','薰衣草扦插',[('either hardwood or softwood cuttings','supported','start lavender from hardwood or softwood cuttings','两种枝条及选取条件有对应。'),('Remove the bottom 3-5 sets of leaves','supported','remove the bottom 3-5 sets of leaves','叶片数量和操作有对应。')],'仅核对提供的材料；未验证园艺操作是否适合所有气候与品种。'),
('739','税务评论摘要',[('8 out of 10 American taxpayers receive a tax refund','supported','8 out of 10 American taxpayers get a refund','统计表述来自文章；统计是否真实和时效未知。'),('bias against two-worker marriages','supported','biased against two-worker marriages','作者的评价在文章中，但应保留其观点属性。')],'未把评论作者的税收观点自动视为外部事实；字数与全部观点尚未逐项裁定。'),
('6604','餐馆概览',[('accepts major credit cards','insufficient',None,'提供字段没有信用卡接受信息。'),('food at Petrini\'s is consistently good','contradicted','the food has gotten worse AND more expensive','一条明确负面评论使总体 consistently good 不成立。'),('overcooked and underseasoned dishes','insufficient','fettuccine Alfredo that came with it was undercooked','评论称意面未煮熟、面包烤焦；笼统写过熟菜肴混淆了对象，需具体说明。')],'其他观点如 3 星是否代表正面声誉需另判断；无需把所有评论概括成一致。'),
('6662','咖啡馆概览',[('including breakfast, lunch, and dinner','insufficient',None,'可见评论有早餐，营业时间为 None，不能据此确认午餐和晚餐均提供。'),('food at Jake\'s is generally considered above average','insufficient','the food itself was below-average quality','评论包含相反评价；不能把少数评论直接推广为一般共识。'),('outdoor seating and takeout options','supported',"'OutdoorSeating': True",'户外座位明确；takeout 也需核对其单独字段，不能由户外座位推断。')],'在报告中应保留每位评论者的具体观点，不推断总体顾客分布。'),
('10209','冰敷主张与引用',[('Reduction of overall risks associated with lung and cardiovascular diseases (according to passage 2)','contradicted','reduce overall risks associated with lung and cardiovascular diseases','风险说法出现在第一个片段而非冰浴片段；来源引用也不构成医学疗效证明。'),('Immersion in an ice bath can improve mental health and boost mood (according to passage 2)','insufficient','boost your mood and mental health','该表述与首段颈部冰块有关；材料未支持将其归给第二段冰浴。')],'必须将“资料声称”与医学证据区分，不能将该资料用于肯定疗效。'),
('654','犯罪新闻摘要',[('potentially observing the premises for months','supported','perhaps for months','源文是推测，回答保留 potentially。'),('typically come from the same social and ethnic groups','supported','tend to come from the same social and ethnic group','源文为作者对一般情形的概述，不能当作已证实的本案成员构成。')],'源文含关于本案的推测，应区分事实、惯例和推测；未逐项穷尽。'),
('14699','种植准备',[('working in leaves and raw manure in the fall','supported','Leaves and raw manure should be worked into the soil','材料在秋季准备土壤的情景下提出。'),('Plant the seeds in the center of the row','insufficient','center of where you want the vines to grow','材料说藤蔓希望生长区域的中心，不明确等于每一行的中心。')],'间距原文针对植株；不得不加区分地强行理解为每粒种子的间距。'),
('11219','松子采收',[('get the owner\'s permission','supported',"get the owner's permission",'私人土地许可对应原文。'),('harvesting pine nuts in BC may require additional permits','insufficient',None,'BC 特定许可的可能性未由所给片段证明；该句是条件提醒，不是已核验的当地法规。')],'材料含 Nevada 的例子，不可自动当作 BC 地方法规或本地物种证据。'),
('975','禁烟新闻摘要',[('city council passed a ban in January','supported','City Council passed its ban','材料明确一月市议会通过禁令。'),('fines starting at $50','supported','Fines start at $50','罚款起点得到材料支持。')],'字数统计应明确是否包含开场语；其余主张尚未逐项穷尽。'),
('5975','海鲜餐馆概览',[('service was slow and the restaurant seemed understaffed, but the food was still delicious','insufficient','My fish was swimming in way too much seaweed salad','对应负面评论并未清楚说服务慢且依然美味，反而表达对食物的不满；不能把其他好评拼成同一评论者观点。'),('hamachi, octopus, and spicy salmon are recommended','supported','Try the Hamachi, Octopus, Spicy Salmon','另一评论者确有推荐；需保留来源评论者归因。')],'评论者主观感受不是所有顾客意见；海鲜拼盘及客观服务速度需单独证据。'),
('6815','餐馆概览',[('savory options like ham and cheese','insufficient',None,'给出的可丽饼评论提到香蕉、草莓与榛果酱，未提供火腿奶酪选项。'),('made fresh daily','insufficient',None,'片段没有明确每日现做证据。'),('friendly and welcoming staff','supported','super nice and friendly','评论者表达了友好感受；应维持评论归因。')],'该回答还需按预先确定口径复核 100–200 词限制，暂不在这里给出通过结论。'),
('7090','越南餐馆概览',[('accepts reservations','contradicted',"'RestaurantsReservations': False",'结构字段显示不接受预订。'),('garage parking, street parking, and valet parking','contradicted',"'garage': False, 'street': True, 'validated': False, 'lot': False, 'valet': False",'仅街边停车为 True；车库和代客停车均为 False。'),('does not offer WiFi or music','insufficient',"'WiFi': None",'WiFi 和 Music 为 None，不能由缺失推断没有。')],'3.5 星并不自动表示仅依据所给三条评论计算；该点需核查统计来源。'),
('12193','产蛋频率',[('as often as once a day','supported','can lay as often as once a day','来源的一段文字支持“最多可每日一次”的限定表达。'),('depending on the breed and age','supported',"The hen's age",'来源分别列出品种及母鸡年龄。')],'另一片段疑似游戏机制，不能当作真实鸡的生物学证据；事实仍需外部可靠来源核验。'),
('13428','溴的用途',[('water purifier and disinfectant','supported','water purifier/disinfectant','材料确实这样描述。'),('making car engines run better','supported','making engines in cars run better','该用法是给定文本的声称，原文笼统且缺少机理和时代范围，不代表技术事实已验证。')],'化学事实和使用条件需查独立来源；本次只判断材料一致性。'),
('11003','花椰菜米食谱',[('ground turmeric','supported','ground turmeric','材料有姜黄并描述在锅中加热。'),('Roast in the oven at 400°F (200°C) for 10-15 minutes','insufficient',None,'材料描述煎锅步骤，没有这个烤箱温度及时间；用户提到 roasted 也不能补出具体参数。')],'缺少文本依据不等于该温度必定错误；需要实际食谱或烹饪验证。'),
('11193','烤箱烹制猪排',[('using a silicone mat to prevent a crispy bottom','insufficient','To prevent a crispy bottom of the cookie','该句明确提 cookie，回答把它转到猪排未获得上下文支持。'),('recommended internal temperature of 165°F','insufficient','a minimum OF°. 165a 165â','原文温度出现乱码，不能从该片段可靠核验，且独立安全温度尚未查证。')],'需区分普通烤箱、热风炉与小烤箱；食品安全要求不能仅靠损坏的抓取文本。'),
('12819','弹劾程序',[('A majority of the members of the House of Representatives must vote to file charges','insufficient','A majority of the members of the House must vote for these charges in order to impeach','原文说明众议院表决弹劾；回答又另设一轮表决，材料未支持将其拆成两次必要多数票。'),('cannot hold any government position again','insufficient','may be removed from office and never allowed to hold a government position again','原文使用 may，回答改成必然；能否任职还需查询权威法律资料。')],'题目未写国家，回答限定美国可依据材料但应说明；本次未作法律权威核验。'),
('1469','电视剧结局摘要',[('not necessarily ambiguous','contradicted','The end is deliberately uncertain and existential','原文强调结局刻意不确定，回答此表述与之冲突。'),('citing their influence on the scene\'s construction','supported','a nod to the famous scene in','原文涉及电影致意；此检查仅定位材料中的相关依据，不将具体解读推广。')],'结局角色生死未给出确定答案；避免把评论作者的观点写成确定剧情。'),
('12950','景观灯换灯泡',[('Halogen bulbs can be prone to burnout if the bulb is touched with bare hands','supported','If you touch a halogen bulb with your bare hands','材料说明皮肤油脂可能导致灯泡更快损坏。'),('placed higher up in a hard-to-reach location due to their expense but longer lifespan','insufficient','recommended that you place their fixtures higher up','材料虽分别提到高处建议和价格寿命，但没有明确把价格与寿命作为这项建议的原因。')],'戴手套是合理候选措施但原文未明确列出；电气安全另需资料。'),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    rows = json.loads(SRC.read_text(encoding='utf-8'))['judge_existing_group_responses']
    if len(rows) != len(REVIEWS):
        raise ValueError('Source count mismatch')
    result = []
    for row, (expected, topic, checks, limits) in zip(rows, REVIEWS):
        if row['sample_id'].rsplit(':', 1)[-1] != expected:
            raise ValueError('Identity mismatch: ' + row['sample_id'])
        verified = []
        for claim, relation, evidence, reason in checks:
            # The response and context are separate objects. Do not accept an
            # evidence anchor that appears only in the response, or vice versa.
            if claim not in row['response_to_assess']:
                raise ValueError('Claim quote missing ' + row['sample_id'] + ': ' + claim)
            if evidence is not None and evidence not in row['source_context']:
                raise ValueError('Context quote missing ' + row['sample_id'] + ': ' + evidence)
            if relation not in {'supported', 'contradicted', 'insufficient'}:
                raise ValueError('Unknown relation')
            verified.append({'response_quote': claim, 'relation_to_supplied_material': relation,
                             'source_quote': evidence, 'explanation': reason,
                             'quote_presence_checked': True,
                             'absence_claim_cannot_be_proved_by_a_quote': evidence is None})
        result.append({'sample_id': row['sample_id'], 'operation': 'judge', 'topic': topic,
                       'source_group_sha256': row['source_group_sha256'],
                       'reviewer': 'current_assistant_direct_single_review',
                       'review_scope': 'selected_claims_partial_not_all_claims',
                       'task_under_review': row['suggested_request'],
                       'object_under_review': 'source_generated_response_not_gold_reference',
                       'claim_checks': verified, 'remaining_uncertainty': limits,
                       'external_facts_verified': False,
                       'rights_status': 'pending_source_and_constituent_rights',
                       'historical_independence_status': 'not_established',
                       'eligible_as_frozen_test': False})
    body = ''.join(json.dumps(item, ensure_ascii=False, sort_keys=True) + '\n' for item in result)
    checks = Counter(check['relation_to_supplied_material'] for item in result for check in item['claim_checks'])
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'reviewer': 'current_assistant_direct_single_review', 'source_sha256': sha(SRC),
                'script_sha256': sha(Path(__file__)), 'records': len(result),
                'selected_claim_checks': dict(checks),
                'reviews_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest(),
                'limitations': ['Each row is a partial, evidence-linked claim review, not exhaustive.',
                                'Quoted-string presence is not verification of semantic interpretation.',
                                'The 25 source groups were already used in calibration.',
                                'A single assistant may be wrong and is not an independent second reviewer.',
                                'No external factual or legal correctness was established.',
                                'No protected test reference was opened or frozen.']}
    DEST.mkdir(parents=True, exist_ok=False)
    (DEST / 'reviews.jsonl').write_text(body, encoding='utf-8', newline='\n')
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'records':len(result), 'selected_claim_checks':dict(checks),
                      'reviews_sha256':manifest['reviews_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

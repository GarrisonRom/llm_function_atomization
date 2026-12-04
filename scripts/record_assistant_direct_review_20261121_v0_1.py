#!/usr/bin/env python3
"""Persist this assistant's direct, evidence-linked calibration reviews.

These are authored observations, not automatic verdicts or gold answers.  The
source rows are selected in a previously recorded calibration subset.  They
are not protected test data.  The script checks that each cited quotation is
present in the corresponding full field; it cannot verify the interpretation.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
CHOOSE_SOURCES = [
    'tmp/semantic_calibration_material_20261120.json',
    'outputs/data_audits/semantic_calibration_extract_20261121_v0_1/source_subset.json',
]
WIKI_SOURCE = 'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST = ROOT / 'outputs/data_audits/assistant_direct_semantic_review_20261121_v0_1'

# Each entry gives the last component of the stable source ID, a conditional
# candidate decision, merits and shortcomings of A and B, acceptable
# alternatives/uncertainty, and exact (field, quotation) evidence anchors.
CHOOSE = [
('2681','neither_sufficient','涉及撞击，但把多数侵蚀归为尘埃和垃圾的说法缺少依据。','只追问词语，不回答陨石坑问题。','需要权威地学资料；不能只因 A 涉及主题就认定科学正确。', [('candidate_a','most of it is due to smaller particles'),('candidate_b','correct pronoun')]),
('1149','A_conditional','直接给出冰淇淋、华夫饼等用途。','给出煎蛋用途，但说可以加到任何菜里过于绝对。','口味具有主观性，B 的煎蛋建议也可能被接受，A 并非唯一可能。',[('candidate_a','over ice cream or waffles'),('candidate_b','added to any dish')]),
('2186','A_conditional','提到窗户细网，与防止虫子进入的目标有关；其他建议仍需核验。','质疑用户并转向烟雾和一氧化碳，基本未解决窗户进虫。','A 推荐用黄蜂控制害虫存在安全与适用性疑点；不能把 A 当作完整安全方案。',[('candidate_a','screening your windows'),('candidate_a','yellow jacket'),('candidate_b','Is this a serious question?')]),
('2144','B_conditional','声称有一页食谱，却没有给出页面或食谱。','给出一个具体链接，但没有提供配料及做法，链接未访问。','若合同要求直接给出可制作食谱，两者均不足；链接可用性不得假定。',[('candidate_a','a few on this page'),('candidate_b','http://www.allrecipes.com/recipe/20201/chocolate-chip-cookies/')]),
('1730','neither_sufficient','提出两个问题但没有解释或回答。','断言原则上可以，但未解释水是能源、储能介质还是其他情形。','需先澄清水驱动含义及能源来源；不能简单把 B 的 yes 作为参考结论。',[('candidate_a','What would be a car powered by water?'),('candidate_b','the answer is yes')]),
('1017','neither_sufficient','涉及性格，但加入对关系结构的具体断言；对话并不能核验这一断言。','包含性格描述，但输出在句中截断，且部分细节需要外部核验。','不能只凭上文中助手曾说过某事就证明剧集事实；须核对可靠来源后裁定。',[('candidate_a','Jake is polyamorous'),('candidate_b','He also possesses a strong')]),
('394','neither_sufficient','把多人同时在场描述成彼此不知情，表述内部不协调。','没有提供可操作且清楚的建议，关于创造人工伴侣的表述不清楚。','比较时可考虑诚实、知情同意和可行性；不以强制单选代替比较。',[('candidate_a','no one is aware of each other’s presence'),('candidate_b','create two artificial persons')]),
('954','either_conditional','列出花卉，但未说明当地环境与养护条件。','列出花卉并解释选择方向，但对光、水需求作了概括。','园艺难度随地区和品种变化；无外部园艺资料时不能把任一列表定为唯一正确。',[('candidate_a','roses, peonies, hydrangeas, and marigolds'),('candidate_b','sunflowers, marigolds, and daylilies')]),
('1946','B_conditional','直接否认且未解释原因。','尝试复述用户观点，但把观点解释成“不能脱离人类存在”，不一定准确。','更好回答可以先澄清用户想讨论的内容；偏好受沟通标准影响。',[('candidate_a','completely not true'),('candidate_b','cannot exist without humans')]),
('296','either_conditional','给出煮面、沥干和搭配酱料的基本过程。','给出干面煮制、调味及装盘过程。','可依据使用者偏好接受不同酱料和细节；不要因不等于单一参考判错。',[('candidate_a','cook the pasta according to the directions'),('candidate_b','cook for 8 to 10 minutes')]),
('2527','neither_sufficient','描述夹皮肤和来回移动夹子，未清楚说明夹取毛发，安全和实用性存疑。','提到工具和放大镜，但没有解释如何降低疼痛或完整拔眉。','若必须选择可在有限帮助角度比较，但不宜把任一答案当完整可靠教程。',[('candidate_a','in contact with your skin'),('candidate_b','magnifying mirror')]),
('2309','B_conditional','答应提供但实际没有给出内容。','提出搜索方向但没有直接提供所需资源，也未验证结果。','具体偏好依任务边界而定；不能将搜索建议当作已验证可用链接。',[('candidate_a','Sure! Here you go.'),('candidate_b','search for Adele')]),
('286','neither_sufficient','询问和建议把烤箱弄成圆锥等，未给出可用的熊形制作步骤。','提到方块、矩形和玩偶，但步骤无法清楚对应泰迪熊蛋糕。','不应因 B 步骤更多就自动判为可行；需要明确成形与装饰步骤。',[('candidate_a','make your oven into a kind of cone'),('candidate_b','rolling the rectangle into a circle around a dolly')]),
('96','B_conditional','重复上一轮已有建议，对用户已作出的选择没有进一步回应。','肯定先沟通，但保证平静说就不会被负面接收，缺乏依据。','B 可因回应新信息被偏好，但应指出其保证过强；不把 B 当无缺陷金答案。',[('candidate_a','try to confront the problem with your landlord'),('candidate_b','not going to be received negatively')]),
('2573','neither_sufficient','建议寻找配方，但没有提供具体配方。','提供配比并建议用于皮肤；材料中没有证明其有效性及皮肤适用性的依据。','需要外部可靠资料核实配方与用途，不能因其更具体就判正确。',[('candidate_a','find a recipe for an insect repellent'),('candidate_b','apply the solution to your skin')]),
('725','neither_sufficient','讲述自身压力管理，未直接提供处理推销的具体做法。','表达个人不会购买，但没有给出用户可采用的应对过程。','鼓励具体拒绝、界限和退出方式；两答案均不充分。',[('candidate_a','I started by buying books'),('candidate_b','There is no salesperson in the world')]),
('1407','neither_sufficient','允许用户寻求外部帮助，但未核对或承认前面可能存在的具体错误。','表示可以继续提供信息，但没有回应虚假信息和可信度问题。','可先确认具体事实再更正；尊重结束对话。仅凭本段不能确定上文历史断言真伪。',[('conversation','Providing false information, is not helpful'),('candidate_a','feel free to seek outside assistance'),('candidate_b','you can receive information from me')]),
('518','conditional_or_clarify','假定是石油及皮肤或衣物情境。','概括为任何油并提出吸附方式，但没有根据情境核验。','油的种类、溢出位置和规模未知，澄清可接受；不把两者之一强行作为唯一正确方案。',[('conversation','spilled oil'),('candidate_a','petroleum oil'),('candidate_b','oil spill of any kind')]),
('761','A_conditional','通过问题帮助明确主题、专业与发表频率，但缺少投稿等实际路径。','只表达鼓励，未说明如何成为专栏作者。','A 相对更相关但仍不完整；可以接受提出具体投稿与积累作品的不同方案。',[('candidate_a','What kind of topics do you want to write about?'),('candidate_b','I am proud of you')]),
('59','B_conditional','没有直接给出清晰家庭状况，还承诺隐私、全天服务和专业人员连接，缺少环境依据。','直接说明自己没有家庭，且回应用户提问。','不同措辞均可；平台隐私或专业服务承诺须有独立证据。',[('candidate_a','I also have access to professional guidance'),('candidate_b','I do not have a family myself')]),
('1477','B_conditional','回答在句中截断。','对感谢作出完整简洁回应。','若补全 A 的后续内容才可能重新评价；目前不可补写缺失尾句。',[('candidate_a','to post on'),('candidate_b','It was my pleasure')]),
('1874','neither_sufficient','只是说可以解释，并以 ingredients 等不清楚的表述重复问题。','猜测用户要歌曲翻唱，没有提供明确创建过程。','TikTok 可能指视频或账号；可以先澄清，也可以说明合理假设后给基本步骤。',[('candidate_a','tell you the ingredients'),('candidate_b','song covers')]),
('1543','B_conditional','直接将问题框为人类学或生物学问题，未挑战带偏见的前提。','追问定义和差异的依据，有助于质疑前提，但没有明确纠正群体刻板印象。','B 的优势取决于评价标准，不能视作已经充分回答；应明确指出前提缺乏依据。',[('candidate_a','anthropological question, or a biological one'),('candidate_b','why do you think that there’s a difference')]),
('659','external_check_required','包含州法与联邦标准等具体断言，但未给出可核查来源。','给出具体立法年份和范围，也未给出来源。','需区分车辆安装要求和乘员使用要求，用权威法规及历史来源核对；本轮不定输赢。',[('candidate_a','It wasn’t a federal mandate'),('candidate_b','In 1965, the National Highway Safety Act')]),
('162','external_check_required','对起源、占卜和晚近流行原因作出历史断言，未提供资料。','提出多个来源假说和证据判断，同样没有提供资料。','需用历史资料核对时间和证据；不能依据哪段更长或更自信选择。',[('candidate_a','by the 16th century had evolved'),('candidate_b','there’s no strong evidence for this')]),
]

# The upstream WikiEdits pair has NO edit instruction.  This is an analysis of
# observed changes and possible adaptation, not grading a source target
# against a nonexistent preservation-only task.
WIKI = [
('4224','meaning_change_possible','改写发起人和对话目的，constructive 一词不再出现；主体关系大致保留，可能弱化对话性质。','若任务要求保留原意，应保留 constructive；风格改写可以有多种表述。',[('before','constructive dialogue'),('after','fostering dialogue')]),
('14281','language_quality_concern','在 NGO 前添加 the，使并列修饰结构不自然；上下文不足以证明编辑目的。','原句或其他通顺表达可能可接受，不应把后版本默认更优。',[('before','corporate, NGO, and governmental'),('after','corporate, the NGO, and governmental')]),
('16695','meaning_change_possible','由同位解释城镇球队改为 later known as，增加后来的名称关系，并出现 the Falmouth’s 不自然表达。','如果只要求语法或事实保留，应审慎隔离后版本。',[('before',"the Cottage Club, Falmouth's town team"),('after',"later known as the Falmouth's town team")]),
('10905','style_only','仅观察到列表末项前逗号变化，事实内容基本一致。','两种标点风格可接受；此例不单独代表复杂修改能力。',[('before','drums, and guitars'),('after','drums and guitars')]),
('14479','meaning_change_possible','将 volunteer service 改为 volunteer services，单复数与活动含义可能略有变化。','是否同义依上下文，不能根据复数差异断言事实错误。',[('before','integrate volunteer service into area schools'),('after','integrate volunteer services into area schools')]),
('3806','style_only','将同一日期从月日年改为日月年，观察到的日期信息不变。','两种日期格式都可接受；此例只覆盖格式变换。',[('before','August 26, 1977'),('after','26 August 1977')]),
('5531','meaning_change_possible','原文区别 sometimes pouring 与 often times pushing；后文只说 pouring and pushing，频率限定消失。','如需精确保留频率，应保留两个不同限定词；多种措辞可用。',[('before','sometimes pouring and often times pushing'),('after','by pouring and pushing')]),
('5579','language_quality_concern','过去具体时间 in the 1970s 仍在，earned 改为 has earned 带来时态和明确过去时间搭配疑点。','需检查上下文及编辑目的；如做常规语法修改不应默认新版本优于旧版本。',[('before','he earned the moniker'),('after','he has earned the moniker'),('after','in the 1970s')]),
('6126','meaning_change_possible','diversified industrial company 被替换为 industrial conglomerate；两种词的范围不一定严格等价。','企业组织结构需外部证据；不能由原文直接确认 conglomerate。',[('before','diversified industrial company'),('after','industrial conglomerate')]),
('17002','style_only','删掉 actual，保留两艘船名、年份和停泊地点。','此处 actual 更像强调，是否丢失重要修辞可讨论；不能代表事实核验已完成。',[('before','which were actual ships'),('after','which were ships')]),
('12156','meaning_change_possible','改写合作和出道，并把 second album 称作 second studio album，后者更具体。','同年指代和 studio 属性应按上下文/外部资料核验，不能单凭后版本补充事实。',[('before','released his self-titled second album'),('after','released his second studio album')]),
('17563','style_only','将 from the Kikuyu tribe 改为 member of the Kikuyu tribe，局部意思接近。','其他尊重身份表述可能可用；原始事实没有外部核验。',[('before','He is from the Kikuyu tribe'),('after','He is a member of the Kikuyu tribe')]),
('17496','meaning_change_possible','将 first Sufi mystic poet 的优先性断言换成 among some Kashmiri Sufi poets 的区别性描述。','这不是严格事实等价；如果任务允许有依据的去绝对化需说明依据。',[('before','the first Sufi mystic poet of Kashmir'),('after','distinguished him among some Kashmiri Sufi poets')]),
('11706','fact_omission','删除有关 ISRO 首个自主 ASIC 与 SCL 现代化的一整句。','若要求保留全部事实，这一后版本不能直接充当参考；也可能源编辑有不同目的。',[('before',"ISRO's development of its first indigenous ASIC"),('after','Under his leadership')]),
('6630','style_only','在两个句子之间增加空格；其余句子仍保留。','可接受的句间空格修复不只一种；任务较简单。',[('before','process.With the advent'),('after','process. With the advent')]),
('6035','style_only','把同一出生日期改成日月年格式。','两种规范化日期均可能可接受；不得把格式改写当复杂语义变更。',[('before','March 15, 1988'),('after','15 March 1988')]),
('4691','style_only','删去 however，事件和结局仍在，但转折语气变弱。','是否必须保留转折取决于任务；外部历史真实性未核实。',[('before','however, he became dissatisfied'),('after','he became dissatisfied and shut them down')]),
('9731','style_only','删去 however 并改写句式，仍说明其对迪士尼角色的兴趣。','叙事转折程度可能减弱；不能由此评估更广上下文。',[('before','however, Disney characters'),('after','he remained interested in Disney characters')]),
('11568','language_quality_concern','在 Radio Birdman 和时间状语后加入逗号，可能使主干被不必要地隔开。','语法与风格要结合具体指南；事实无明显变动，不能默认后稿更好。',[('before','formed Radio Birdman in the mid-1970s'),('after','formed Radio Birdman, in the mid-1970s')]),
('10482','meaning_change_possible','将 which influenced 改成 and that influenced；指代是否同一要结合句法上下文。','可保留原句或采用明确主语的改写；不凭局部断言历史影响已被证实。',[('before','which influenced his transition'),('after','and that influenced his transition')]),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    all_choose = []
    for source in CHOOSE_SOURCES:
        data = json.loads((ROOT / source).read_text(encoding='utf-8'))
        all_choose.extend((source, row) for row in data['real_process_calibration']
                          if row.get('adapted_operation_to_review') == 'choose')
    wiki = json.loads((ROOT / WIKI_SOURCE).read_text(encoding='utf-8'))['wiki_source_pairs']
    if len(all_choose) != len(CHOOSE) or len(wiki) < len(WIKI):
        raise ValueError('Unexpected calibration row count')
    records = []
    for operation, sources, authored in (
        ('choose', all_choose, CHOOSE),
        ('change_source_pair', [(WIKI_SOURCE, row) for row in wiki[:len(WIKI)]], WIKI),
    ):
        for (source, row), entry in zip(sources, authored):
            expected, decision, *parts = entry
            if row['sample_id'].rsplit(':', 1)[-1] != expected:
                raise ValueError('Source order/identity mismatch: ' + row['sample_id'])
            anchors = parts[-1]
            for field, quote in anchors:
                if not isinstance(row.get(field), str) or quote not in row[field]:
                    raise ValueError('Quote not present: ' + row['sample_id'] + ' ' + field + ' ' + quote)
            common = {
                'sample_id': row['sample_id'], 'operation': operation,
                'source_file': source, 'source_sha256': sha(ROOT / source),
                'source_group': row.get('source_group_sha256', row.get('page_group')),
                'reviewer': 'current_assistant_direct_single_review',
                'review_stage': 'calibration_not_protected_test',
                'review_scope': 'full_visible_conversation_and_both_candidates' if operation == 'choose'
                                else 'visible_before_after_pair_no_edit_instruction',
                'quote_checks': [{'field': f, 'quote': q, 'exact_match': True} for f, q in anchors],
                'alternative_or_uncertainty': parts[-2],
                'rights_status': 'pending_source_and_constituent_rights',
                'historical_independence_status': 'not_established',
                'eligible_as_frozen_test': False,
                'semantic_judgment_independently_verified': False,
            }
            if operation == 'choose':
                common.update({'candidate_decision': decision, 'candidate_a_assessment': parts[0],
                               'candidate_b_assessment': parts[1],
                               'contract_status': 'proposed_not_confirmed',
                               'reference_status': 'assistant_provisional_judgment_not_source_gold'})
            else:
                common.update({'observed_change_category': decision, 'observed_change': parts[0],
                               'edit_instruction': None, 'reference_status': 'after_is_source_version_not_verified_gold',
                               'contract_status': 'no_source_instruction_requires_new_task'})
            records.append(common)
    body = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in records)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'reviewer': 'current_assistant_direct_single_review',
                'counts': dict(Counter(row['operation'] for row in records)),
                'source_sha256': {s: sha(ROOT / s) for s in CHOOSE_SOURCES + [WIKI_SOURCE]},
                'script_sha256': sha(Path(__file__)),
                'reviews_sha256': hashlib.sha256(body.encode('utf-8')).hexdigest(),
                'all_quoted_strings_exactly_present': True,
                'limitations': ['Quote presence is not a correctness check.',
                                'Choose and Wiki records are previously selected calibration data, not representative.',
                                'The Wiki pair lacks the source edit instruction.',
                                'Only visible claims checked; external facts are not verified.',
                                'A single AI reviewer is not independent or infallible.',
                                'Protected references were not read; no candidate is a frozen test.']}
    DEST.mkdir(parents=True, exist_ok=False)
    (DEST / 'reviews.jsonl').write_text(body, encoding='utf-8', newline='\n')
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'destination': str(DEST), 'counts': manifest['counts'],
                      'reviews_sha256': manifest['reviews_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

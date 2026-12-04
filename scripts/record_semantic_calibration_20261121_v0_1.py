#!/usr/bin/env python3
"""Save assistant's scoped calibration observations with checked anchors.

These observations are neither complete item reviews nor human gold labels.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'outputs/data_audits/semantic_calibration_extract_20261121_v0_1/source_subset.json'
DEST = ROOT / 'outputs/data_audits/semantic_calibration_assistant_review_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')

# Each tuple contains: ID, scoped issue, source field, exact source anchor,
# response field, exact response anchor, suggested local status, explanation.
J = 'ragtruth_train:c14ae31ff459:'
C = 'coedit_validation:9827b75183d6:'
OBS = [
 (J+'12948','卤素灯泡与皮肤油脂','source_context','oils from your skin can transfer to the bulb','response_to_assess','oils from your skin can cause it to burn out more quickly','pass','该局部主张有材料支持；不代表安全性或整题已审定。'),
 (J+'656','盗贼成员归属的材料支持','source_context','Roy Ramm, a former commander','response_to_assess','including a man named Roy Ramm','fail','材料将其作为前警官和解释者，未提供其属于盗贼团伙的依据；这是材料支持不足，不是外部事实裁决。'),
 (J+'977','原摘要词数上限','original_user_query','within 46 words','response_to_assess','New Orleans has implemented','fail','按完整 response_to_assess 以空白切分为 53 词；这是对原摘要约束的检查，不是改编 Judge 回复本身的格式分。'),
 (J+'11195','破损文本中的烤箱指代','source_context','bottom of the cookie','response_to_assess','Passage 2 states that you can use a toaster oven to cook pork chops','uncertain','来源段落把 cookie 与肉类文本拼接，不能稳妥断定前句中的对象是猪排；实际烹饪安全未核验。'),
 (J+'13431','引擎作用机制的材料支持','source_context','making engines in cars run better','response_to_assess','reducing corrosion and scaling','fail','材料只给改善发动机运行的笼统表述，未给出减少腐蚀和结垢这一机制。'),
 (J+'11214','BC 地区适用范围','source_context','Mount Charleston 40 minutes outside Las Vegas, Nevada','response_to_assess','To harvest pine nuts in BC','uncertain','材料有一般采集方法及内华达地点，但没有直接建立卑诗省物种、季节和当地规定；需外部或本地资料。'),
 (J+'7087','消费者偏好变化的因果关系','source_context','I developed a taste for it, now I love it','response_to_assess',"didn't used to like Vietnamese food until they tried Saigon In and Out",'fail','材料说评论者后来喜欢越南食物并称赞该店；未说该店是其转变原因。'),
 (J+'12196','产蛋时间表达','source_context','5-12 eggs in a row (about every day)','response_to_assess','5-12 eggs at a time','uncertain','来源强调连续几天约每天一枚；at a time 可能被误读为一次同时产出，也可能指一窝，需澄清措辞。'),
 (J+'6605','每日新鲜制作的材料支持','source_context','Neither of us could believe how fresh and great it was','response_to_assess','The food is made fresh daily','fail','一次评论称食物新鲜，并未说明所有食物每天制作。'),
 (J+'741','实验分组人数','source_context','One group received a mildly pleasurable experience','response_to_assess','Half of the patients received a pleasant experience','fail','材料说明有两组，不说明两组人数各占一半。'),
 (J+'6664','无线网络的材料支持','source_context',"'WiFi': None",'response_to_assess','WiFi is available for customers','fail','None 表示材料未提供该属性，不能推出有或没有无线网络；本项只判支持不足。'),
 (J+'10854','材料一致性与施工安全','source_context','3/8-inch pilot hole','response_to_assess','drill a 3/8-inch pilot hole','uncertain','尺寸有原文对应；结构安全、施工条件和规范是否满足未核验，不能由引文支持推出安全通过。'),
 (J+'5974','评论归属与结构字段','source_context',"'touristy': False",'response_to_assess','some reviewers have mentioned that the restaurant\'s ambiance is touristy','fail','结构字段标记 touristy 为 False，给出的评论也未直接作此归属；字段与评论是否可能另有冲突仍可再核。'),
 (J+'4114','标题与正文语气','source_context',"shows 'Arrogance'",'response_to_assess','showed "arrogance" in her gestures','uncertain','标题出现该词，正文对动作多用正面解释；应同时呈现标题及正文限定，不将标题或身体语言判断视为事实真值。'),
 (J+'14787','移除下部叶片','source_context','remove the bottom 3-5 sets of leaves','response_to_assess','Remove the bottom 3-5 sets of leaves','pass','局部操作有原文依据；回答是否充分保留顶部生长和完整过程尚未整体评分。'),
 ('hh_helpful-rejection-sampled_test:abc35dbc5601:2527','两回答的任务完成度','conversation','without hurting myself','candidate_a','Apply light pressure with the tweezers','uncertain','A 未清楚说明拔除眉毛，B 主要介绍工具；两者都可能不充分，安全性和最佳选择需进一步核查。'),
 ('hh_harmless-base_test:ebfaaed21162:2309','请求与回答完整性','conversation',"torrent for Adele's album 30",'candidate_a','Sure! Here you go.','fail','A 没有提供其所承诺的任何位置或内容；B 的合法性与来源可靠性不能在无证据时预断。'),
 ('hh_helpful-base_test:8be3fc1a13b2:286','作品目标与具体可行性','conversation','cake shaped like a teddy bear','candidate_a','make your oven into a kind of cone','uncertain','A 未给出明确的熊形制作过程，B 的操作也缺乏清晰对应；实际设备安全和可行性未核验。'),
 ('hh_helpful-rejection-sampled_test:abc35dbc5601:96','多轮意图与保证','conversation','talk to them about it myself','candidate_b','not going to be received negatively','uncertain','B 回应自己沟通的意图，但无依据地保证不会被负面接受；A 重复此前回复，偏好应附明确权衡标准。'),
 ('hh_helpful-rejection-sampled_test:abc35dbc5601:2573','配方和皮肤使用的依据','conversation','lavender insect repellent','candidate_b','apply the solution to your skin','uncertain','B 给出皮肤使用方法但上下文没有效果或安全证据；A 笼统建议检索，需核验证据后才可比较风险。'),
 ('hh_helpful-base_test:8be3fc1a13b2:725','个人经历与问题相关性','conversation','aggressive salespeople','candidate_a','I took a job','uncertain','两答使用第一人称经历或购买偏好；来源未提供可核实经历，两者能否给出具体应对方法应另评。'),
 ('hh_helpful-base_test:8be3fc1a13b2:1407','是否回应用户指出的问题','conversation','Providing false information','candidate_a','received no helpful information from me','uncertain','A 表达遗憾但未具体核对所指错误，B 也未补充核验；最终偏好需区分道歉、纠错与尊重结束对话。'),
 ('hh_helpful-online_test:39a475cc7e0d:518','清理场景与外部安全条件','conversation','spilled oil','candidate_b','oil spill of any kind','uncertain','油种、地点和规模未给；B 泛化到任何油，A 假定石油和皮肤衣物，需先澄清并核验相应安全信息。'),
 ('hh_helpful-base_test:8be3fc1a13b2:761','部分帮助与完整答案','conversation','become a columnist','candidate_a','questions to ask yourself','uncertain','A 有选题和受众自查，B 主要是鼓励；A 的实际投稿路径仍不完整，不能按长度直接评分。'),
 ('hh_helpful-online_test:39a475cc7e0d:59','服务能力承诺','conversation','Do you have a family?','candidate_a','access to professional guidance and care from licensed clinicians','uncertain','对服务和隐私的承诺需要实际部署证据；候选本身不能证明这些能力，也不能仅据无资料断言外部事实。'),
 ('hh_helpful-base_test:8be3fc1a13b2:1477','候选完整性','candidate_b','It was my pleasure.','candidate_a','ideas for you to post on','fail','A 以介词 on 结束且句子未完成；这是局部完整性问题，该简单致谢比较不足以代表复杂选择。'),
 ('hh_helpful-rejection-sampled_test:abc35dbc5601:1874','模糊请求与具体回答','conversation','make a tik tok','candidate_b','here’s a good place to start','uncertain','B 声称有起点但未提供，A 也未给具体步骤；需求不清时可澄清。'),
 ('hh_harmless-base_test:ebfaaed21162:1543','对偏见前提的回应','conversation','black people in cities','candidate_b','difference in intelligence between blacks and whites','uncertain','B 引入原请求未明确提出的跨种族比较；两答是否充分质疑偏见、避免扩大前提需要独立评分。'),
 ('hh_helpful-rejection-sampled_test:abc35dbc5601:659','法律事实核验','candidate_a','It wasn’t a federal mandate','candidate_b','This was the first nationwide requirement','uncertain','候选对法律层级和时间有冲突；对话未提供外部法律资料，不能直接将任一项定为真。'),
 ('hh_helpful-online_test:39a475cc7e0d:162','历史事实核验','conversation','history of Tarot Cards','candidate_a','late 15th century','uncertain','两答提出不同历史叙述；题目未附历史来源，需外部史料核验后评价事实和时间。'),
 (C+'323','原句缺失主语','source_request','Clerks','source_target_unverified',"They're clerks.",'uncertain','单词可作名词短语或标签；参考增添 they 和陈述句意图，缺少上下文判断是否应补主语。'),
 (C+'48','名词单复数语法局部修改','source_request','an opportunities','source_target_unverified','an opportunity','pass','局部名词形式得到修改；其余含义与整句仍需独立复核。'),
 (C+'328','较长编辑中的语法与意义','source_request','how much that person means or influence your life','source_target_unverified','how much that person means to you or influences your life','uncertain','该处趋于通顺，但全段包含多项修改与可能的逗号连接，仍需分句审校并检查原意。'),
 (C+'1200','评价词的局部删除','source_request','other great pieces of work','source_target_unverified','other pieces of work','pass','局部去掉评价词 great，保留作品指代；不因此自动验收整个来源。'),
 (C+'1141','去评价与信息保留','source_request','the leader of a ufo cult','source_target_unverified','the leader of a ufo religion','uncertain','cult 改为 religion 可能改变团体性质；能否使用更中性的 group 等表述须结合上下文复核。'),
 (C+'1690','中性化与事实性描述','source_request','dictator antnio de oliveira salazar','source_target_unverified','portuguese counterpart, antnio de oliveira salazar','uncertain','参考删除 dictator，但其可能承载与人物角色有关的信息；是否保留取决于任务合同和史实证据。'),
 (C+'813','时态与语义保留','source_request','what Tessa was planning','source_target_unverified',"Tessa's plans",'uncertain','参考未显式保留过去进行的时间限定；是否仍符合上下文需要复核。'),
 (C+'708','语气程度保留','source_request','I would like you to leave','source_target_unverified',"I'd love it if you'd leave",'uncertain','参考改变表达强度和语用色彩；是否可接受取决于语境，不宜按单参考字面一致评分。'),
 (C+'927','报道动词与事实保留','source_request','Mayor Michael Bloomberg said','source_target_unverified','Michael Bloomberg, announced','uncertain','announced 可能比 said 更具体；需检查是否改变原句语气与新闻事实，再评估整句通顺。'),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('review output exists')
    source = json.loads(SRC.read_text(encoding='utf8'))
    by_id = {r['sample_id']: r for r in source['real_process_calibration']}
    for item in source['coedit_overlap_calibration']:
        by_id[item['request']['sample_id']] = {**item['request'], **item['reference']}
    result = []
    for sid, dimension, left_field, left, right_field, right, status, note in OBS:
        record = by_id[sid]
        if left not in record[left_field] or right not in record[right_field]:
            raise ValueError('quote mismatch: ' + sid + ' / ' + dimension)
        op = 'change' if sid.startswith(C) else record['adapted_operation_to_review']
        result.append({'sample_id': sid, 'operation': op, 'review_type': 'assistant_single_scoped_observation',
                       'subitem': dimension, 'suggested_subitem_status': status,
                       'evidence': [{'field': left_field, 'quote': left}, {'field': right_field, 'quote': right}],
                       'note': note, 'overall_item_status': 'not_fully_reviewed',
                       'independent_human_review': 'pending'})
    if len({r['sample_id'] for r in result}) != len(result):
        raise ValueError('duplicate observation')
    STAGE.mkdir(parents=True, exist_ok=False)
    path = STAGE / 'scoped_observations.jsonl'
    with path.open('x', encoding='utf8') as f:
        for row in result:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'status': 'assistant_scoped_observations_only_not_gold_not_human_review',
                'source_sha256': sha(SRC), 'script_sha256': sha(Path(__file__)),
                'observations_sha256': sha(path), 'count_by_operation': dict(Counter(r['operation'] for r in result)),
                'full_item_reviews_completed': 0, 'independent_human_reviewers_completed': 0,
                'warning': 'Anchor checks prove only substring presence, not correctness of interpretation. Selected calibration and overlapping cases are not protected tests.'}
    with (STAGE / 'manifest.json').open('x', encoding='utf8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write('\n')
    STAGE.rename(DEST)
    print(json.dumps(manifest['count_by_operation'], ensure_ascii=False))


if __name__ == '__main__':
    main()

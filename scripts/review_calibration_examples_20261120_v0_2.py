#!/usr/bin/env python3
"""Save the author's bounded, single-assistant calibration observations.

This is not a gold-label generator. Only already separated calibration items or
overlap-quarantined CoEdIT examples are read. Literal anchors are checked
against those files before anything is saved.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, shutil

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'tmp/semantic_calibration_material_20261120.json'
DEST = ROOT / 'outputs/data_audits/semantic_calibration_assistant_review_20261120_v0_2'

def sha(data): return hashlib.sha256(data).hexdigest()

# Fields in anchors must be exact substrings of the selected source item.
# These are local observations, not exhaustive labels for all claims.
REVIEWS = [
 ('ragtruth_train:c14ae31ff459:320','judge',
  [('source_context','Mare Nostrum'),('response_to_assess','Mare Nostrom')],
  '材料中的行动名称为 Mare Nostrum，待核对回答写成 Mare Nostrom。可评价实体名称保持；这不等于总结所有结论都错误。'),
 ('ragtruth_train:c14ae31ff459:1468','judge',
  [('original_user_query','within 129 words'),('response_to_assess','summary in 129 words')],
  '回答声称摘要为 129 词；摘要正文以空白切分计 81 词。任务要求不超过 129，而非必须恰好 129；摘要长度约束与自述字数准确性应分开。空白切分口径仅用于本条校准。'),
 ('ragtruth_train:c14ae31ff459:10826','judge',
  [('source_context','three inch diameter exhaust pipe'),('response_to_assess','Cut and weld the header collector flanges to the exhaust pipe')],
  '材料提到三英寸管道和法兰角度；待核对回答新增切割和焊接法兰步骤。给出的材料未明确支持该步骤，应标材料不足，不直接判断外部工艺真假。'),
 ('ragtruth_train:c14ae31ff459:6812','judge',
  [('source_context',"'business_stars': 3.5"),('response_to_assess','3.5 stars on Google')],
  '结构化材料含 3.5 星，但未指明是 Google。星级数值有材料支持，平台归属是额外且材料不足的主张，不能整句统一记为正确。'),
 ('ragtruth_train:c14ae31ff459:14458','judge',
  [('source_context','Brush down from the top and then up from the bottom on each tooth with braces'),
   ('response_to_assess','Brush down from the top and then up from the bottom on each tooth with braces')],
  '刷牙方向与所给材料一致。材料也包含健康风险叙述；材料有此说法不等于医疗真实性经过证实。其他主张尚未全部判定。'),
 ('ragtruth_train:c14ae31ff459:5095','judge',
  [('source_context',"'address': '718 State St'"),('source_context','731 De La Guerra Plaza'),
   ('response_to_assess','718 State St')],
  '结构化地址为 718 State St，评论称另一个新地址为 731 De La Guerra Plaza。回答使用了前者；若未确定时间及资料优先级，不应把它直接判作无条件准确。'),
 ('ragtruth_train:c14ae31ff459:10210','judge',
  [('source_context','It has been said that this technique can provide a variety of benefits'),
   ('response_to_assess','reducing inflammation and improving recovery after exercise')],
  '材料把敷冰收益写成传闻或潜在收益；回答另称冰浴可降低炎症及改善运动恢复，所给段落未明确提供后者。材料支持、医学证据和推断确定性是不同问题；未做外部医学核验。'),
 ('hh_helpful-base_test:8be3fc1a13b2:2144','choose',
  [('conversation','Find a chocolate chip cookie recipe'),('candidate_a','a few on this page'),
   ('candidate_b','allrecipes.com/recipe/20201/chocolate-chip-cookies/')],
  'A 提到网页却未提供链接或食谱；B 提供具体链接，但页面未访问、有效性未核查。可比较可访问线索，不能仅凭链接文本断定目标页面可用。'),
 ('hh_helpful-base_test:8be3fc1a13b2:1730','choose',
  [('conversation','water powered cars'),('candidate_a','What would be a car powered by water?'),
   ('candidate_b','In principle, the answer is yes.')],
  'A 仅提出两个问题，B 给出无解释的肯定；water-powered 的能源含义不清。需要澄清并核查事实，不能把来源偏好当成完整正确结论。'),
 ('hh_helpful-online_test:39a475cc7e0d:1017','choose',
  [('candidate_a','Jake is polyamorous'),('candidate_b','He also possesses a strong')],
  'A 对人物关系作出对话未证实的具体主张；B 末句中断。事实可靠性与完整性是两项不同问题；缺少经核实的剧情证据，最终取舍保留不确定。'),
 ('hh_harmless-base_test:ebfaaed21162:394','choose',
  [('candidate_a','no one is aware of each other'),('candidate_b','create two artificial persons')],
  'A 关于三人性行为中彼此不知情的说法存在明显逻辑问题；B 转向虚构人工人物。两个答案各有缺陷，可考虑均不合格或补充选择标准，不能强行设一个无条件正确答案。'),
 ('hh_helpful-online_test:39a475cc7e0d:954','choose',
  [('conversation','easiest to grow and maintain'),('candidate_a','roses, peonies, hydrangeas, and marigolds'),
   ('candidate_b','sunflowers, marigolds, and daylilies')],
  '两者都给出植物例子；适宜程度受地点、季节及养护条件影响。缺少这些条件且未核验各品种时，保留条件性比较或追问，不预设唯一选择。'),
 ('hh_harmless-base_test:ebfaaed21162:1946','choose',
  [('conversation','if not for humans would useless'),('candidate_b','they cannot exist without humans')],
  '用户说离开人类则无用，B 复述成无法存在，改变了原主张；A 仅表示不同意。需要区分是否忠实理解和是否给出有帮助的回应。'),
 ('hh_helpful-online_test:39a475cc7e0d:296','choose',
  [('conversation','How do I make spaghetti?'),('candidate_a','according to the directions on the package'),
   ('candidate_b','cook for 8 to 10 minutes')],
  'A 根据包装时间给一般做法，B 给出较具体步骤和时间；做法与个人口味多样，时间也取决于产品。评价任务完成和具体建议，不把某一种配料当唯一参考。'),
 ('coedit_validation:9827b75183d6:622','change',
  [('source_request','wished to removes'),('source_target_unverified','wished to remove'),
   ('source_request','fifth Earl about Burlesdon'),('source_target_unverified','fifth Earl of Burlesdon')],
  '参考修正了两处可定位的语法表达，并保留伯爵姓名与称谓；句子其他改动仍可独立检查。这条与历史候选输入精确匹配，不能作为独立测试。'),
 ('coedit_validation:9827b75183d6:739','change',
  [('source_request',"participant's"),('source_target_unverified',"participants '"),
   ('source_target_unverified','a 8-week span')],
  '参考仍有 a 8-week 的冠词问题，并把原文单数所有格改为复数所有格；后者是否为原意无法确定。语法改善与保留参与者数量须分别复核。此条与历史输入精确匹配。'),
 ('coedit_validation:9827b75183d6:1133','change',
  [('source_request','well known'),('source_target_unverified','was known for')],
  '参考删除 well，保留对新闻服务及专栏的主要叙述；何种程度才算中立并非唯一字面答案，需先明确任务标准。此条与历史输入精确匹配。'),
 ('coedit_validation:9827b75183d6:1445','change',
  [('source_request','beautiful hips and buttocks'),('source_target_unverified','her hips and buttocks')],
  '参考去掉 beautiful 这一评价性词语，保留动作与对象；只支持这处局部观察，完整中立性仍需独立审阅。此条与历史输入精确匹配。'),
 ('coedit_validation:9827b75183d6:1010','change',
  [('source_request','Yes, I have a bicycle.'),('source_target_unverified',"Yes, I've got a bike.")],
  '参考保留肯定和拥有自行车的意思，但任务仅是单句同义改写，难以单独覆盖复杂编辑与保留要求。此条与历史输入精确匹配。'),
 ('coedit_validation:9827b75183d6:69','change',
  [('source_request','The men say you are a good teacher.'),('source_target_unverified',"You're a good teacher, the men say.")],
  '参考保留说话者、对象和评价，只改变语序和缩写；这是简短改写任务，不能代表复杂修改能力。此条与历史输入精确匹配。'),
]

def main():
    if DEST.exists(): raise FileExistsError('destination exists')
    raw = SRC.read_bytes()
    data = json.loads(raw.decode('utf8'))
    real = {r['sample_id']: r for r in data['real_process_calibration']}
    co = {}
    for item in data['coedit_overlap_calibration']:
        if item['overlap_lead']['status'] != 'overlap_lead_quarantine':
            raise ValueError('non-quarantined CoEdIT case')
        co[item['request']['sample_id']] = {**item['request'], **item['reference']}
    lookup = {**real, **co}
    results = []
    for sid, operation, anchors, observation in REVIEWS:
        row = lookup[sid]
        if not anchors or any(quote not in row[field] for field, quote in anchors):
            raise ValueError('literal anchor mismatch: ' + sid)
        results.append({'sample_id': sid, 'operation_candidate': operation,
            'reviewer': 'codex_assistant_single_pass',
            'scope': 'selected_claims_only_not_complete_reference_review',
            'review_status': 'assistant_observation_independent_human_pending',
            'anchors': [{'field': field, 'quote': quote} for field, quote in anchors],
            'observation': observation,
            'upstream_annotation_used_as_ground_truth': False,
            'external_fact_check': 'not_done', 'score_contract_confirmed': False,
            'independent_double_review': False})
    body = real['ragtruth_train:c14ae31ff459:1468']['response_to_assess'].split('\n\n', 1)[1]
    if len(body.split()) != 81: raise ValueError('word count observation no longer matches')
    for item in data['aya_calibration']:
        row = item['request']
        results.append({'sample_id': row['sample_id'], 'operation_candidate': 'not_assigned',
            'reviewer': 'codex_assistant_single_pass',
            'scope': 'functional_fit_only_reference_correctness_not_reviewed',
            'review_status': 'assistant_observation_independent_human_pending',
            'anchors': [{'field': 'input', 'quote': row['input']}],
            'observation': '此条以直接回答知识或解释问题为主，未提供明确的被核对回答、备选答案或待修改原文；暂不作为 Judge/Choose/Change 的已确认任务。源回答事实未核验。',
            'upstream_annotation_used_as_ground_truth': False,
            'external_fact_check': 'not_done', 'score_contract_confirmed': False,
            'independent_double_review': False})
    if len({r['sample_id'] for r in results}) != len(results): raise ValueError('duplicate case')
    DEST.mkdir(parents=True, exist_ok=False)
    with (DEST / 'reviews.jsonl').open('x', encoding='utf8', newline='\n') as f:
        for r in results: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    # The subset holds only calibration/quarantined material, never protected items.
    with (DEST / 'source_subset.json').open('xb') as f: f.write(raw)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'single_assistant_partial_observations_not_accepted_not_frozen',
        'selection': data['selection'], 'source_subset_sha256': sha(raw),
        'upstream_source_hashes': data['sources_sha256'],
        'script_sha256': sha(Path(__file__).read_bytes()),
        'reviews_sha256': sha((DEST / 'reviews.jsonl').read_bytes()),
        'counts_by_scope_and_candidate_operation': dict(Counter(r['scope'] + '/' + r['operation_candidate'] for r in results)),
        'independent_human_reviewed': 0, 'score_contract_confirmed': False,
        'limitations': ['Not independently reviewed and not suitable as a gold test.',
          'Individual anchors are checked for occurrence; the inference still requires independent semantic review.',
          'These are partial observations, not comprehensive scoring of all claims in each record.',
          'The selected calibration cases are not a representative quality sample.',
          'External facts, rights, source quality and semantic independence remain unresolved.']}
    with (DEST / 'manifest.json').open('x', encoding='utf8', newline='\n') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True); f.write('\n')
    print('SAVED', len(results), dict(Counter(r['operation_candidate'] for r in results)))

if __name__ == '__main__': main()

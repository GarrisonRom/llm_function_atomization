#!/usr/bin/env python3
"""Save direct assistant observations on 20 selected training-side records.

The reviewer read the supplied input and target; text anchors are checked
verbatim. These are single-review observations, not labels for unseen rows.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/data_audits/expanded_source_direct_review_20261121_v0_1'

# Short anchors below are copied from the selected input and target. Notes
# distinguish text-grounded observations from external facts and open questions.
NOTES = [
 ('cnn_dailymail_1_0_subset_v0_7:', 'revise', 'partial_scope',
  'Jupiter police Chief Frank Kitzerow told reporters late Sunday', 'she adds',
  '摘要的核心事件与材料大体一致，但原文把医院死亡消息归于警长 Kitzerow，参考用 she adds 的归属不清；NEW 也像原新闻提示而非摘要内容。',
  '可保留车祸、医院死亡及通知总统等事实，用不引起归属歧义的表达。', '未核查新闻原始报道、人物隐私及再分发权利。'),
 ('tydiqa_primary:primary_task/train-00002', 'plausible_limited', 'limited_scope',
  '神聖ローマ皇帝カール6世は男子に恵まれず', '神聖ローマ皇帝カール6世は男子に恵まれず',
  '日文参考是材料中的长段摘录，涉及继承安排和法国发动攻击；它能提供回答线索，但不必把整段照抄当作唯一正确答案。',
  '允许使用日文概括继承争议及随后攻击的答案；以给定材料为准。', '仅核对给定段落，未核实历史事实或日文专业细节。'),
 ('tydiqa_primary:primary_task/train-00010', 'verify', 'limited_scope',
  'ทรงเจริญพระชนมพรรษา 72 พรรษา หรือ 6 รอบ', 'ทรงเจริญพระชนมพรรษา 72 พรรษา หรือ 6 รอบ',
  '泰文目标片段逐字出现在材料中，包含 72 岁与六轮的表述；本轮不能仅凭字符串相同就确认泰文问题与参考的完整语义。',
  '若语义核实后，允许与材料一致的泰文概述，不要求逐字复制。', '泰文语义仍需更可靠的多语种核验。'),
 ('dolly_15k:databricks-dolly-15k.jsonl:2940', 'revise', 'partial_scope',
  'business ventures which failed to prosper', 'get rich quick schemes',
  '材料说他寻找迅速致富的途径且商业尝试未能兴盛；参考的 get rich quick schemes 带有原文没有明确给出的方案性质或贬义，并将概括写得更绝对。',
  '可写他试图快速获得财富和保障，商业尝试未能兴盛，去世时负债；允许简洁措辞。', '未独立核实其生平。'),
 ('helpsteer3:preference/train:37105:choose:produce', 'revise', 'limited_scope',
  'Hello! How can I help you today?', 'Hello! How can I help you today?',
  '输入候选中已有与目标完全相同的回答；若把候选也提供给生成模型，任务会退化成可直接复制候选。来源语言字段是 italian，实际对话与目标为英语。',
  '作为纯生成任务需另行定义只含原对话的输入，并允许其他自然问候；若比较候选则应改为比较任务。', '此项只检查已保存的数据视图，不代表现有全部训练脚本都使用这一输入。'),
 ('v010:anli:19279e72901186969cbe4d52', 'revise', 'partial_scope',
  'often controlled by governorates', 'nothing about the number of existing governates, nor the frequency',
  's1 的参考标签为 entailment，附带理由却指出材料没有频率信息，二者明显不一致；s3 将 administrative 与 political 当作必然矛盾也需要更强依据。',
  '逐项分别核验，s1 可考虑 neutral；s2、s3 的措辞范围和解释需再判定，不能直接继承原标签。', '此处不能据一项判断断言整套 ANLI 或全部派生参考有误。'),
 ('vitaminc_train_subset:train.jsonl:195070', 'plausible_limited', 'limited_scope',
  'has caused 5 deaths as of 2 April', 'supported',
  '在相同日期、相同范围的读法下，材料给出 5，支持少于 6 的主张；参考只有标签，没有逐项证据或理由。',
  '可明确引用 5 小于 6，并标明这是材料中的历史时点，而非当前疫情事实。', '未独立核实外部统计和来源修订。'),
 ('halueval_mirror:qa/data-00000-of-00001.parquet:4943:judge:source_right', 'plausible_limited', 'limited_scope',
  'worn in Ancient Greece and surrounding regions', 'non_hallucinated',
  '被核对回答 Ancient Greece 与材料中 Ancient Greece and surrounding regions 一致；参考没有提供依据或判断理由。',
  '可以指出材料同时提到周边地区，判断答案与材料相符；其他覆盖完整地域的回答也可接受。', '未独立核实历史来源。'),
 ('v010:scifact:8471c0f9f58d2d4af241292d', 'verify', 'partial_scope',
  'stimulate MDSC accumulation through regulating G-CSF', 'supported',
  'P1 的 s3 和 s5 与 Foxk2 相关核对较接近；P2 的 s2 说通过 G-CSF 调控 MDSC accumulation，但主张还具体说 expansion 和 infiltration，摘要未直接逐词给出两者，支持范围应谨慎。',
  '可分别解释两条；对第二条说明当前证据的具体边界，允许要求更完整证据。', '医学专业事实和原研究全文未独立复核；不得把证据不足直接写成反驳。'),
 ('helpsteer3:feedback/train:36652:judge_response1', 'revise', 'fits_function',
  '--crd-name=mis-custom-resources.example.com', 'perfectly helpful',
  '待核对回答给出 kubectl delete 的 --crd-name 选项，参考却一概称其完全准确。当前官方 kubectl delete 参考页示例使用资源类型和名称，页面未列该选项；仍须按实际 kubectl 和 Lens 版本确认。',
  '应指出命令与选项需要核实，并区别直接执行 kubectl 与 Lens 内部实现；不要仅凭本页断言 Lens 使用何种内部机制。', '查阅 https://kubernetes.io/docs/reference/kubectl/generated/kubectl_delete/；页面未列选项并不证明所有版本均不存在。'),
 ('ultrachat:train_sft:19ab7e8133f4129f', 'verify', 'partial_scope',
  'at least three different CRM systems', 'After conducting research',
  '题目要求比较至少三个 CRM，参考覆盖多个维度并给出条件性建议，但并未提供可核对的调研来源和时间；价钱与支持情况可能变化。此任务主要是比较，不一定要求从候选中作唯一选择。',
  '可以用有来源和日期的证据说明各方案取舍，若用户约束不足可条件推荐或说明需要更多信息。', '本轮未核实价格、功能、支持情况，也未验证 research 的过程。'),
 ('oasst1:train:parent:222611e5-505b-40da-945d-e99c879c8038', 'revise', 'fits_function',
  'die technische Analyse, bei der sie den Aktienpreis ins Verhältnis zum Geschäftsbetrieb setzen', 'B',
  'B 将技术分析描述为把股价与企业经营联系起来，并把 chart analysis 另列；这一表述可能混淆技术分析与基本面分析。参考只保留来源排序 B，没有给出理由，不能当成唯一正确选择。',
  '可在指出 A、B 的缺点后偏向 A，或要求可靠金融资料再比较；还应说明价格预测存在不确定性。', '对投资分析术语未作外部专业核验；来源排序是偏好信号。'),
 ('ultrafeedback:data/train_prefs-00000-of-00001.parquet:21800', 'verify', 'limited_scope',
  'Alison Krauss asked Brown to join', 'A',
  'A 明确回答 Alison Krauss；B 复述的句子也把她与乐队联系起来。若任务是识别指代，两者可能都可接受，来源偏好 A 不等于 B 语义错误。',
  '允许 A 或能明确表示 her 指 Alison Krauss 的其他答案；比较时可因直接性偏好 A。', '参考没有说明偏好理由；此题偏指代识别而非复杂方案权衡。'),
 ('halueval_mirror:qa/data-00000-of-00001.parquet:4895:choose', 'plausible_limited', 'limited_scope',
  'at an elevation of 1600 ft above sea level', 'A',
  '材料给出 1600 英尺，A 与材料一致、B 说 1500；选择 A 有明确文本依据。',
  '允许指出 A 与数值相符并解释 B 的偏差；不要求固定措辞。', '模型生成候选的来源事实和实际球场海拔未外部核实；这是单一数值比较。'),
 ('helpsteer3:preference/train:36642:choose', 'plausible_limited', 'fits_function',
  '리듬/템포', '@Response 1 is better than @Response 2',
  '回应 1 逐类讨论节奏、旋律等提取思路，回应 2 主要是没有实现逻辑的伪代码；参考偏好 1 有可见依据。',
  '可偏好 1 同时说明音源分离、旋律或和弦识别受音频条件影响，工具与算法也需按用途核实。', '未逐一核实所有算法能力、工具和依赖版本。'),
 ('coedit:train.jsonl:53140', 'verify', 'partial_scope',
  'reflection off the glasses', 'reflections on the lenses',
  '参考把 glasses 具体化为 lenses，可能是眼镜语境下的合理转述，但原句也可能有其他上下文；不能仅凭词面差异判错。',
  '可保留 glasses 的歧义，同时保留太阳在身后与无需担心反光的条件关系。', '缺少上下文，不能确认 glasses 的确切所指。'),
 ('coedit:train.jsonl:35886', 'revise', 'fits_function',
  "who'd never lived in a barracks", 'did not regularly live in one',
  '原文是从未住过兵营的人，参考改成没有经常住在其中，扩大了人群，也可能把过去经历变为习惯；这不只是简化措辞。',
  '例如使用 anyone who had never lived in a barracks，同时保留会把建筑称为兵营的意思。', '具体简化表达可以不唯一。'),
 ('commitpackft_python:data/processed/commitpackft_python_permissive/data.jsonl:30139', 'verify', 'fits_function',
  'Set default scopes to read', 'scopes=reduce(or_',
  '参考新增了四个 read scope 并在创建密钥时使用 reduce；若运行在标准 Python 3 中，裸用 reduce 通常需要从 functools 导入。原文件的旧 Django 路径与 __future__ 导入不能单独确定项目运行版本。',
  '结合提交对应版本的环境、ApiKey 接口、权限语义与现有测试验证；题目没有唯一给出哪些 read scope。', '未运行代码或现有测试；来源记录列出 BSD-3-Clause 声明，仓库级权利仍需核对。'),
 ('squad:plain_text/train-00000-of-00001.parquet:414:v010:redact', 'plausible_limited', 'limited_scope',
  'accepted a star on the Hollywood Walk of Fame in March 2006.', 'accepted a star on the Hollywood Walk of Fame in March [REDACTED].',
  '目标把所指定的 2006 替换为 [REDACTED]，任务是精确一次替换；原段其他部分仍需按字符合同核对。',
  '任何与逐字符替换合同完全一致的输出都可接受。', '这是模板化字符串编辑，不代表复杂代码或跨语言修改能力。'),
 ('helpsteer3:edit/train:10351:change', 'revise', 'fits_function',
  '這三個概念需要融合在一起，缺一不可', '透過物理實驗，了解不同植物的浮力與承載力',
  '参考把第 6 项电锯操作改为较适合的浮力实验，但该条不再明显包含电，难以满足三个概念缺一不可；第 7 项也去掉了风扇和传感器，且部分方案仍较复杂。',
  '保留或重新设计适合小学生的低风险电学观察，让水生植物、灾害和电在每个活动中有实际作用；科学可行性需逐项核实。', '不能把缺少说明直接等同于完全不可行；本轮未核实当地场域与课程实施。'),
]


def strings(value):
 if isinstance(value, str):
  yield value
 elif isinstance(value, dict):
  for child in value.values():
   yield from strings(child)
 elif isinstance(value, list):
  for child in value:
   yield from strings(child)


def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
 selection = OUT / 'selected_records.jsonl'
 manifest = json.loads((OUT / 'selection_manifest.json').read_text(encoding='utf8'))
 if sha(selection) != manifest['selected_sha256']:
  raise ValueError('selection checksum mismatch')
 rows = [json.loads(x) for x in selection.read_text(encoding='utf8').splitlines() if x.strip()]
 if len(rows) != len(NOTES):
  raise ValueError('selection length mismatch')
 target_path = OUT / 'reviews.jsonl'
 if target_path.exists() or (OUT / 'manifest.json').exists():
  raise FileExistsError('review output exists')
 reviews = []
 for row, note in zip(rows, NOTES):
  prefix, status, scope, iq, rq, observation, alternatives, limits = note
  if not row['sample_id'].startswith(prefix):
   raise ValueError('selection changed: ' + row['sample_id'])
  original = row['original_record']
  input_value = original.get('input')
  target = original.get('target', original.get('reference'))
  if not any(iq in x for x in strings(input_value)):
   raise ValueError('input quote absent: ' + row['sample_id'])
  if not any(rq in x for x in strings(target)):
   raise ValueError('target quote absent: ' + row['sample_id'])
  reviews.append({'sample_id': row['sample_id'], 'operation_as_recorded': row['stratum']['operation_or_hint'],
   'source_dataset': row['stratum']['source_dataset'], 'source_pool': row['stratum']['pool'],
   'reviewer': 'current_assistant_single_direct_review', 'finding': status, 'research_scope_fit': scope,
   'input_quote': iq, 'reference_quote': rq, 'observation': observation,
   'acceptable_alternatives_or_followup': alternatives, 'limits': limits,
   'source_rights_status': 'not_cleared', 'independent_second_review': 'not_performed',
   'training_ready': False, 'usable_as_final_test': False})
 target_path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in reviews), encoding='utf8')
 out = {'status': '20_single_assistant_observations_not_dataset_approval',
  'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(reviews),
  'by_operation': dict(Counter(x['operation_as_recorded'] for x in reviews)),
  'by_finding': dict(Counter(x['finding'] for x in reviews)),
  'selection_sha256': sha(selection), 'selection_manifest_sha256': sha(OUT / 'selection_manifest.json'),
  'reviews_sha256': sha(target_path), 'script_sha256': sha(Path(__file__)),
  'limits': ['Quota-selected training-side records, not a proportionate or independent test sample.',
   'A single assistant made these observations; not all facts, languages, source rights or privacy were independently verified.',
   'Checking an exact quote does not prove the semantic interpretation.',
   'These records do not establish an error rate or approve any source dataset.']}
 (OUT / 'manifest.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'records': len(reviews), 'by_finding': out['by_finding']}, ensure_ascii=False))


if __name__ == '__main__':
 main()

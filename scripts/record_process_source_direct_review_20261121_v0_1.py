#!/usr/bin/env python3
"""Record single-assistant, training-side semantic observations with quotes."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/data_audits/process_source_direct_review_20261121_v0_1'

# Number refers to the immutable, checksum-verified selection order. Each
# finding is contextual and does not automatically change the source label.
NOTES = [
 ('revise','对比题含不可靠的绝对化断言','other smart contract languages','only writing smart contracts on Ethereum',
  '参考反复将 Solidity 限定为只能用于 Ethereum；还泛称其可靠和安全，但没有按具体平台、版本或合约性质论证。','保留 EVM 生态与其他语言的有条件比较；实际部署兼容性和安全性须逐项核实。'),
 ('verify','比较包含有风险的工艺表述','low-scale hobby casting','plastic is burned away',
  '参考称将熔融金属倒进作为模具的 PLA 后塑料烧掉，可能混淆熔模、模壳和脱模工艺；安全条件也不充分。','不能据此生成操作教程或可靠工艺参考；需核对具体铸造工艺及专业安全资料。'),
 ('verify','规划比较而非给定方案筛选','flight management systems','ensuring compliance with safety and security regulations',
  '回答给出渐进式 DevOps 规划及优缺点，但没有给出航空适航、系统安全证据和变更管理的具体合同。','可作为待审核的方案比较素材；行业合规性和具体实践不能仅凭该答复认定。'),
 ('verify','医疗相关论断缺少可核实出处','scientific evidence supporting','B vitamins in reducing the risk of heart disease, dementia, and depression',
  '用户要求分析科学证据，参考对维生素 B、消化酶等给出宽泛效果陈述而没有证据来源、适应人群和效应条件。','保留不确定状态；须查相关研究及适应症，不能把本条定为医学金标准。'),
 ('plausible_limited','主要是从给定材料提取因素','income, your portfolio mix, your risk profile','income, the portfolio mix, risk profile',
  '参考复述收入、资产组合、风险和退休年限，基本对应材料；没有代用户在结构间作出带依据的选择。','可作材料提取或受条件限制的比较准备；税率与底层权利未经外部核验。'),
 ('plausible_limited','材料提取，不是方案取舍','Consider adding a glossary','creating a glossary',
  '参考给出首次定义、括号标注和术语表，均有材料依据；题面混入大量无关推广内容。','可接受等义的首次展开与独立章节再次解释，不应把它仅因关键词归为复杂 Choose。'),
 ('plausible_limited','当前谜语解答的评价基本有依据','一家兄弟多，上下并排坐','gives an answer to the riddle',
  '待评价回答将上下排列和咀嚼对应到牙齿；参考指出了答案及解释。早前上下文关于诗词的错误不自动等于当前谜语回答错误。','可说明上下两排牙齿与咀嚼的对应；不对对话中其他事实作整体通过判断。'),
 ('revise','评价遗漏说话角色与语言问题','프롬프트가 뭐야?','definition of prompt is too limited',
  '韩语用户询问 prompt 含义；被评价英语回答转而称“我在问你解释”，把用户与助手的提问角色混淆。参考只说定义有限。','应核对角色及语言是否匹配；多语言回答偏好未单独说明，保留语境判断。'),
 ('plausible_limited','评价与可见回复基本对应','fonti affidabili','cannot be a substitute',
  '意大利语回复说明不能替代专业营养师，并承诺尽力提供可靠信息；参考提及前者及来源。用户尚未提出具体营养问题。','这属于有范围限制的评价；不能由参考证明具体营养建议或引用真实存在。'),
 ('revise','抓到 C99 不兼容，但附加要求不成立','constexpr double PI = M_PI','no main function with sample usage',
  '参考正确指出回答含 constexpr、std:: 等 C++ 写法，不能直接作为 C99；但题目要求改进函数，并未要求 main 函数。','把 C99 兼容性与数值正确性分开核对；不应把没有 main 自动当作错误。'),
 ('verify','偏好可解释但缺少逐项比较','通常以群体行动方式狩猎','contains fatal factual errors',
  '狼与材料的群体协作狩猎描述更吻合；参考仅概括另一答案有事实错误，没有具体指出哪条材料排除了熊。','可保留条件性偏好，补充逐项对应和排除理由；不把选择表述成普适生物学定律。'),
 ('verify','审美偏好不是唯一标准答案','napisz krótki wiersz','because it introduces rhymes',
  '波兰语用户只要求短诗；参考用押韵偏好排列两种回答，但该要求没有明确写在请求中。','保留为有条件偏好或可接受多解；波兰语韵律和语法需要进一步核查。'),
 ('verify','细节更多和质量更好需要区分','M.2 SSD的挑選指南','has more details',
  '第二版确实列出更多兼容性和安装小项；它也将 NVMe 与 SATA 并列为接口类型并泛称优势，仍需核对术语和条件。','可按细节完整性偏好第二版，同时保留第一版在繁体语言及简洁性上的优点。'),
 ('plausible_limited','简单主观偏好','hello!','because is more concise',
  '两个候选都回应问候，第一项更简短；参考偏好符合简洁标准，但没有唯一客观答案。','可按简洁或热情程度条件性选择，也可接受两项；不代表复杂方案排除。'),
 ('verify','代词有多种解释','他参观后要去哪儿','我无从得知他的行程',
  '原文第一人称计划去大使馆，题目用第三人称“他”；“他”可能指叙述者，也可能指另一个人，参考绝对断定无从得知过于单一。','应允许“若他指叙述者则去大使馆；若另指他人则信息不足”，并避免把朋友必然视为随行者。'),
 ('revise','SQL 的空值与输出合同未妥善处理','no need to explain','ORDER BY duration  ASC LIMIT 1',
  '参考仍带解释前缀，违背仅给 SQL；且未排除空 duration，不同 SQL 方言对升序空值处理不同，可能选中空值。','在明确方言下排除空值并仅输出 SQL；同最短时返回一项还是全部须先约定。'),
 ('verify','跨语言重写基本完成，但递增幽默主观','steigend in ihrer komischhaftigkeit','ein bisschen komischer werden',
  '参考把英文回答替换为德语十条笑句，回应了语言问题；各条是否严格越来越好笑属于主观评价，且基本重写原列表。','接受不同德语笑句及合理顺序；标注为反馈驱动重写，不能当作保留原内容的局部编辑。'),
 ('verify','过度弃答','button to call resetar','not sure what the question is',
  '用户已说明点击按钮调用 resetar 不工作；参考只表示看不懂并要求重述，没有利用这点给出条件性排查。','可以询问环境、按钮绑定、函数和报错，同时谨慎提供适用的初步检查。'),
 ('plausible_limited','语法修改保持主要信息','religion, and traditions','religions, and traditions',
  '参考添加逗号并把 religion 改为 religions，主要人物、数量和题材仍在；单复数改变是否必要取决于作者原意。','原单数和复数可能都可接受；本意见不证明整套编辑数据保义。'),
 ('revise','删除主体内容','Blogger.com made website called Liverpool Evil Cabal','Related Stories',
  '原句提到 Blogger.com 和网站名称，参考只保留“Related Stories”，大量内容消失，不能作为保义的清晰化。','可保留站点及名称并谨慎修复拼写；语法关系不清时标为需上下文。'),
 ('revise','改名并弱化语义','said Lily','Liz answered',
  '把 Lily 改成 Liz 缺少依据；原句希望自己能够相信，改写只说非常想相信，可能丢失“不能相信”的含义。','例如保留 Lily 及无法相信的语气；允许等义措辞，不把 Liz 默认当作同一人。'),
 ('plausible_limited','弱化修辞但保留核心事实','may ironically have strengthened it instead','may have strengthened it instead',
  '参考删去 ironically，保留战时破坏波兰文化的尝试可能反而加强其文化的主要命题。','此种修辞删减可作为去偏候选；实际历史事实和语言规范未独立核验。'),
 ('verify','单曲发行与专辑发行的对应不明确','a song from an album released under which labels','non_hallucinated',
  '材料说单曲由两家公司发行，题目问所属专辑由哪些厂牌发行；单曲厂牌不必然等同专辑厂牌。','严格依据给定材料时应允许信息不足，或把问题改为单曲由哪些厂牌发行。'),
 ('plausible_limited','答案与可见材料大体相符但原文破损','NBC sketch comedy series','non_hallucinated',
  '材料把 Rob Schneider 描述为 Saturday Night Live 成员，回答给出相同节目名；材料中电影列表存在空引号和句式拼接问题。','可接受该答案并引用节目名；不把源材料流畅性或完整性当成已确认。'),
 ('verify','两个科学主张需要分别处理','without dynein, axons contain both','refuted',
  'P2 的 s4 明确说细胞死亡和氧化压力增加，支持反驳第二项；P1 讲缺失 dynein 后极性混合，未直接说明上调导致末端朝胞体生长数量变化。','第一项可标证据不足或继续核验，第二项可标反驳并引用 P2/s4；二分类合同需允许不足证据。'),
 ('verify','证据具体范围与主张范围可能不一致','expression of progerin','supported',
  'P1 描述特定脑区和神经元的谷氨酸释放；P2 是表达 progerin 诱导衰老标记，并未明确说通过向培养体系添加分子模拟环境诱导衰老。','P1 应限制到研究条件；P2 需核对“表达”与“添加”、环境诱导和衰老的关系，可允许证据不足。'),
]


def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def strings(obj):
 if isinstance(obj, str):
  yield obj
 elif isinstance(obj, dict):
  for value in obj.values():
   yield from strings(value)
 elif isinstance(obj, list):
  for value in obj:
   yield from strings(value)


def main():
 selected = OUT / 'selected_records.jsonl'
 sm = OUT / 'selection_manifest.json'
 manifest = json.loads(sm.read_text(encoding='utf8'))
 if sha(selected) != manifest['selected_sha256']:
  raise ValueError('selection digest mismatch')
 rows = [json.loads(s) for s in selected.read_text(encoding='utf8').splitlines() if s]
 if len(rows) != len(NOTES):
  raise ValueError('review count and selection differ')
 reviews = []
 for number, (row, note) in enumerate(zip(rows, NOTES), 1):
  original = row['original_record']
  finding, task_fit, input_quote, reference_quote, observation, alternative = note
  source_input = original.get('prompt', original.get('input'))
  source_reference = original.get('target', original.get('reference'))
  if not any(input_quote in s for s in strings(source_input)):
   raise ValueError('input quote absent at selection ' + str(number))
  if not any(reference_quote in s for s in strings(source_reference)):
   raise ValueError('reference quote absent at selection ' + str(number))
  reviews.append({'selection_number': number, 'sample_id': original['sample_id'],
   'source_pool': row['stratum']['pool'], 'operation_as_recorded': row['stratum']['operation_or_hint'],
   'reviewer': 'current_assistant_single_direct_review', 'finding': finding, 'scope_or_issue': task_fit,
   'input_quote': input_quote, 'reference_quote': reference_quote, 'observation': observation,
   'acceptable_alternatives_or_followup': alternative, 'external_fact_check': 'not_performed',
   'rights_status': 'not_cleared', 'independent_second_review': 'not_performed',
   'training_ready': False, 'usable_as_final_test': False})
 path = OUT / 'reviews.jsonl'
 if path.exists() or (OUT / 'manifest.json').exists():
  raise FileExistsError('review result already exists')
 path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in reviews), encoding='utf8')
 result = {'status': 'single_assistant_direct_observations_not_dataset_approval',
  'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(reviews),
  'by_operation': dict(Counter(x['operation_as_recorded'] for x in reviews)),
  'by_finding': dict(Counter(x['finding'] for x in reviews)), 'selection_sha256': sha(selected),
  'selection_manifest_sha256': sha(sm), 'reviews_sha256': sha(path), 'script_sha256': sha(Path(__file__)),
  'limits': ['Quota-selected training-side records from a capped queue, not a representative sample.',
   'A matching quote does not prove the observation or external fact.',
   'These are single-assistant opinions; no automatic change to labels, source files, or training eligibility.',
   'No independent review, full license review, privacy review, or final-test validation was performed.']}
 (OUT / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'records': len(reviews), 'by_finding': result['by_finding']}, ensure_ascii=False))


if __name__ == '__main__':
 main()

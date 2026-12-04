#!/usr/bin/env python3
"""Record direct assistant observations with quotes tied to selected fields."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/data_audits/grounded_process_direct_review_20261121_v0_1'
NOTES = [
    ('needs_repair', 'context', 'Generally, you may not claim a married person', 'output',
     'You cannot claim a married person as a dependent',
     '材料对已婚者联合申报写的是通常不能，回答删除“通常”并改为绝对禁止。材料还含特定年份金额，不能直接视为当前税务规则。',
     '保留例外和时间限定；在只依据材料的合同下避免断言现行税法。'),
    ('needs_repair', 'context', 'cracking it', 'output', 'breaking it',
     '材料是玻璃出现裂缝；breaking it 可能暗示更严重破损，宜保留 cracked。回答还称相关人员是 zoo director，而给定材料只说明其代表动物园发言。题目限 58 词，按空白分词回答为 87 词。',
     '改为玻璃开裂并删除无法由材料确定的职务，在不丢失关键事实时满足字数要求；breaking 与 cracking 是否必然冲突依语境而定。'),
    ('needs_repair', 'context', 'Talked To Reporters', 'output', 'addressed the crowd',
     '材料说 Jason 向记者发言，回答改成向人群发言；材料对 7,700 多名死者的报告也未限定为同一天扩大军事行动造成，回答的因果和时间连接可能扩大。',
     '保留向记者发言和卫生部门的报告归属，避免补造说话对象或具体死亡时间范围。材料本身的外部事实未核验。'),
    ('needs_check', 'documents', 'can be activated automatically', 'response', 'prevent screen burn',
     '文档说明保护功能在静止画面两小时后可以自动启用，以保护屏幕；回答中的 prevent 可能被理解为完全保证不会烧屏。上游支持解释没有讨论这一强度差别。',
     '可以说明保护功能有助于降低风险，不把其效果写成绝对保证；设备具体型号适用性仍待核查。'),
    ('plausible_within_scope', 'documents', 'Settings Picture Picture Mode', 'response',
     'go to Settings, then Picture, and select Picture Mode',
     '路径和 Dynamic、Standard、Natural、Movie 四项均可在材料中找到。材料另提示功能可能因型号不支持，当前回答未提到这一限制。',
     '在设备型号未知时可补充型号差异；步骤和列出的模式有材料依据，措辞及排列允许多解。'),
    ('plausible_within_scope', 'documents', 'White Balance', 'response', 'configure White Balance',
     '文档在高级图像设置中列出 White Balance，支持“可以配置”的有限结论；上游反馈引用了对应句。',
     '可进一步给出 Settings → Picture → Expert Settings 的路径；这不验证具体设备或所有型号。'),
    ('needs_repair', 'context', '理解したら「はい」とだけ答えてください', 'response2', 'はい、理解しました。',
     '用户要求理解后只回答“はい”。第二项相比额外编造茶道内容的第一项更接近要求，但第二项仍添加了“理解しました”。上游有反馈称其完全遵循要求，也有一条注意到多余内容。',
     '保留第二项相对更好的条件性比较；严格遵循输出合同时，参考可只写“はい”。'),
    ('needs_check', 'response1', 'file handling, and error handling', 'response2', 'Welcome to our Python course!',
     '题目要求简短课程介绍；上游理由偏好第一项并强调简洁，但第一项按空白分词为 149 词，第二项 106 词，不能仅以长度证明第一项更短。第一项列出更多课程要点，也可能因条目结构更易浏览。',
     '把长度、信息覆盖与可读性分开比较；课程实际内容未知时不把两种虚构课程大纲当作已核实事实。'),
    ('needs_check', 'individual_preference', 'QuantumKidsWar', 'response2', 'QuantumKidsWarp',
     '上游理由对第二个候选的示例写成 QuantumKidsWar，候选实际为 QuantumKidsWarp。三条意见更偏好编号，但用户只要求更有个性且名字无空格，并未要求编号。',
     '核对逐项引文；编号可作为可读性偏好，风格好坏及两种列表形式应允许条件性判断。'),
    ('needs_check', 'original_response', '設定さ\u0080けられています', 'edited_response', '設定されています',
     '原回复含 U+0080 控制字符，编辑版本在所引句中去掉异常字符并修正词形；编辑还改变了多处句尾与换行。',
     '检查源数据编码与整段保义；可将该局部作为待核实修复线索，不能由一个句子断定整段编辑完全正确。'),
    ('needs_check', 'feedback', 'four antibiotics listed under the category are not indicated', 'edited_response',
     '阿莫西林、克林霉素或甲硝唑',
     '其中一条反馈质疑原答所列抗生素，但编辑版仍保留相同示例；同一反馈称列了四种，原文可见列举为三种。其他反馈声称内容正确，意见之间有冲突。',
     '这是医疗内容，须查权威临床资料并按人群与病因核实，不将编辑版或任一条上游点评当作金标准。'),
    ('needs_check', 'feedback', 'does not feel remorse until years later', 'edited_response',
     'genuine remorse only begins to surface',
     '编辑将一条反馈关于忏悔出现时间的判断改写进文学分析；这种人物心理及时间界定涉及文本解释，选中的材料没有小说原文支持。',
     '结合原著具体段落核实，允许有依据的不同解读；不要把反馈中的绝对表述自动转为唯一标准答案。'),
]


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    selected = OUT / 'selected_records.jsonl'
    selection_manifest = OUT / 'selection_manifest.json'
    m = json.loads(selection_manifest.read_text(encoding='utf8'))
    if sha(selected) != m['selection_sha256']:
        raise RuntimeError('selection hash mismatch')
    rows = [json.loads(line) for line in selected.read_text(encoding='utf8').splitlines()]
    if len(rows) != len(NOTES):
        raise RuntimeError('selection and review counts differ')
    reviews = []
    for i, (selected_row, note) in enumerate(zip(rows, NOTES), 1):
        status, evidence_field, evidence_quote, target_field, target_quote, observation, followup = note
        record = selected_row['record']
        for field, quote in ((evidence_field, evidence_quote), (target_field, target_quote)):
            if field not in record or not any(quote in value for value in strings(record[field])):
                raise RuntimeError('quote not present in specified field at item ' + str(i) + ': ' + field)
        reviews.append({'selection_number': i, 'source_group': selected_row['source_group'],
                        'original_source_path': selected_row['original_source_path'],
                        'original_source_row_index_zero_based': selected_row['original_source_row_index_zero_based'],
                        'reviewer': 'current_assistant_single_direct_review', 'finding': status,
                        'evidence_field': evidence_field, 'evidence_quote': evidence_quote,
                        'target_field': target_field, 'target_quote': target_quote,
                        'observation': observation, 'acceptable_alternatives_or_followup': followup,
                        'external_fact_check': 'not_performed', 'independent_second_review': 'not_performed',
                        'rights_status': 'not_cleared', 'training_ready': False, 'usable_as_final_test': False})
    path = OUT / 'reviews.jsonl'
    manifest_path = OUT / 'manifest.json'
    if path.exists() or manifest_path.exists():
        raise FileExistsError('review output already exists')
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in reviews), encoding='utf8')
    result = {'status': 'single_assistant_direct_observations_not_dataset_approval',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(reviews),
              'by_source_group': dict(Counter(x['source_group'] for x in reviews)),
              'by_finding': dict(Counter(x['finding'] for x in reviews)),
              'selection_sha256': sha(selected), 'selection_manifest_sha256': sha(selection_manifest),
              'reviews_sha256': sha(path), 'script_sha256': sha(Path(__file__)),
              'limits': ['Length-capped source quotas are not a representative sample.',
                         'Quote presence establishes traceability, not correctness of the interpretation.',
                         'These are single-assistant observations with no independent review or external fact-check.',
                         'No source record or formal training/test data is changed.']}
    manifest_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps({'records': len(reviews), 'by_finding': result['by_finding']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

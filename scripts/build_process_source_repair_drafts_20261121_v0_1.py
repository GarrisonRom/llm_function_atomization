#!/usr/bin/env python3
"""Save conditional repair proposals for selected training-side observations."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/data_audits/process_source_direct_review_20261121_v0_1'
OUT = ROOT / 'data/processed/process_source_repair_drafts_20261121_v0_1'

# These are drafts and, where necessary, conditional alternatives. Nothing is
# applied to an original record and no draft becomes a verified gold answer.
PROPOSALS = {
 10: {
  'proposed_reference': '该回答需要修改：题目要求 C99，但给出的代码使用了 constexpr 和 std::fmod 等 C++ 写法，不能直接作为 C99 编译。应分别检查 C99 兼容性以及数值算法和边界情况。题目未要求提供 main 函数，不能仅因没有 main 判错。',
  'basis': '用户指定 C99；候选代码中的 constexpr 和 std::fmod；原反馈另称缺少 main。',
  'unresolved': '未执行代码，未完整验证级数递推或全部浮点边界。'},
 15: {
  'proposed_reference': '“他”指代不完全明确：如果题目中的“他”是叙述者，参观后要去大使馆看朋友；如果指另一个人，材料没有说明那个人参观后的去向。',
  'basis': '原文是“我想到大使馆去看朋友”，问题改用“他”。',
  'unresolved': '原题上下文或出题合同可能把第三人称明确约定为叙述者。'},
 16: {
  'proposed_reference': 'SELECT id\nFROM bike_1\nWHERE duration IS NOT NULL\nORDER BY duration ASC\nLIMIT 1;',
  'basis': '题目要求只给 SQL；原查询排除了空 duration，参考查询未排除。',
  'unresolved': '仅在支持 LIMIT 的 SQL 方言及表结构明确时适用；并列最短返回一条还是全部仍需指定。'},
 20: {
  'proposed_reference': None,
  'basis': '原句含 Blogger.com 和网站名称，原参考只剩 Related Stories。',
  'unresolved': '原句语法及网站名称之间的关系不清，不能可靠重构；需补充上下文后改写。'},
 21: {
  'proposed_reference': "'I wish I were able to believe that,' said Lily.",
  'basis': '保留说话人 Lily 及原句希望自己能够相信的条件语气。',
  'unresolved': '允许其他等义改写；不把此句作为唯一正确表达。'},
 23: {
  'proposed_reference': '如果问题询问单曲由哪些厂牌发行，材料支持 Syco Music 和 Columbia Records；如果询问专辑由哪些厂牌发行，所给材料不足以直接确定。',
  'basis': '材料将两家厂牌与单曲发行相连，而问题询问专辑。',
  'unresolved': '未查外部发行资料；若保留原问题，应允许基于材料的信息不足。'},
 25: {
  'proposed_reference': {'s1': {'status': 'insufficient_evidence_or_verify', 'evidence': ['P1:s4']},
                         's2': {'status': 'refuted', 'evidence': ['P2:s4']}},
  'basis': 'P1 对无 dynein 情况的描述不能直接确定上调后的数量变化；P2 明说细胞死亡和氧化应激增加。',
  'unresolved': '原合同只有 supported/refuted，应修改合同允许证据不足；领域事实未外部核查。'},
}


def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
 if OUT.exists():
  raise FileExistsError(OUT)
 manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
 for filename, field in [('selected_records.jsonl', 'selection_sha256'), ('reviews.jsonl', 'reviews_sha256')]:
  if sha(SOURCE / filename) != manifest[field]:
   raise ValueError('digest mismatch: ' + filename)
 rows = [json.loads(line) for line in (SOURCE / 'selected_records.jsonl').read_text(encoding='utf8').splitlines() if line]
 reviews = {r['selection_number']: r for r in map(json.loads, (SOURCE / 'reviews.jsonl').read_text(encoding='utf8').splitlines())}
 result = []
 for number, proposal in sorted(PROPOSALS.items()):
  row = rows[number-1]
  original = row['original_record']
  if reviews[number]['sample_id'] != original['sample_id']:
   raise ValueError('review identity mismatch')
  result.append({'sample_id': original['sample_id'], 'source_pool': row['stratum']['pool'],
   'source_review': (SOURCE / 'reviews.jsonl').relative_to(ROOT).as_posix() + '#' + original['sample_id'],
   'original_input': original.get('prompt', original.get('input')),
   'original_reference': original.get('target', original.get('reference')),
   **proposal, 'status': 'draft_not_applied', 'independent_second_review': 'not_performed',
   'training_ready': False, 'usable_as_final_test': False})
 OUT.mkdir(parents=True)
 path = OUT / 'proposed_repairs.jsonl'
 path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in result), encoding='utf8')
 result_manifest = {'status': 'conditional_repair_drafts_not_training_data',
  'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(result),
  'complete_candidate_references': sum(r['proposed_reference'] is not None for r in result),
  'requires_context_no_proposed_reference': sum(r['proposed_reference'] is None for r in result),
  'source_review_manifest_sha256': sha(SOURCE / 'manifest.json'), 'repairs_sha256': sha(path),
  'script_sha256': sha(Path(__file__)),
  'limits': ['Single-assistant proposals, not independent validation.',
   'SQL dialect, scientific interpretation, source rights and external facts remain unresolved where noted.',
   'No source labels or records were changed and drafts are not approved training or final-test data.']}
 (OUT / 'manifest.json').write_text(json.dumps(result_manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'drafts': len(result), 'without_complete_reference': result_manifest['requires_context_no_proposed_reference']}))


if __name__ == '__main__':
 main()

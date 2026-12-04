#!/usr/bin/env python3
"""Draft grounded repairs for directly inspected training records only.

The drafts are not applied to source data or approved for training. The judge
draft cites an external, mutable reference page and remains version-dependent.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/data_audits/expanded_source_direct_review_20261121_v0_1'
DEST = ROOT / 'data/processed/expanded_semantic_repair_drafts_20261121_v0_1'

# Exact source IDs prevent accidental reuse on a different dataset view.
DRAFTS = [
 ('dolly_15k:databricks-dolly-15k.jsonl:2940', 'produce', 'complete_draft',
  'Away from his expeditions, Shackleton sought wealth and security through business ventures that did not prosper, and he died heavily in debt. He was largely forgotten for decades after his death before being rediscovered later in the twentieth century and becoming a leadership role model.',
  ['business ventures which failed to prosper', 'he died heavily in debt', 'rediscovered'],
  ['可使用其他忠实于材料的概括；原文还说他在远征之外生活不安且未获满足。'],
  ['未独立核查传记事实；不得把材料没有给出的商业模式或动机细节写成事实。']),
 ('helpsteer3:feedback/train:36652:judge_response1', 'judge', 'complete_draft_external_version_check_pending',
  'The proposed answer should not be called completely accurate without checking the command. It uses `--crd-name=mis-custom-resources.example.com`, an option not listed on the currently consulted official `kubectl delete` reference page. Verify the option and resource type against the actual kubectl version and cluster before using it. The conversation also does not establish whether Lens invokes kubectl internally. Claims that all related resources will be deleted need qualification because deletion behavior depends on the resources and their ownership and deletion settings.',
  ['--crd-name=mis-custom-resources.example.com', 'también se eliminarán todos los recursos relacionados'],
  ['也可用西班牙语或中文分别说明命令选项、Lens 实现及删除关联资源的不确定性。'],
  ['官方参考页：https://kubernetes.io/docs/reference/kubectl/generated/kubectl_delete/；本轮没有确定用户实际 kubectl/Lens 版本，网页未列选项并不覆盖所有版本。']),
 ('oasst1:train:parent:222611e5-505b-40da-945d-e99c879c8038', 'choose', 'conditional_draft',
  'I would provisionally prefer A. It distinguishes technical and fundamental analysis and mentions external information. B describes technical analysis as relating the stock price to business operations and treats chart analysis as a separate established method; that distinction needs correction. Neither response can guarantee a reliable stock-price prediction, and a more precise comparison should explain uncertainty.',
  ['die technische Analyse, bei der sie den Aktienpreis ins Verhältnis zum Geschäftsbetrieb setzen', 'eine fundamentale Analyse'],
  ['允许以其他措辞比较；若对术语仍不确定，可以要求外部金融资料核验后再选择。'],
  ['这是基于当前文本的条件性偏好；金融术语和各市场的专业标准未独立复核。']),
 ('coedit:train.jsonl:35886', 'change', 'complete_draft',
  'Anyone who had never lived in a barracks would have called the building a barracks.',
  ["Anyone who'd never lived in a barracks would have called the building a barracks."],
  ['可使用意思相同的其他简单表述，须保留从未住过而不是不经常住的区别。'],
  ['这是保义改写草稿；可以有多种可接受答案。']),
 ('helpsteer3:edit/train:10351:change', 'change', 'partial_draft_not_full_target',
  {'6': '以桌上模型模擬豪雨後水位上升。先觀察水生植物樣本與沒有植物的容器，再由教師協助使用低電壓、與水隔離的水位感測電路點亮 LED，記錄水位變化。討論植物觀察與警示各能回答甚麼問題，不把模型說成真實救生艇。',
   '7': '比較小型容器中水生植物在模擬災後混濁水與清水中的狀態。由教師使用與水隔離的低電壓照明或簡易感測器協助記錄，並設置沒有植物的對照組；不宣稱一次觀察即可證明淨水或飲用安全。'},
  ['這三個概念需要融合在一起，缺一不可', '利用電鋸和鑽孔機'],
  ['保留第 6、7 項的水患與植物探究主題，也可用其他低風險電學觀察。'],
  ['這只是兩項改寫片段，不是五項完整教案或可直接用的訓練目標；學生安全、裝置與當地可行性需具體確認。']),
]


def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()


def strings(obj):
 if isinstance(obj, str): yield obj
 elif isinstance(obj, dict):
  for x in obj.values(): yield from strings(x)
 elif isinstance(obj, list):
  for x in obj: yield from strings(x)


def main():
 if DEST.exists(): raise FileExistsError(DEST)
 m = json.loads((AUDIT / 'manifest.json').read_text(encoding='utf8'))
 if sha(AUDIT / 'reviews.jsonl') != m['reviews_sha256']:
  raise ValueError('review hash mismatch')
 selected = {x['sample_id']: x for x in
             (json.loads(line) for line in (AUDIT / 'selected_records.jsonl').read_text(encoding='utf8').splitlines() if line)}
 reviewed = {x['sample_id']: x for x in
             (json.loads(line) for line in (AUDIT / 'reviews.jsonl').read_text(encoding='utf8').splitlines() if line)}
 records = []
 for sid, op, completeness, proposed, anchors, alternatives, limits in DRAFTS:
  if sid not in selected or sid not in reviewed or selected[sid]['stratum']['operation_or_hint'] != op:
   raise ValueError('source review mismatch: ' + sid)
  original = selected[sid]['original_record']
  for quote in anchors:
   if not any(quote in s for s in strings(original.get('input'))):
    raise ValueError('source quote absent: ' + sid)
  records.append({'source_sample_id': sid, 'operation': op, 'source_pool': selected[sid]['stratum']['pool'],
   'original_input': original.get('input'), 'original_reference': original.get('target', original.get('reference')),
   'suggested_reference_or_partial_edit': proposed, 'draft_completeness': completeness,
   'exact_input_evidence_anchors': anchors, 'other_acceptable_answers': alternatives,
   'unresolved': limits, 'source_review_finding': reviewed[sid]['finding'],
   'status': 'single_assistant_draft_not_training_approved', 'usable_as_final_test': False})
 DEST.mkdir(parents=True)
 path = DEST / 'proposed_repairs.jsonl'
 path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf8')
 result = {'status': 'repair_drafts_only_not_accepted_dataset', 'created_utc': datetime.now(timezone.utc).isoformat(),
  'records': len(records), 'by_operation': dict(Counter(r['operation'] for r in records)),
  'review_sha256': sha(AUDIT / 'reviews.jsonl'), 'selection_sha256': sha(AUDIT / 'selected_records.jsonl'),
  'script_sha256': sha(Path(__file__)), 'repairs_sha256': sha(path),
  'limits': ['These are historical training-side materials, not independent test items.',
   'The same assistant reviewed and drafted repairs; no independent second opinion is implied.',
   'One proposed edit is partial. External facts, per-source licensing and privacy are not cleared.',
   'No original data have been changed and no repair has been automatically admitted to training.']}
 (DEST / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
 print(json.dumps({'drafts': len(records), 'by_operation': result['by_operation']}, ensure_ascii=False))


if __name__ == '__main__': main()

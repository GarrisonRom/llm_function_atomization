#!/usr/bin/env python3
"""Keep small, conditional repair proposals separate from the source data."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'outputs/data_audits/evidence_tradeoff_edits_direct_review_20261121_v0_1/reviews.jsonl'
OUT=ROOT/'data/processed/evidence_tradeoff_edit_repair_drafts_20261121_v0_1'
EXPECTED='63ae0a9a4d6a434d6ae8e124f225f2611bd98c941dd0e5445f3a6487f19525ec'
PROPOSALS={
 8: {'kind':'narrowed_claim', 'draft':'在接受 HAART 的瑞士 HIV 队列中，稳定伴侣关系与进展到 AIDS 或死亡的速度较慢相关。',
     'reason':'保留人群、复合终点和观察性关联，避免把复合终点写成单独 AIDS。', 'limits':'是否存在单独 AIDS 终点需查全文；这是改写主张而非完整证据评价。'},
 10: {'kind':'minimal_edit_candidate', 'draft':'Tiny Titanic ship, floating in a water tub, photorealistic style, detailed, high-resolution, realistic lighting, intricate textures, water droplets, steam, reflective surfaces, close-up shot.',
      'reason':'只替换容器并保留原镜头和其余特征；参考候选中的取舍仍可有多种合理评价。','limits':'这是新增替代草稿，不是原偏好任务的两个完整候选之一。'},
 11: {'kind':'clarification_or_abstention', 'draft':'目前只看到图片占位符和选项，没有看到图片中的题干，因此无法确定正确选项。请提供图片或题目文字。',
      'reason':'未给出图片内容时，不能由最小选项或猜测的领域背景确定答案。','limits':'如能取得图片，必须重新判断；不得沿用缺图情况下的偏好排序当金标准。'},
 14: {'kind':'conditional_message', 'draft':'Thank you for your question. Please complete the form to the best of your knowledge, including the yes/no questions where you can. If you are unsure about a question, please ask us for clarification before submitting it.',
      'reason':'鼓励填写但不把不确定默认填为 No；不假定表格提供 Unsure 选项。','limits':'具体是否允许留空、提交规则及反馈方式需表格管理者确认。'},
 16: {'kind':'local_typo_suggestion', 'draft':'将“展现林团结协作的力量”修为“展现了团结协作的力量”。',
      'reason':'修正文内明显的语句异常；不恢复原回答中的可疑历史断言。','limits':'仅为局部修订，未核实全部历史细节或证成原参考。'},
 19: {'kind':'preservation_paraphrase', 'draft':'I saw him in Belle Isle a few months ago.',
      'reason':'保留地名、人称和几个月的模糊时间，纠正不必要的地名与时间缩窄。','limits':'如果来源上下文证明其他地名或更精确时间可再调整。'},
 21: {'kind':'conservative_paraphrase', 'draft':'Once your vessel is under our control, we will bring up our followers.',
      'reason':'在改写从句时保留 vessel、bring up 和 followers 的具体语义。','limits':'缺少上下文，尚不能断言其他译法或近义表达绝对错误。'}
}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
 if sha(REVIEW)!=EXPECTED:raise ValueError('review file changed')
 reviews={x['item']:x for x in map(json.loads,REVIEW.read_text(encoding='utf8').splitlines())}
 if not set(PROPOSALS).issubset(reviews):raise ValueError('missing review item')
 if OUT.exists():raise FileExistsError(OUT)
 OUT.mkdir(parents=True)
 rows=[]
 for number,draft in sorted(PROPOSALS.items()):
  r=reviews[number]
  rows.append({'source_review_item':number,'group':r['group'],'source_path':r['source_path'],
    'source_row_index_zero_based':r['source_row_index_zero_based'],**draft,
    'original_modified':False,'author':'current_assistant_same_as_reviewer',
    'status':'conditional_draft_not_verified_or_approved'})
 p=OUT/'proposed_repairs.jsonl'
 p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'drafts_not_for_training_or_final_test',
    'count':len(rows),'source_review_sha256':EXPECTED,'drafts_sha256':sha(p),'script_sha256':sha(Path(__file__)),
    'limits':['Same assistant wrote reviews and drafts; not an independent review.',
       'Individual drafts are partial/conditional, not full corrected references.',
       'Sources, underlying rights and split isolation are unresolved; no source or training file was changed.']}
 (OUT/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps(m,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

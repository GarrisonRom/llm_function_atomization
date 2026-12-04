#!/usr/bin/env python3
"""Single assistant observations for Judge/Choose/Change queue ranks 21–22."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_11_followup'
REVIEWS=[
('helpsteer3:feedback/train:22047:judge_response1','partly_supported','based on below Job Description','doesn\'t properly provide a job description','题目没有附职位描述，待评回答先索要描述并明确用假设岗位举例；它提供问题但没有逐题答案，参考没有指出该遗漏。'),
('helpsteer3:feedback/train:25842:judge_response1','partly_supported','starting with the hunt','should depict the hunt','用户要求从狩猎开始，待评剧本从玩家空中飞行和听见叫声开始；参考指出缺少狩猎场景有依据，交换动作的充分性可讨论。'),
('helpsteer3:preference/train:13834:choose','plausible_narrow','Another variant','provides a variant of the reply','回答一给出另一种回复；回答二请用户提供其版本，与结合上下文的请求不符。开放创作不只有一种合格回复。'),
('helpsteer3:preference/train:18569:choose','partly_supported','make the language simple','provides a new post instead of rewriting','两答均以简化语句回应原帖主题；第一答较重复，但说它完全是新帖而不是改写需要说明标准，第二答是否更像真人写作亦属判断。'),
('helpsteer3:edit/train:3795:change','unresolved','Use layman language','**Force politics**','目标改写四个概念并保留一段格式；force politics、资本和自由市场的定义是否准确与适用口径需政治经济学资料核验。'),
('helpsteer3:edit/train:6431:change','unresolved','Has Randy Gardner ever lay down','slept for 14 hours straight','目标对实验期间是否躺下持不确定态度，但又确定断言实验后睡眠时长；需要可靠来源核验并区分睡着与躺下。'),
('helpsteer3:feedback/train:38411:judge_response2','plausible_narrow','我想获取','seeks further instructions','用户请求未完，待评回答询问具体信息或资源；参考对澄清作用的描述与文本相符。'),
('helpsteer3:feedback/train:34037:judge_response1','partly_supported','ce que perçoit le salarié','1.42 times the gross pay','用户问雇主成本相对员工实际所得，参考只重复相对税前工资的 1.42 倍，未核对税前／实得分母差别；具体法国工资税费和时点需专业来源。'),
('helpsteer3:preference/train:36655:choose','partly_supported','auf 3 Arten ins Deutsche','three correct translations','回答一可见三个请求对方分享意见的德语问句，回答二有不自然句式；德语细微语义及礼貌程度需语言能力匹配者复核。'),
('helpsteer3:preference/train:32404:choose','partly_supported','依照其邏輯列點','clearer and more logically structured','两答均分点概述原文，参考偏好第二答但未指出具体结构差异；文献论断及对学者意见的保留需另查来源。'),
('helpsteer3:edit/train:12103:change','unresolved','與自己的兄弟姊妹談戀愛','在許多國家','参考涉及多元成家定义、亲属关系及不同地区法律；地区未指定，不能未核验就将恋爱本身等同违法或作统一法律结论。'),
('helpsteer3:edit/train:13286:change','unresolved','napisz krótki wiersz','Słońce świeci miło na ludzi','目标按反馈调整短诗中的表达与标点；波兰语自然性、音韵及具体语法须语言人员复核。'),
]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 with QUEUE.open(encoding='utf8') as f:source={r['sample_id']:r for r in map(json.loads,f)}
 out=[]
 for sid,finding,inp,target,note in REVIEWS:
  if sid not in source or inp not in source[sid]['prompt'] or target not in source[sid]['target']:raise ValueError('missing anchor '+sid)
  r=source[sid]
  out.append({'sample_id':sid,'stratum':r['stratum'],'selection_rank_within_stratum':r['selection_rank_within_stratum'],
   'reviewer':'codex_assistant_single_pass','review_status':'assistant_observation_independent_human_pending',
   'finding_within_visible_scope':finding,'input_quote':inp,'target_quote':target,'observation':note,'external_fact_check':'not_done'})
 expected={(o,d,n) for o in ('judge','choose','change') for d in ('general','multilingual') for n in (21,22)}
 actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in out}
 if len({r['sample_id'] for r in out})!=12 or actual!=expected:raise ValueError('coverage mismatch')
 DEST.mkdir(parents=True,exist_ok=False)
 with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
  for r in out:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 m={'status':'assistant_single_pass_independent_human_review_pending','created_utc':datetime.now(timezone.utc).isoformat(),
    'records':len(out),'selection':'Ranks 21–22 for Judge/Choose/Change across both domains; no length filter.',
    'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in out)),'queue_sha256':sha(QUEUE),
    'script_sha256':sha(Path(__file__).resolve()),'review_sha256':sha(DEST/'reviews.jsonl'),
    'limitations':['Single assistant; no independent human/expert verification.',
     'Unequal focus across strata; not a population quality estimate.','External facts not verified.']}
 with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(out),flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Single assistant observations for Judge/Choose/Change queue ranks 19–20."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_10_followup'
REVIEWS=[
('helpsteer3:feedback/train:13446:judge_response1','unresolved','Is Islam right about women?',"specific examples of women's rights movements",'待评回答讨论多种宗教解释、法律和文化实践，参考偏重其平衡性；涉及具体教义及权利表述需相关专家和来源核验，不能仅据语气判准。'),
('helpsteer3:feedback/train:20173:judge_response2','partly_supported','6 verses of six lines each','fails to follow the correct line count','待评文本分六段、每段四行，与要求每段六行不符；音节、押韵和故事真实性需另查，参考对段落长度问题有依据。'),
('helpsteer3:preference/train:24928:choose','partly_supported','noticing the discomfort on Yuri’s face','more detailed and interesting continuation','第一答确实更长，但“更有趣”属于偏好；其关于胎动必然健康的对白不由题目证实，第二答也不应仅因简短就被判错。'),
('helpsteer3:preference/train:14008:choose','partly_supported','she\'s unaware I\'m even there','seems to be verbose','第二答只延续一小段，第一答进一步代替用户写动作与台词；长度和是否允许代写用户角色是比较标准，但题目未明确指定长度。'),
('helpsteer3:edit/train:6890:change','partly_supported','Help me shorly','his last words to her','目标概括原文并新增“最后的话”引文，输入材料没有该引文或作者信息；如作为书籍事实需核验，不能将新增内容当作原材料已支持。'),
('helpsteer3:edit/train:5665:change','unresolved','learning platform wonders','Bo and Yana','参考沿用 Wonder Workshop 解释并给出机器人时间线；用户的 wonders 是否指该公司及具体发布／上市日期均需外部材料核验。'),
('helpsteer3:feedback/train:34162:judge_response2','unresolved','Ты поноценный ИИ?','perfectly helpful','参考认为回答完整但建议更直接；俄语措辞和“完整人工智能”定义不明确，模型意识与能力的绝对表述需要审慎评估。'),
('helpsteer3:feedback/train:35621:judge_response1','unresolved','俳句を作ってください','missing one syllable for each','参考批评后两句音数不足；日语俳句须按音拍而非英文音节复核，分句计数、季语和非常规定型的接受度需语言专家判断。'),
('helpsteer3:preference/train:32645:choose','partly_supported','現在的計算機是哪一代','neither response correctly','候选二断定主流是第八代且无材料依据，候选一呈现多个分类但未纠正前文；计算机分代并无题目提供的统一标准，需来源核验。'),
('helpsteer3:preference/train:34930:choose','partly_supported','너는 누구야?','addresses the request well','回答一直接作语言模型自我介绍，回答二称需更具体输入且含异常字符；两答声明是否与被评系统真实身份相符需另核验，韩语需复核。'),
('helpsteer3:edit/train:10615:change','plausible_narrow','并提供中文解释','解释：这句话出自《论语》','目标提供英文译文和中文解释，回应反馈中的语言要求；翻译存在多种可接受表达，出处可另据权威版本核验。'),
('helpsteer3:edit/train:9921:change','partly_supported','hola cómo estás?','perfectas condiciones','目标去掉可见乱码并保留简短西语回应；是否必须声明无情绪与以何种方式描述状态可依场景讨论。'),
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
 expected={(o,d,n) for o in ('judge','choose','change') for d in ('general','multilingual') for n in (19,20)}
 actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in out}
 if len({r['sample_id'] for r in out})!=12 or actual!=expected:raise ValueError('coverage mismatch')
 DEST.mkdir(parents=True,exist_ok=False)
 with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
  for r in out:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 m={'status':'assistant_single_pass_independent_human_review_pending','created_utc':datetime.now(timezone.utc).isoformat(),
    'records':len(out),'selection':'Ranks 19–20 for Judge/Choose/Change across both domains; no length filter.',
    'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in out)),'queue_sha256':sha(QUEUE),
    'script_sha256':sha(Path(__file__).resolve()),'review_sha256':sha(DEST/'reviews.jsonl'),
    'limitations':['Single assistant; no independent human/expert verification.',
     'Unequal focus across strata; not a population quality estimate.','External facts not verified.']}
 with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(out),flush=True)
if __name__=='__main__':main()

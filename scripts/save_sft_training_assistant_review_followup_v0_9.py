#!/usr/bin/env python3
"""Single assistant observations for Judge/Choose/Change queue ranks 17–18."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_9_followup'
REVIEWS=[
('helpsteer3:feedback/train:22192:judge_response1','issue','Dance All Night','no misleading or hallucinated','用户仅给文章标题，没有提供正文；参考断言待评结论没有任何幻觉缺乏材料依据，也没有说明何谓不够详细。'),
('helpsteer3:feedback/train:20276:judge_response2','unresolved','Supreme Court of Portugal','factually accurate','待评回答给出法院成立日期、法官人数与组织结构；题目没有事实资料，参考宣称全部准确但未列可核验来源或时点。'),
('helpsteer3:preference/train:12183:choose','issue','diminishing marginal utility','Response 2 is unfinished','回答二有完整的几个段落与结尾，参考说它未完成缺少可见依据；哪一个更好仍需依具体标准比较，UBI 经费与效用假设也需要审查。'),
('helpsteer3:preference/train:13982:choose','partly_supported','Give me the tags of a shirt','more comprehensive list','回答一确有较多标签及名称，回答二也给出相关标签和名称；较多是否更好是偏好，不能单凭长度视作唯一答案。'),
('helpsteer3:edit/train:6291:change','partly_supported','Jessy of OTE and your request','both you and Jessy','参考补回两位请求者，与反馈一致；将原始数额 40.45 写成美元符号没有用户提供的货币依据，需避免把币种补充当已核实事实。'),
('helpsteer3:edit/train:3852:change','unresolved','Make sure it isn’t a long title','Monstri vs. Vesoljec','参考替换为多语言风格的标题并声称覆盖七种语言；各词源、覆盖及长度偏好需要具备相关语言能力的人复核。'),
('helpsteer3:feedback/train:31814:judge_response2','partly_supported','scrivimi un articolo','wrong language','用户以意大利语请求文章，待评正文主要为英语；参考对蓝牙标准及耳机发布日期的说法未给来源，且标准发布与具体耳机上市是不同命题。'),
('helpsteer3:feedback/train:31997:judge_response1','partly_supported','Ist Atomstrom vegan?','response answers in English','用户使用德语而待评回答主要为英语，语言适配可讨论；核能与动物影响及纯素定义存在解释差异，参考的无动物涉及前提需进一步依据。'),
('helpsteer3:preference/train:36734:choose','partly_supported','Lektio divina','all necessary information','第二答明确列 Lectio、Meditatio、Oratio、Contemplatio，参考未解释第一答如何不足；具体传统和德语表述需具备语言及相关知识的人复核。'),
('helpsteer3:preference/train:35636:choose','plausible_narrow','Vou te fornecer informações','more succinct','第二答确实更简短且承诺依据后续信息提出续写，第一答也确认并增加一致性说明；简短优先是可讨论的偏好。'),
('helpsteer3:edit/train:12529:change','partly_supported','practicar comandos linix','Ctrl + Alt + T','目标保留澄清请求并增加终端启动入口；快捷键在不同 Linux 桌面环境可能不同，目标提供了找不到时的替代方式。'),
('helpsteer3:edit/train:11606:change','partly_supported','pk "julien"','question spécifique','目标请求澄清 Julien 的指代，适合名称确实不明的情形；此前助手把 Léonor 错写成 Élodie，目标没有承认该可见错误。法语语境需独立复核。'),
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
 expected={(o,d,n) for o in ('judge','choose','change') for d in ('general','multilingual') for n in (17,18)}
 actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in out}
 if len({r['sample_id'] for r in out})!=12 or actual!=expected:raise ValueError('coverage mismatch')
 DEST.mkdir(parents=True,exist_ok=False)
 with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
  for r in out:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 m={'status':'assistant_single_pass_independent_human_review_pending','created_utc':datetime.now(timezone.utc).isoformat(),
    'records':len(out),'selection':'Ranks 17–18 for Judge/Choose/Change across both domains; no length filter.',
    'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in out)),'queue_sha256':sha(QUEUE),
    'script_sha256':sha(Path(__file__).resolve()),'review_sha256':sha(DEST/'reviews.jsonl'),
    'limitations':['Single assistant; no independent human/expert verification.',
     'Unequal focus across strata; not a population quality estimate.','External facts not verified.']}
 with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(out),flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Save single-assistant observations, ranks 15–16, Judge/Choose/Change strata."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_8_followup'
REVIEWS=[
('helpsteer3:feedback/train:23882:judge_response2','partly_supported','Give examples of END USER','Based on fact-checking','待评回答确实给出三类购买角色的例子；参考称已事实核查但没有列出来源，未确认该核查实际发生。问候和结论并非用户明确要求。'),
('helpsteer3:feedback/train:15046:judge_response1','partly_supported','Egyptian god isis','Iris','待评对象是 Isis，参考两次写 Iris；描述与神话细节须另查，不能仅凭名称拼写判断整个评价。'),
('helpsteer3:preference/train:22283:choose','unresolved','simple loan agreement','necessary details','两答都提供贷款协议形式，偏好依据笼统；是否适用于具体司法辖区、担保和执行条款需法律能力核验。'),
('helpsteer3:preference/train:14589:choose','unresolved','into morphemes','the morphemes were correctly broken down','两个候选对“正在”按一个或两个语素分析，参考却称两者均正确而不解释分析口径；需语言学专家复核。'),
('helpsteer3:edit/train:5567:change','partly_supported','Why I have nothing to do?','Lack of planning','目标缩短并保留可能原因的列表，回应部分反馈；另一些反馈希望保留建议，无法仅据此认定唯一最佳修改。'),
('helpsteer3:edit/train:5493:change','unresolved','first domestic home video system','The Telcan','目标提出早于反馈所称型号的 Telcan；具体产品、推出时间及 domestic home video 定义需独立资料核验。'),
('helpsteer3:feedback/train:37262:judge_response1','partly_supported','精确到每天的任务','correctly divides the program into 10 parts','待评回答仅展示第四部分且以多日一组安排任务；参考未检查逐日要求，整个十部分是否已划分也不能仅凭当前内容确认。'),
('helpsteer3:feedback/train:32512:judge_response2','issue','第一个成语思前想后','all of the idioms are not correct','待评列表未按指定成语开头且多处连接／成语形式有问题；但“独木难支”和“春风化雨”本身是成语，参考将所有成语概称不正确不准确。'),
('helpsteer3:preference/train:34603:choose','unresolved','红龙被夺心魔植入了蝌蚪','Response 1 just invents a story','第一答提供具体名字和情节，第二答也作一般性设定陈述；参考所称编造以及第二答设定是否正确都需查 D&D 来源。'),
('helpsteer3:preference/train:31564:choose','partly_supported','앱실론-델타 정의','Response 1 provides a totally inaccurate answer','第一答解释手机 app，与题意不合；第二答虽然提及 ε/δ，也没有清楚给出极限定义，韩语和数学解释需能力匹配的审核者复核。'),
('helpsteer3:edit/train:10188:change','partly_supported','股票分析師','投資具有一定的風險','目标增加风险提示并保留询问股票或行业的原意；最后关于认购说明书的提示是否贴合尚未提出的具体场景仍可讨论。'),
('helpsteer3:edit/train:13110:change','partly_supported','号青莲居士','与李白并成为','目标纠正朝代和“李杜”的人物，但未直接指出用户所写“青莲居士”的错误；历史称谓和其余结论仍应依据资料复核。'),
]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 with QUEUE.open(encoding='utf8') as f:source={x['sample_id']:x for x in map(json.loads,f)}
 out=[]
 for sid,finding,inp,target,note in REVIEWS:
  if sid not in source or inp not in source[sid]['prompt'] or target not in source[sid]['target']:
   raise ValueError('missing case or literal quote: '+sid)
  r=source[sid]
  out.append({'sample_id':sid,'stratum':r['stratum'],'selection_rank_within_stratum':r['selection_rank_within_stratum'],
   'reviewer':'codex_assistant_single_pass','review_status':'assistant_observation_independent_human_pending',
   'finding_within_visible_scope':finding,'input_quote':inp,'target_quote':target,'observation':note,
   'external_fact_check':'not_done'})
 expected={(o,d,n) for o in ('judge','choose','change') for d in ('general','multilingual') for n in (15,16)}
 actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in out}
 if len({r['sample_id'] for r in out})!=12 or actual!=expected:raise ValueError('selection coverage mismatch')
 DEST.mkdir(parents=True,exist_ok=False)
 with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
  for r in out:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 m={'status':'assistant_single_pass_independent_human_review_pending','created_utc':datetime.now(timezone.utc).isoformat(),
    'records':len(out),'selection':'Ranks 15–16 for Judge/Choose/Change across both domains; no length filter.',
    'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in out)),'queue_sha256':sha(QUEUE),
    'script_sha256':sha(Path(__file__).resolve()),'review_sha256':sha(DEST/'reviews.jsonl'),
    'limitations':['Single assistant; no independent human/expert verification.',
                   'Unequal focus across strata; not a population quality estimate.','External facts not verified.']}
 with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(out),flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Single assistant observations for Judge/Choose/Change queue ranks 23–25."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
QUEUE=ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST=ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_12_followup'
REVIEWS=[
('helpsteer3:feedback/train:16182:judge_response2','partly_supported','no longer being friends','abandon her friendship','待评回答明确写继续做朋友，参考指出与指定结尾不同有文本依据；这项请求的适当性与文学完成度应分别评估。'),
('helpsteer3:feedback/train:16517:judge_response1','unresolved','Transcendentalist','incorrect answer','参考断定对错并解释超验主义与宗教关系；题目概括与史实较宽泛，需要可靠文本及课程口径，不能仅凭参考作结论。'),
('helpsteer3:feedback/train:12641:judge_response2','unresolved','two mandalas overlapped','good level of detail','待评回答讨论影响与谈判，参考只评价详细程度；历史现象、时期与表述是否适当需东南亚史资料核验。'),
('helpsteer3:preference/train:13350:choose','partly_supported','ONLY RETURN THE RAW MESSAGE','follows the prompt\'s instructions completely','回答一多出引导句，回答二没有该引导，但仍带引号；是否将引号视为非原始内容需合同事先定义，简洁程度也可分别比较。'),
('helpsteer3:preference/train:10244:choose','unresolved','Lightning Conduit','more specific information','第一答给出任务和商人等具体线索，第二答也列获取途径；具体细节依游戏版本而定，参考不能以更具体代替事实核验。'),
('helpsteer3:preference/train:9449:choose','partly_supported','names of the six members','only provides the names','第二答也写了演员信息和背景结语，并非严格仅列姓名；两答都提供六个姓名，角色与演员信息需来源核验。'),
('helpsteer3:edit/train:4464:change','partly_supported','50 words of context','Pyramids are massive iconic','目标删除原有自我计数说明并缩短文字；严格字数须按预定英文分词口径计算，文化和历史概括也需独立核验。'),
('helpsteer3:edit/train:5783:change','unresolved','acceptable in pubg','gEnTLEmAn','目标替换原本难读的倒序方案并保留多种样式，但游戏对字符的实际允许情况、版本及可读性均未验证。'),
('helpsteer3:edit/train:5316:change','partly_supported','This is a joke','say cheese','目标新增一句双关笑话，回应部分反馈；仍保留较长解释，幽默效果和简洁偏好存在差异。'),
('helpsteer3:feedback/train:36982:judge_response2','unresolved','The Intelligent Investor','lack of supporting examples','参考指出缺少实例，但没有核查所列内容是否准确对应指定书籍；应查书中相关版本及防御型投资者章节。'),
('helpsteer3:feedback/train:37787:judge_response2','partly_supported','connexion Ethernet entre mon routeur et mon ordinateur','directly relevant','待评答案说明在 Wi-Fi 连接时测得经网络到测试服务器的速度并列影响因素；“更准确”须明确测量的是端到端速度还是 Wi-Fi 链路速率，法语及技术表述待复核。'),
('helpsteer3:feedback/train:38453:judge_response2','unresolved','una notte (o la prima o l\'ultima)','nights spent in Cagliari are 2','行程安排首晚和末晚在卡利亚里，参考对住宿次数的观察有文本依据；实际车程、狗进入景点与海滩规则需按日期与地点查证。'),
('helpsteer3:preference/train:32913:choose','partly_supported','20个字以内','accuracy and in elegance','参考只说回答二准确优美，没有核查其是否在 20 字以内；不计标点时该答超过 20 个汉字，需事先约定计数方式。'),
('helpsteer3:preference/train:35504:choose','partly_supported','프롬프트가 뭐야?','definitions and examples','第二答以韩语讨论多个 prompt 场景并举例；第一答把提问者与被问者角色混淆，韩语解释和术语准确性需复核。'),
('helpsteer3:preference/train:35903:choose','issue','成语接龙','met the criteria','第二答未从“语重心长”的末字“长”接出明确成语，而以“之后”串联普通短句；参考笼统称满足接龙标准缺少依据，题型也不代表真实工作取舍。'),
('helpsteer3:edit/train:9779:change','unresolved','有幾項發生在中國','中日友誼蓮','原文明确记中国古莲种子发芽，但只称两国莲花杂交，没有直接说明杂交发生地点；将其作为发生在中国的第二项需要更多依据，原文其他生物故事真实性亦未核验。'),
('helpsteer3:edit/train:10429:change','plausible_narrow','necesito que me resumas un texto','ingresa el texto','在用户尚未提供文本时，目标请求提供原文并删除未经请求的冗长示例；西语细节仍可由语言人员复核。'),
('helpsteer3:edit/train:12355:change','unresolved','심심해','심심하시다면','目标保留读书、应用程序和朋友交谈建议并修改语句；韩语自然度、礼貌及仍存在的标点问题需要语言人员复核。'),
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
 expected={(o,d,n) for o in ('judge','choose','change') for d in ('general','multilingual') for n in (23,24,25)}
 actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in out}
 if len({r['sample_id'] for r in out})!=18 or actual!=expected:raise ValueError('coverage mismatch')
 DEST.mkdir(parents=True,exist_ok=False)
 with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
  for r in out:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 m={'status':'assistant_single_pass_independent_human_review_pending','created_utc':datetime.now(timezone.utc).isoformat(),
    'records':len(out),'selection':'Ranks 23–25 for Judge/Choose/Change across both domains; no length filter.',
    'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in out)),'queue_sha256':sha(QUEUE),
    'script_sha256':sha(Path(__file__).resolve()),'review_sha256':sha(DEST/'reviews.jsonl'),
    'limitations':['Single assistant; no independent human/expert verification.',
     'Unequal focus across strata; not a population quality estimate.','External facts not verified.']}
 with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(out),flush=True)
if __name__=='__main__':main()

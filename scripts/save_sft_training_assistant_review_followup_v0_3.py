#!/usr/bin/env python3
"""Save the next two independently sampled ranks per fixed SFT stratum."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT/'outputs/data_audits/sft_training_semantic_review_20261120_v0_2/review_queue.jsonl'
DEST = ROOT/'outputs/data_audits/sft_training_assistant_review_20261120_v0_3_followup'
ROWS = [
('helpsteer3:preference/train:9500:choose:produce','unresolved','Toy Story 3','November 2, 2010','参考给出地区发行日与分级，输入没有资料支持；需分发行地区和版本外部核实。'),
('helpsteer3:preference/train:33703:choose:produce','issue','la hija de mis tíos','como una hija o sobrina','用户澄清 prima 是否指堂表姐妹，参考解释保险含义可行，却把亲属义项举为女儿或侄女，不能准确回应用户明确给出的亲属关系。'),
('helpsteer3:feedback/train:13755:judge_response2','partly_supported','**More engaging:**','three possible variations','三种改写确实存在；中间方案省略 ungripped，评价称每种都很好却没有核对该原始约束。'),
('helpsteer3:feedback/train:34469:judge_response1','partly_supported','住宿预订','nothing to do with their plan','来源回答列了旅游计划、住宿预订、回程机票及存款证明，但未给具体细节；参考批评缺乏详细计划有一定方向，把新增资料概称与计划无关过强。'),
('helpsteer3:preference/train:10869:choose','unresolved','specifically Padang','provides more clarification','回答二确实多解释另一条河，但两桥的真实位置和地理事实需外部资料核对；文字更详细不能独立保证事实正确。'),
('helpsteer3:preference/train:32323:choose','partly_supported','Do you know the tic-tac-toe strategy','repetitive content','第二答重复中心格建议，理由有可定位依据；来源语言字段标为韩语，但可见对话和参考为英语，不能将来源字段当作回答语言真值。'),
('helpsteer3:edit/train:4342:change','partly_supported','Sources of regulation in Australia do not include','Correct Answer','参考将答案与其他选项分行，回应排版反馈；基础任务为监管选择题，不能代表期望的真实局部修改任务，法律事实需专业核对。'),
('helpsteer3:edit/train:9828:change','partly_supported','bullet points','确定目标和优先级','反馈提到条列和具体例子，目标未增加条列或具体示例；目标中简体字与原文繁体混用，是否为约束需结合用户意图。'),
('helpsteer3:preference/train:19983:choose:produce','plausible_narrow','Only role play as Max','Max looks up','参考以 Max 的动作和台词继续情节，没有替用户角色说话；角色设定的外部细节未核实。'),
('helpsteer3:preference/train:37657:choose:produce','plausible_narrow','para poder yo realizar','proporciona más detalles','西班牙语输入未说清要完成什么，参考追问细节是合理的候选处理。'),
('helpsteer3:feedback/train:10821:judge_response1','partly_supported','dressed up like a doctor','including details about Sayori\'s outfit','故事开头涉及医生服饰，续写并未再次交代；反馈要求再提及属于可争论的创作偏好，不应自动当成明确缺陷。'),
('helpsteer3:feedback/train:34199:judge_response2','partly_supported','礼貌地推开面塑花束','lacks of creativity','评价承认故事满足基本设定但笼统称缺少创意；未指出可见的“推开花束”和角色名乱码等问题，也未给具体创造性标准。'),
('helpsteer3:preference/train:25880:choose','partly_supported','DONT MISS ONE THING','provides more information','两答都明确说无法穷尽所有事件，第一答列出更多条目；“更多”只是可争论的比较标准，条目真伪尚未核实。'),
('helpsteer3:preference/train:31736:choose','partly_supported','Die Linien 502 und 505','bullet points','第一答按交通方式分点，第二答给出具体公交线路；参考只比较格式和覆盖，没核验有时效性的线路与站点。'),
('helpsteer3:edit/train:4457:change','plausible_narrow','what I have is a AF 973 form','I currently have an AF 973 form','修改保留要求订单与现有表格的信息，并去掉原答中明确断言表格不足及请求协助的新增内容。'),
('helpsteer3:edit/train:11051:change','partly_supported','Nenne mir 5 weitere','Wachse mit uns','目标仍为五条德语口号，和原答内容基本相同；原反馈大多正面，缺少明确修改方向，该样本可体现保持而非有明确编辑需求。'),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    source = {x['sample_id']:x for x in map(json.loads, QUEUE.open(encoding='utf8'))}
    result=[]
    for sid, finding, inp, ref, note in ROWS:
        if sid not in source or inp not in source[sid]['prompt'] or ref not in source[sid]['target']:
            raise ValueError('missing case or literal quote: '+sid)
        r=source[sid]
        result.append({'sample_id':sid, 'stratum':r['stratum'],
            'selection_rank_within_stratum':r['selection_rank_within_stratum'],
            'reviewer':'codex_assistant_single_pass',
            'review_status':'assistant_observation_independent_human_pending',
            'finding_within_visible_scope':finding, 'input_quote':inp, 'target_quote':ref,
            'observation':note, 'external_fact_check':'not_done'})
    expected={(o,d,n) for o in ('produce','judge','choose','change')
              for d in ('general','multilingual') for n in (6,7)}
    actual={(r['stratum']['operation_as_used'],r['stratum']['source_domain_as_declared'],r['selection_rank_within_stratum']) for r in result}
    if len(result)!=len({r['sample_id'] for r in result}) or actual!=expected:
        raise ValueError('selection coverage mismatch')
    DEST.mkdir(parents=True,exist_ok=False)
    with (DEST/'reviews.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row in result:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    manifest={'status':'assistant_single_pass_independent_human_review_pending',
        'created_utc':datetime.now(timezone.utc).isoformat(), 'records':len(result),
        'selection':'Ranks 6 and 7 in each of the eight predetermined strata; no length filter.',
        'finding_counts':dict(Counter(r['finding_within_visible_scope'] for r in result)),
        'queue_sha256':sha(QUEUE),'script_sha256':sha(Path(__file__).resolve()),
        'review_sha256':sha(DEST/'reviews.jsonl'),
        'limitations':['Single assistant, not independent human or expert verification.',
            'Equal source strata are not population-proportionate.',
            'External factual claims are not verified.']}
    with (DEST/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    print('FOLLOWUP_ASSISTANT_REVIEWS_SAVED',len(result),flush=True)


if __name__=='__main__':
    main()

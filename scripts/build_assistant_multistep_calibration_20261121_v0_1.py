#!/usr/bin/env python3
"""Build nine traceable project-authored process-task calibration drafts.

These tasks adapt already-observed MultiWOZ calibration dialogues. They do not
represent an independent test set, original user instructions, verified
bookings, verified database facts, or independently reviewed references.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST = ROOT / 'data/processed/natural_function_holdout/multiwoz_multistep_calibration_20261121_v0_1'

# Task instructions, reports and decision options below were written by the
# current assistant. Evidence is a (turn_id, verbatim quote) pair from the
# source dialogue. Reference rules are tentative and visible only in contracts.
TASKS = [
{
 'id':'mwz2_judge_train_college_01','operation':'judge','dialogue':'PMUL1180.json',
 'request':'请依据对话逐项核对下列记录。逐项给出“对话支持／与对话冲突／对话信息不足”、关键轮次和简短理由。不要把系统的话当成外部事实验证。\n1. 用户已经确认预订 TR1903 的车票。\n2. 系统说 TR1903 05:09 从 Leicester 出发，06:54 到达 Cambridge。\n3. 系统说 Churchill College 位于西区。\n4. Churchill College 的门票免费。',
 'criteria':[
  {'item':'1','relation':'conflicts_with_dialogue','reason':'系统询问是否预订后用户说暂时只需要信息，不要将此前一张票的需求视为已订票。','evidence':[(9,'Shall I book this for you?'),(10,'No that information is enough for now')]},
  {'item':'2','relation':'supported_as_system_statement','reason':'出发、到达时间和站点均由系统陈述；实际列车未核实。','evidence':[(9,'departs Leicester at 05:09 and arrives in Cambridge at 06:54')]},
  {'item':'3','relation':'supported_as_system_statement','reason':'系统称学院在西区。','evidence':[(13,'churchill college it is on the west side')]},
  {'item':'4','relation':'insufficient','reason':'提供的对话没有该学院票价信息。','evidence':[(13,'phone number is 01223336233')]},
 ],'alternatives':'允许按轮次精确引用或概括定位；第 1 项可表述为“用户未确认预订”，不要求固定措辞。'
},
{
 'id':'mwz2_judge_booking_change_02','operation':'judge','dialogue':'SNG02096.json',
 'request':'逐项核查以下预订记录与对话是否一致，引用相应轮次并说明信息不足之处：①周四开始的预订成功；②改为周六开始的预订成功；③改订请求为四晚；④系统明确复述改订成功时为三人。',
 'criteria':[
  {'item':'1','relation':'conflicts_with_dialogue','reason':'首次请求从周四开始，系统明确回复预订失败。','evidence':[(2,'3 people and 4 nights starting from thursday'),(3,'Booking was unsuccessful')]},
  {'item':'2','relation':'supported_as_system_statement','reason':'用户改为周六后系统回复成功并提供参考号。','evidence':[(4,'4 nights starting Saturday'),(5,'Booking was successful')]},
  {'item':'3','relation':'supported_as_user_request','reason':'改订请求明确四晚。','evidence':[(4,'4 nights starting Saturday')]},
  {'item':'4','relation':'insufficient','reason':'最初请求三人，但成功回复没有复述人数；不能说系统明确再次确认了三人。','evidence':[(2,'3 people'),(5,'Booking was successful')]},
 ],'alternatives':'可区分“用户最初要求三人”“系统成功回复未重述人数”；不将对话内部成功视作真实预订核验。'
},
{
 'id':'mwz2_judge_two_places_03','operation':'judge','dialogue':'MUL0828.json',
 'request':'检查下面的交接记录，并逐项列出材料证据：Little Seoul 位于西区且价格昂贵；Downing College 位于中心区、免费进入；Little Seoul 的入口费也是免费的。',
 'criteria':[
  {'item':'Little Seoul 西区','relation':'conflicts_with_dialogue','reason':'系统称其在 centre。','evidence':[(3,'in the centre area')]},
  {'item':'Little Seoul 昂贵','relation':'supported_as_system_statement','reason':'系统称其 expensive。','evidence':[(3,'in the expensive price range')]},
  {'item':'Downing College 中心及免费','relation':'supported_as_system_statement','reason':'对话将其作为中心区选项，且明确说免费。','evidence':[(5,'13 colleges in the center of town'),(5,'Downing College on Regent Street is free to get in')]},
  {'item':'Little Seoul 免费入口','relation':'insufficient','reason':'系统明确说没有该餐厅的入口费信息，不能挪用学院的免费信息。','evidence':[(11,'I do not have an entrance fee')]},
 ],'alternatives':'可按四个主张拆分，也可对首句的区域和价格分别标注；同义证据引用可接受。'
},
{
 'id':'mwz2_choose_restaurant_train_04','operation':'choose','dialogue':'MUL0286.json',
 'request':'你在整理客服交接，三个行动建议如下。请选择最能忠实反映最新对话的方案，解释至少一处取舍，并指出任何未被系统明确复述的信息。\nA. 继续优先寻找威尔士菜，不记录后来改选的中餐与订单。\nB. 记录用户改选中餐、系统声称餐馆预订成功和火车预订成功；车票数量记录为用户请求的四张，但保留系统成功回复未重述数量的限制。\nC. 宣称系统明确复述了预订四张车票，且用户要求火车 11:30 之后到达。',
 'criteria':[
  {'item':'B','relation':'preferred_provisionally','reason':'跟踪偏好变更及两项不同预订，并区分请求与系统复述。','evidence':[(4,'change my food preference to Chinese'),(9,'confirmed your reservation'),(16,'I will need 4 tickets'),(17,'Booking was successful')]},
  {'item':'A','relation':'inferior','reason':'遗漏了后来的中餐请求。','evidence':[(4,'change my food preference to Chinese')]},
  {'item':'C','relation':'conflicts_or_overstates','reason':'用户要在 11:30 前到达；系统成功回复没有复述票数。','evidence':[(10,'arriving by 11:30'),(17,'Booking was successful')]},
 ],'alternatives':'允许先说明记录仅限对话，不等于真实订单；如解释清楚 B 与不确定项，答案文字不固定。'
},
{
 'id':'mwz2_choose_cancel_hotel_05','operation':'choose','dialogue':'PMUL1867.json',
 'request':'现需整理当前状态。请选择最可靠的交接方案并说明原因：\nA. 酒店已确定预订，火车尚未提出订票请求。\nB. 酒店目前不需要预订；保留后来提出的昂贵、中心区和免费停车偏好；用户请求为八人订火车，系统给出了预订参考号但未重述人数。\nC. 当前仍只寻找便宜的西区酒店，不必理会用户后续改变。',
 'criteria':[
  {'item':'B','relation':'preferred_provisionally','reason':'采用较新的酒店偏好、用户不订酒店的决定和后续火车订票请求及系统回复。','evidence':[(8,'expensive hotel in the centre'),(8,'free parking'),(14,"don't worry about booking the room"),(18,'book that for 8 people'),(19,'reference number')]},
  {'item':'A','relation':'conflicts_with_dialogue','reason':'用户明确不要订酒店，后来请求订八人火车。','evidence':[(14,"don't worry about booking the room"),(18,'book that for 8 people')]},
  {'item':'C','relation':'outdated','reason':'用户改变了之前的便宜酒店偏好。','evidence':[(2,'cheap hotel'),(8,'expensive hotel in the centre')]},
 ],'alternatives':'可注明酒店提供免费停车是用户条件而非独立数据库核实结果；火车人数是请求，系统未明确重述。'
},
{
 'id':'mwz2_choose_unfinished_taxi_06','operation':'choose','dialogue':'MUL1045.json',
 'request':'用户既请求出租车又请求酒店。请选择下一条最适合的交接意见，解释其依据：\nA. 酒店和出租车都已明确预约成功。\nB. 记录系统称酒店已订；出租车曾被请求，但系统询问所需时间后没有看到用户给出该时间或出租车确认，应继续询问。\nC. 说酒店预订失败，并重新要求所有酒店条件。',
 'criteria':[
  {'item':'B','relation':'preferred_provisionally','reason':'酒店有系统的成功陈述；出租车方面只有请求和对时间的追问。','evidence':[(2,'schedule me a taxi'),(3,'arrival or departure time'),(9,'successfully booked you')]},
  {'item':'A','relation':'unsupported','reason':'可见对话没有出租车确认，不能将两项都标为已完成。','evidence':[(3,'arrival or departure time')]},
  {'item':'C','relation':'conflicts_with_dialogue','reason':'系统称已订 Ashley Hotel。','evidence':[(9,'successfully booked you at the ashley hotel')]},
 ],'alternatives':'也可建议确认出租车其他必要信息；不要断言系统真实订单已外部核实。'
},
{
 'id':'mwz2_change_taxi_hotel_07','operation':'change','dialogue':'PMUL3283.json',
 'request':'请根据对话修订以下交接记录，尽量保留准确内容，修正错误并对未确认事项保留不确定性：\n“Bridge Guest House 酒店已经预订成功。出租车从 Eraina 到酒店，要求 23:30 之后出发，系统安排红色轿车。”',
 'criteria':[
  {'item':'酒店状态','relation':'required_change','reason':'对话中酒店订房请求缺少进一步确认，用户后改为只要邮编，不能说已订成功。','evidence':[(14,'Can you book it for me'),(18,'just need the post code')]},
  {'item':'出租车方向和时间','relation':'required_change','reason':'用户要求从酒店到餐馆，并在 23:30 前离开；方向和“之后”均应改正。','evidence':[(10,'pick me up from the hotel and drop me off at the restaurant'),(22,'leave the hotel by 23:30')]},
  {'item':'车辆与确认','relation':'required_change','reason':'系统声称已完成预订并给出 Blue Skoda；对话未显示其复述确切离开时间。','evidence':[(23,'booking was completed'),(23,'Blue Skoda')]},
 ],'alternatives':'可保留时间为用户请求而非已履约事实；不必复述无关电话号码，不编造实际订单。'
},
{
 'id':'mwz2_change_taxi_deadline_08','operation':'change','dialogue':'SNG01752.json',
 'request':'修改以下记录，使其与对话一致，并保留仍然适用的信息：\n“出租车将从 Rosa 民宿出发去 Dojo Noodle Bar，要求在 12:15 后离开；车辆是一辆红色 BMW。”',
 'criteria':[
  {'item':'出发地','relation':'required_change','reason':'接客地点是 Dojo Noodle Bar。','evidence':[(0,'pick me up at dojo noodle bar')]},
  {'item':'目的地','relation':'required_change','reason':'目的地为 Rosa 民宿。','evidence':[(4,"going to rosa's bed and breakfast")]},
  {'item':'时间条件','relation':'required_change','reason':'用户要求 12:15 前到达，不是 12:15 后出发。','evidence':[(2,'arrive by 12:15')]},
  {'item':'车辆','relation':'preserve','reason':'系统称车辆为红色 BMW。','evidence':[(5,'red BMW')]},
 ],'alternatives':'可用“用户要求”标注时间，避免将请求写成实际抵达结果；车型可保持大小写原样或规范化。'
},
{
 'id':'mwz2_change_reservation_itinerary_09','operation':'change','dialogue':'PMUL3437.json',
 'request':'修订这份行程交接记录；不要更改对话已支持的信息，未明确确认的内容要标出：\n“Alexander Bed and Breakfast 已订：周五开始一晚、两人。用户还请求两地间出租车；系统称车于 13:00 出发，是蓝色 Volvo。”',
 'criteria':[
  {'item':'住宿人数和晚数','relation':'required_change','reason':'用户要求六人、两晚，从周五开始；系统随后复述六人、两天。','evidence':[(4,'6 people and 2 nights starting from friday'),(7,'starting Friday for 6 people')]},
  {'item':'酒店状态','relation':'preserve_as_system_statement','reason':'系统声称完成预订并给出参考号，不等于核实了实际订单。','evidence':[(7,'Your reservation has been made')]},
  {'item':'出租车','relation':'preserve_as_system_statement','reason':'用户请求两地间出租车；系统称 13:00 出发、蓝色 Volvo。','evidence':[(12,'taxi to commute between the two places'),(13,'taxi leaving at 13:00'),(13,'blue volvo')]},
 ],'alternatives':'两晚与系统的 two days 不应不加说明地视为同一时间精度；具体方向和实际履约未明确，保留不确定性。'
},
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    payload = json.loads(SOURCE.read_text(encoding='utf-8'))
    dialogues = {x['source_index']['dialogue_id']: x for x in payload['multiwoz_calibration_dialogues']}
    requests, contracts = [], []
    for task in TASKS:
        dialogue = dialogues[task['dialogue']]
        turns = dialogue['source_dialogue']['turns']
        by_id = {int(t['turn_id']): t for t in turns}
        criteria = []
        for item in task['criteria']:
            anchors = []
            for turn_id, quote in item['evidence']:
                if quote not in by_id[turn_id]['utterance']:
                    raise ValueError(f"{task['id']} turn {turn_id} quote missing: {quote}")
                anchors.append({'turn_id': turn_id, 'speaker': by_id[turn_id]['speaker'], 'quote': quote})
            criteria.append({**{k:v for k,v in item.items() if k != 'evidence'}, 'evidence': anchors})
        common = {'sample_id': task['id'], 'operation': task['operation'],
                  'source_dialogue_id': task['dialogue'],
                  'source_partition': 'previously_observed_calibration_only',
                  'source_material_sha256': sha(SOURCE),
                  'authorship': 'project_created_task_and_contract_by_current_assistant',
                  'rights_status': 'pending_source_and_constituent_rights',
                  'independent_test_eligible': False}
        requests.append({**common, 'instruction': task['request'],
                         'dialogue': [{'turn_id':t['turn_id'], 'speaker':t['speaker'],
                                       'utterance':t['utterance']} for t in turns],
                         'semantic_review_status': 'author_self_checked_not_independent'})
        contracts.append({**common, 'required_items': criteria, 'alternative_acceptable': task['alternatives'],
                          'reviewer': 'same_assistant_as_task_author',
                          'contract_status': 'provisional_not_user_confirmed',
                          'external_booking_verification': False})
    request_body = ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True)+'\n' for x in requests)
    contract_body = ''.join(json.dumps(x, ensure_ascii=False, sort_keys=True)+'\n' for x in contracts)
    manifest = {'created_utc':datetime.now(timezone.utc).isoformat(),
                'status':'calibration_drafts_not_training_or_frozen_test',
                'tasks':len(requests),'by_operation':dict(Counter(x['operation'] for x in requests)),
                'source_sha256':sha(SOURCE),'script_sha256':sha(Path(__file__)),
                'requests_sha256':hashlib.sha256(request_body.encode('utf-8')).hexdigest(),
                'contracts_sha256':hashlib.sha256(contract_body.encode('utf-8')).hexdigest(),
                'all_evidence_quotes_present_at_indicated_turn':True,
                'limitations':['Same assistant authored and checked these tasks and contracts.',
                               'All source dialogues are previously observed MultiWOZ calibration data.',
                               'Actual reservations, database facts and legal rights are not verified.',
                               'These nine travel-dialogue drafts do not cover the broader domain or final test.']}
    DEST.mkdir(parents=True, exist_ok=False)
    (DEST/'requests.jsonl').write_text(request_body, encoding='utf-8', newline='\n')
    (DEST/'provisional_contracts.jsonl').write_text(contract_body, encoding='utf-8', newline='\n')
    (DEST/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'tasks':len(requests),'by_operation':manifest['by_operation']},ensure_ascii=False))


if __name__ == '__main__':
    main()

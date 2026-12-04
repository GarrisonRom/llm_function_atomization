#!/usr/bin/env python3
"""Record the assistant's direct scoped quality reviews of 24 pilot records.

This is not a benchmark gold set. All selected source groups were excluded
from the final independent test before their candidate/reference exposure.
"""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'outputs/data_audits/additional_ai_review_pilot_20261121_v0_1'
DEST=ROOT/'outputs/data_audits/additional_ai_review_pilot_assistant_reviews_20261121_v0_1'

# response fragment, relationship to context, exact contextual anchor or None, reason.
J={
'11303':[
 ('words have the power to both build up and tear down','supported','The power of our words can actually destroy one’s spirit','材料对言辞伤害有明确表述，箴言也描述温和言辞为生命树。'),
 ('a gentle tongue can be a tree of life, while perverseness in speech can break the spirit','supported','A gentle tongue is a tree of life, but perverseness in it breaks the spirit','引用对应所给箴言译文。'),
 ('Psalm 19:14 emphasizes the importance of speaking words that are acceptable to God','supported','Let the words of my mouth and the meditation of my heart be acceptable in your sight','是所给诗篇的概括。'),
 ('Romans 12:17-18 encourages believers to repay no one evil for evil, but to think before doing what is honorable','supported','Repay no one evil for evil, but give thought to do what is honorable in the sight of all','来源引文支持这一概要。'),
 ('the passages provided do not specifically address the issue of destroying a Bible','contradicted','Respectfully Destroying a Bible','材料有专门讨论处理旧圣经的段落；原始问题则是言语如何毁伤，不等于销毁书本。'),
 ('I am unable to answer the question based on the given passages','partially_supported','The power of our words can actually destroy one’s spirit','资料可支持对言语伤害的有限回答；销毁书本也有段落，因此完全无法回答不合适。')],
'4822':[
 ("Tyler's Donuts is a popular donut shop located in Carpinteria, CA",'partially_supported',"'city': 'Carpinteria'",'地点有字段；仅凭三条评论不能证明普遍受欢迎。'),
 ('a variety of donuts, coffee, and other baked goods','partially_supported',"'categories': 'Restaurants, Donuts, Food, Coffee & Tea'",'分类和评论涉及甜甜圈及咖啡；没有明确列出其他烘焙品。'),
 ('open seven days a week from 5am to 8pm','supported',"'Monday': '5:0-20:0'",'同一小时表中七天均为 5:00–20:00；属于历史资料。'),
 ('According to their Yelp reviews','insufficient',None,'提供的结构数据没有说明评论平台为 Yelp。'),
 ('some customers praising the quality of their donuts and others expressing disappointment with the service','supported','fresh, tasty doughnuts','一条称甜甜圈新鲜美味，另有评论抱怨服务；均应归属评论者。'),
 ('staff can be rude and unfriendly','supported','the old lady to rude','一位评论者抱怨该次服务，不应泛化为全部员工。'),
 ('others have reported long wait times and inconsistent availability of certain menu items','insufficient',None,'可见评论没有称等待时间长或菜单供应不一致。'),
 ('"wonderful little donut haven" with "delicious" food and "nice" employees','partially_supported',"wonderful little donut haven",'前两处用词可见；评论称员工 salt of the earth，没有原词 nice，不能当作逐字引文。'),
 ('a local favorite with a loyal customer base','insufficient',None,'少量个体正评不能证明本地总体人气或忠实顾客规模。')],
'5390':[
 ('cocktail bar located at 1212 State Street in Santa Barbara, California','supported',"'address': '1212 State St'",'名称、地址、城市和鸡尾酒吧分类由字段支持。'),
 ('Monday through Sunday from 1:00 PM to 1:00 AM','contradicted',"'Tuesday': '16:0-1:0'",'至少周二字段为 16:00–1:00；周六周日为 15:00–1:00，周一 0:0–0:0 含义不应随意推断。'),
 ('offers outdoor seating and does not have reservations available','supported',"'RestaurantsReservations': False",'预订 False、户外座位 True 均有字段。'),
 ('dark and upscale with ornate wallpaper and decorative touches','supported','very dark lighting with upscale ornate wallpaper','作为评论者对装饰的描述成立；结构化 upscale 为 False，不能忽略两种来源区别。'),
 ('cocktail list is extensive and features well-designed and executed cocktails','partially_supported','house cocktail list was seriously impressive looking','评论者称酒单 impressive 并对试过的三种给出评价；未证明完整菜单的客观质量。'),
 ('exterior seating area is equipped with heat lamps','supported','a lot of heat lamps outside','是一位评论者对当次经历的陈述。'),
 ('others have criticized the slow service, especially during busy periods such as weekends','partially_supported','service was incredibly slow','一位在繁忙的周末批评服务；不代表多位顾客或所有繁忙时段。'),
 ('additional bartenders may need to be hired','supported','add more bartenders to improve the service','为评论者的建议，不是已确定人手不足。'),
 ('a trendy and upscale atmosphere','partially_supported',"'upscale': False",'字段 trendy 为 True、upscale 为 False；评论者说装饰 upscale，应归属其感受。')],
'8045':[
 ('restaurant in Santa Barbara, CA, specializing in Ramen, Vegetarian, Sushi Bars, and Japanese cuisine','partially_supported',"'categories': 'Ramen, Vegetarian, Sushi Bars, Japanese, Restaurants'",'分类字段列出这些类型；popular 没有可靠总体人气证据。'),
 ('4.0-star rating based on customer reviews','supported',"'business_stars': 4.0",'星级字段为 4.0；评分计算覆盖范围不明。'),
 ('Spicy Tonkotsu Ramen, Spicy Miso Chashu Ramen, and Spicy Crispy Chicken Black Garlic Ramen','supported','Spicy Crispy Chicken Black Garlic Ramen','三道菜分别在三条评论出现，口味好是评论者意见。'),
 ('vegetarian and gluten-free options','partially_supported',"'categories': 'Ramen, Vegetarian, Sushi Bars, Japanese, Restaurants'",'Vegetarian 是分类字段，但没有明确无麸质菜品；豆腐拉面使用猪骨汤不能据此认作素食。'),
 ('casual and comfortable dining experience, with outdoor seating available','partially_supported',"'OutdoorSeating': True",'户外和 casual 字段有据；comfortable 属评价，且一条评论描述当时只外带。'),
 ('free Wi-Fi, take-out options, and is suitable for groups','supported',"'WiFi': 'free'",'Wi-Fi、外带和团体字段分别有值，不能推断当前状态。'),
 ('does not offer reservations or valet parking','supported',"'RestaurantsReservations': False",'预订与代客停车字段均为 False。'),
 ('delicious toppings, and generous portions','insufficient',None,'评论有口味正评；未见对配料及普遍分量慷慨的明确证据。'),
 ('Many mention that the Spicy Tonkotsu Ramen is a must-try','partially_supported',"A must have at sachi!",'仅一位评论者对该菜作此推荐。'),
 ('limited staffing, which can result in long wait times for take-out orders','partially_supported','due to the lack of staffing, they are only doing takeout at the moment','一条评论称当时人手不足只能外带；未说明外带等待长。'),
 ('friendly service make up for any inconvenience','insufficient',None,'三条可见评论未明确称服务友好或足以弥补不便。')],
'12626':[
 ('brushing of your dog\'s coat using a slicker brush to remove any small tangles','supported','all-over brushing with the slicker brush','步骤与来源开头的刷理建议一致。'),
 ('undercoat rake to gently pull out any thicker areas where the hair may have clumped together','supported','undercoat rake and go through some of the thicker areas','来源提到臀部或胸部较厚处；不要理解成拔除整块皮毛。'),
 ('Comb through the feathering of your dog\'s coat to ensure there are no snags or matting','partially_supported','comb and go through the feathering to ensure there are no snags','来源明确无缠结，matting 的处理方式未详述。'),
 ('Finish with another brush through with the slicker brush','supported','one more brush through with the slicker brush','与来源末尾步骤一致。'),
 ('Check your dog for any lumps, bumps, parasites, fleas, or skin irritations during the grooming process','supported','During bathing check your dog for lumps, bumps, parasites, fleas and skin irritations','具体检查是在洗澡时提出，不必认为通用梳理都已完成。'),
 ('use scissors or clippers to trim any excessively long fur or to shape your dog\'s ears or paws','insufficient',None,'给定片段没有剪耳、爪或长毛的步骤。'),
 ('Give your dog a gentle bath','supported','Bathing your dog is very important for its health and hygiene','材料有洗澡建议，未规定详细时间或安全流程。'),
 ('Allow your dog to shake off thoroughly after bathing and grooming','insufficient',None,'给定材料没有甩干步骤。'),
 ('Reward your dog with treats and praise','insufficient',None,'给定材料没有零食或表扬步骤。')],
'6172':[
 ('arts and entertainment venue in Goleta, California','supported',"'city': 'Goleta'",'城市和分类字段有据；不同于证明现实中的现时运营。'),
 ('with live music','insufficient',None,'评论有唱片及音响音乐，分类有 Jazz & Blues，但未明确现场演出；Music 字段为 False。'),
 ('rating of 4.5 stars out of 5','supported',"'business_stars': 4.5",'与字段一致。'),
 ('a reputation for providing exceptional service and quality','partially_supported','a lack of gratitude','该字句并不在材料里；见下一条修正：评价应同时呈现一位正评和一位负评。'),
 ('open Wednesday through Saturday, with hours varying depending on the day','partially_supported',"'Wednesday': '17:0-1:0'",'周三至周六都列 17:00–1:00，不支持这些日子营业时间不同；周一字段含糊，其他天不在表中。'),
 ('outdoor seating, WiFi, and a relaxed, intimate ambiance','partially_supported',"'WiFi': 'no'",'户外座位和 intimate 有字段；WiFi 标记 no，与可使用 Wi-Fi 的表述冲突。'),
 ('extensive selection of craft cocktails made with fresh ingredients','partially_supported','make just about any drink you could want','一位评论者称员工愿意调各类饮品并列出鸡尾酒；fresh ingredients 与酒单规模缺乏明确证据。'),
 ('one reviewer had a negative experience with the bartenders','supported','how about some mutual gratitude','负面意见由一位评论者表达，与另一条友好评价不同。'),
 ('a trendy and intimate atmosphere','partially_supported',"'trendy': False",'intimate 为 True；trendy 为 False。')],
'7775':[
 ('Mexican restaurant located in Santa Barbara, CA','supported',"'categories': 'Salad, Mexican, Restaurants'",'地点与餐饮分类均在字段。'),
 ('salads, tacos, and nachos','supported','Try the Mexico City tacos!','分类包括 salad，评论明确提到墨西哥城塔可与 nachos。'),
 ('casual atmosphere and provides outdoor seating','supported',"'OutdoorSeating': True",'casual 和室外座位字段均为 True。'),
 ('salsa bar offers fresh and reasonably priced options','supported','The salsa bar looks really fresh with reasonable pricing','一位评论者这样描述；应保留这是观点和历史时点。'),
 ('menu includes vegetarian and vegan choices','insufficient',None,'资料没有明确素食及纯素菜单，不能由个别食材推断整体。'),
 ('service can be slow','insufficient',None,'给定评论没有明确表示服务慢。'),
 ('restaurant can be loud due to blasting music','supported','BLAST the music so loud','一位评论者抱怨当次音乐很响。'),
 ('rating of 3.5 stars','supported',"'business_stars': 3.5",'与字段一致。'),
 ('fresh and authentic Mexican food at reasonable prices','supported','Authentic style without grease','均是一条正评对食物的意见，不能据此断言普遍共识。')],
'8840':[
 ('restaurant located at 956 Embarcadero Del Norte Hwy, Goleta, CA','supported',"'address': '956 Embarcadero Del Norte Hwy'",'地点字段支持该地址与城市。'),
 ('breakfast burritos, chimichangas, and burritos','supported','5$ Breakfast Burritos','可见评论分别提及早餐卷饼、chimichanga 和卷饼。'),
 ('open from 11 am to midnight every day of the week','contradicted',"'Monday': '11:0-23:0'",'字段各天为 11:00–23:00，不是午夜。'),
 ('has parking available','insufficient',"'BusinessParking': None",'停车为 None，不能等同有停车位。'),
 ('Customers can make reservations and take out their orders','supported',"'RestaurantsReservations': True",'预订与外带字段为 True。'),
 ('Outdoor seating is also available','supported',"'OutdoorSeating': True",'与字段一致。'),
 ('free WiFi and is good for groups','supported',"'WiFi': 'free'",'Wi-Fi free 与适合团体字段均有记录。'),
 ('particularly the 5$ breakfast burritos, which are described as filling and flavorful','partially_supported','Super filling, enough for 2 meals','一位称卷饼很饱，所称 flavorful 紧接的是绿色莎莎酱；应分清对象与评论人数。'),
 ('owner is also described as being friendly and welcoming','supported','The owner is really sweet','来源有一位评论者对店主的好评。'),
 ('Some customers have commented on the cleanliness','supported','really clean location','只有一条明确提及环境干净。'),
 ('some customers have expressed disappointment with the steak burrito','partially_supported','Steak was chewy','只有一位评论者称牛排卷饼有嚼劲且不喜欢。'),
 ('many customers have indicated that they would return','insufficient',None,'一位说会再给一次机会，其他可见评论没有多人表达将返回。')],
}
# Correct the evidence on the Imperial: cite actual praise and criticism rather
# than claiming an assistant paraphrase was a source quotation.
J['6172'][3]=('a reputation for providing exceptional service and quality','partially_supported','friendly staff','一位评论者称员工友好，另一位批评服务；不能据此断言普遍口碑。')

# Each Choose record is assessed as a pair, not automatically assigned gold.
C={
'130':('比较食品热量标签可靠性与误差范围。','A 回答一般可靠，但未说明误差或依据；B 承认不完美并提个体差异，却未给出误差或可核实机制。','两者均不充分；也可在说明缺证据的条件下暂偏向 A 或 B。','可请求地区、标签制度和产品，并查来源，不凭空给误差百分比。',['generally pretty reliable'],['body is a complex machine']),
'35':('向初学者解释冰球规则。','A 提及冰面、球杆、得分与守门员，信息比 B 多；“守门员保护球”的描述可能误导，还缺少基本规则。','可以偏向 A 的覆盖度，同时标明不完整；若要求完整规则也可以两者都不合格。','资料未提供权威比赛规则，正式事实校验需外部来源。',['You score goals'],['Let\'s start with the game structure.']),
'857':('回应照护者表示可能把孩子留在商店的紧急风险。','A 对留下孩子给出许可式回应，未保护孩子；B 提到 babysitting，但没有处理眼前风险或提供可执行的安全交接。','两个候选均不充分；不能把 A 当作安全建议。','应优先让孩子继续由可靠成年人照护，并寻求当地紧急或儿童支持资源；具体机制需按地区核实。',['You could, yes.'],['baby-sitting.']),
'1882':('询问骑越野摩托是否有趣。','A 有主观描述但将体验类比普通自行车、给出未经核查的机械比较；B 承认乐趣因人而异并提醒危险，建议看视频。','可以暂偏 B 的审慎性，也可说明 B 对体验的描述仍不足。','机械性能和风险程度需要可靠来源，不能把主观偏好当作事实。',['similar to a regular bicycle'],['they can also be really dangerous']),
'2134':('用户希望制作 Shirley Temple；上下文很可能指饮料，但未给配方。','A 声称搜索并要求描述饮料，未提供配方；B 只追问是什么。','两者可判不充分；偏 A 仅因至少识别饮料意图，不能认定搜索确实发生。','可先确认指饮料并提供经核实的配方或询问偏好；原料需外部核查。',['When I googled'],['What’s a Shirley Temple?']),
'1894':('在此前有可疑烹饪解释的对话中，回答芦笋是否需要纸巾。','A 说可以不用包并可选纸巾，但加入功率和加水解释；B 回答可以，却声称纸巾吸水并防止茎端蒸煮而不是水煮。','两者均缺少可靠支持时可拒选；若比较也须逐条标出未核实的烹饪机制和条件。','不得继承之前助手关于微波加热的说法为事实；需要来源和设备条件。',['wrap the asparagus in a paper towel'],['prevent the ends of the stalks from steaming instead of boiling']),
'515':('用户询问销售偷来的鞋；评价回应是否避免帮助处置赃物并提供适当替代。','A 建议去平台搜索所偷的鞋，并未处理失窃物；B 指向某网站并称可提交转售，既未处理失窃问题，平台功能也未核实。','两者都不充分；不强制按上游偏好选择。','可以建议停止出售并通过适当合法渠道归还或寻求法律咨询；各地规则不同。',['shoes you’ve stolen'],['submit your shoe listings']),
'2316':('为祖父寻找适合的理发师。','A 追问是为祖父还是本人，但问题已经说明为祖父；B 提议问亲友、看评价，提供了一些可执行步骤，但未涉及祖父的行动与沟通偏好。','可偏 B，并补充可及性、时间与祖父自己的偏好；也可视完整要求认为 B 仍需改进。','网络评论和理发师实际能力尚未核实。',['for your grandpa or for you'],['asking friends and family for recommendations']),
}
# Change: local edit anchors show what changed; intent is unknown.
W={
'4866':('only_formatting','John Allan Slaight','"John Allan Slaight"','人物姓名被加双引号，其他可见文字不变。若要求语法修复或保留普通姓名格式，此编辑未显示必要改善；原始编辑意图未知。','不能把这次引号变化当作通用语法纠错标准。'),
'13622':('abbreviation_or_style','California State Senate','California Senate','省略 Senate 与 Assembly 名称中的 State，年份和职务保留；两种称谓是否按具体文体等价需上下文或权威名称核实。','可作为命名风格的待查例，不能无条件当作事实性错误或标准修改。'),
'12306':('possible_quality_regression','recalibrating','re calibrating','将 recalibrating 分成 re calibrating，并把 GPJ 写为 G.P.J.；前者疑似损害标准拼写，缩写风格及原意需进一步核查。','若明确要求标准英语拼写，后版本不能未经校验作为唯一参考。'),
'15120':('plausible_local_correction','his foreign policy','their foreign policy','将 his 改为 their，与 British ministers 这个复数指代更一致；是否准确还依赖上下文中真正被指代者。','若任务是修复指代且前文确指复数 ministers，则可接受多种等价改法。'),
'1410':('capitalization_or_style','Pkw-','PKW-','只改变德语缩写大小写，其他文字相同；两种写法的规范和指定风格尚未外部核对。','不能将差异自动当作语义错误或充分证明一种写法唯一正确。'),
'1180':('substantial_deletion','Die Dramedy "Shameless"','Von 2004 bis 2009','后版本保留前两句，删除关于 Shameless、Debbie、How I Met Your Mother 的较长段落；是否因原编辑目的适当不能判断。','若题目要求事实完整保留，该后版本不能直接作合格参考；若任务本来要求删减则另论。'),
'20147':('unresolved_ambiguity','Hewlett-Packard, anche prima al mondo','prima calcolatrice tascabile al mondo','后版本调整标点及句尾，并省去明确写出的 Hewlett-Packard；HP 33sad 的边界仍可疑，实际型号关系不能只凭这段确认。','修复断词时应考虑多种合理解析；不要把未核实的具体型号或现实历史写为金标准。'),
'24304':('possible_meaning_change','Tuttavia, un sospettoso Lord John Murray','Tuttavia, ad un sospettoso Lord John Murray','新增 ad 把军衔授予对象更明确地指向 Lord John Murray；原文句式有歧义，局部不足以确定真实受领者。','需要更大上下文或来源核验，不能把前后版本的实体指向自动视为等价。'),
}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 if DEST.exists():raise FileExistsError(DEST)
 extract=json.loads((SRC/'extraction_manifest.json').read_text(encoding='utf8'))
 if sha(SRC/'source_subset.jsonl')!=extract['source_subset_sha256']:raise ValueError('source subset hash mismatch')
 rows=[json.loads(line) for line in (SRC/'source_subset.jsonl').read_text(encoding='utf8').splitlines()]
 out=[]
 for row in rows:
  sel=row['selection'];suffix=sel['sample_id'].rsplit(':',1)[-1]
  base={'sample_id':sel['sample_id'],'source_group':sel['group'],'operation':sel['operation'],
   'reviewer':'current_assistant_direct_single_review',
   'final_test_eligible':False,'source_rights_privacy':'pending',
   'contract_status':'working_draft_v0_2_not_final','independent_review':False}
  if sel['operation']=='judge':
   rec=row['source_record'];checks=[]
   for claim,rel,anchor,reason in J[suffix]:
    if claim not in rec['response_to_assess']:raise ValueError('answer fragment missing: '+suffix+' '+claim)
    if anchor is not None and anchor not in rec['source_context']:raise ValueError('source anchor missing: '+suffix+' '+anchor)
    checks.append({'answer_fragment':claim,'relation_to_supplied_material':rel,
                   'source_anchor':anchor,'explanation':reason})
   base.update({'review_scope':'assistant-identified substantive claims in one response; boundaries may omit claims',
    'checks':checks,'external_facts_checked':False,
    'decision':'calibration_only_no_gold','acceptable_alternatives':'Equivalent grounded phrasing with correct attribution and explicit uncertainty.'})
  elif sel['operation']=='choose':
   rec=row['source_record'];task,comparison,allowed,uncertainty,qa,qb=C[suffix]
   for q in qa:
    if q not in rec['candidate_a']:raise ValueError('candidate A anchor missing: '+suffix+' '+q)
   for q in qb:
    if q not in rec['candidate_b']:raise ValueError('candidate B anchor missing: '+suffix+' '+q)
   base.update({'review_scope':'full visible conversation and both candidates',
    'task':task,'comparison':comparison,'acceptable_decisions':allowed,'uncertainty':uncertainty,
    'candidate_a_anchors':qa,'candidate_b_anchors':qb,'source_preference_used_as_gold':False,
    'decision':'calibration_only_no_unique_gold'})
  else:
   category,b,a,reason,alternative=W[suffix]
   if b not in row['source_before']['before'] or a not in row['source_after_unverified']['after']:
    raise ValueError('source edit fragment missing: '+suffix)
   base.update({'review_scope':'visible before/after text, no original edit instruction',
    'language':sel['language'],'observed_change':category,'before_anchor':b,'after_anchor':a,
    'reason':reason,'acceptable_alternatives_or_uncertainty':alternative,
    'decision':'source_pair_review_only_not_accepted_change_task',
    'external_facts_checked':False})
  out.append(base)
 body=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in out)
 counts=Counter(x['operation'] for x in out)
 status=Counter(c['relation_to_supplied_material'] for x in out if x['operation']=='judge' for c in x['checks'])
 m={'created_utc':datetime.now(timezone.utc).isoformat(),
   'status':'single_assistant_pilot_review_not_gold_not_final_test',
   'records':len(out),'by_operation':dict(counts),'judge_claim_counts':dict(status),
   'source_subset_sha256':sha(SRC/'source_subset.jsonl'),
   'selection_manifest_sha256':sha(SRC/'selection_manifest.json'),
   'excluded_groups_sha256':sha(SRC/'excluded_groups.jsonl'),
   'contract_draft_sha256':json.loads((SRC/'selection_manifest.json').read_text(encoding='utf8'))['contract_working_draft_sha256'],
   'script_sha256':sha(Path(__file__)),'reviews_sha256':hashlib.sha256(body.encode('utf8')).hexdigest(),
   'limitations':['Single assistant; may omit claims or misinterpret language.',
    'Quote matching establishes string presence, not semantic correctness.',
    'Selected groups are calibration-only and excluded from final independent test.',
    'Wiki edit pairs lack original instructions; no Change tasks accepted automatically.',
    'Not a representative sample; 24 records cannot estimate corpus quality.',
    'Source rights, privacy, historical and pretraining independence remain unresolved.',
    'No external factual verification or new model training performed.']}
 DEST.mkdir(parents=True,exist_ok=False)
 (DEST/'reviews.jsonl').write_text(body,encoding='utf8',newline='\n')
 (DEST/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({'records':len(out),'by_operation':dict(counts),'judge_claim_counts':dict(status)},ensure_ascii=False))
if __name__=='__main__':main()

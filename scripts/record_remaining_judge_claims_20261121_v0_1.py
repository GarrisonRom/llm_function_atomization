#!/usr/bin/env python3
"""Record one assistant's direct, scoped claim reviews of calibration responses.

These are manually authored assessments, not independently verified gold labels.
Quote checks verify character-level presence only, not semantic correctness.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/data_audits/calibration_expanded_source_20261121_v0_1/source_subset.json'
DEST = ROOT / 'outputs/data_audits/assistant_remaining_judge_claims_20261121_v0_1'

# Each item: verbatim answer fragment, relation to *the supplied material*,
# verbatim evidence anchor(s), and a reason. Composite statements can be split;
# no anchor means no matching supporting statement was identified in context.
# `partially_supported` and `ambiguous` preserve mixed/unclear cases explicitly.
REVIEWS = {
 '10827': {
  'checks': [
   ('consider several factors, including the angle of the header collector flanges, the size of the muffler, and the type of catalytic converter', 'partially_supported', ['the angle of the header collector flanges', 'two small mufflers on each side', 'same size catalytic converter as the rest of your piping'], '材料提到法兰角度、小消声器和催化器尺寸；没有明确讨论催化器类型的选择。'),
   ('header collector flanges should be adjusted to point straight back and parallel to the ground', 'supported', 'We want both to point straight back and parallel to the ground', '对应案例中两侧法兰的目标方向；不应泛化成所有车辆通用规范。'),
   ('Passage 2 provides a step-by-step guide on how to build a 3" all stainless steel exhaust system for a specific car model, including the installation of a muffler', 'partially_supported', ['all stainless steel system built for a 520 whp turbo powered Sentra SE-R', 'The key part of your exhaust system is the muffler'], '片段确有特定车型、不锈钢系统和消声器，尺寸处有损坏字符；可见第二段未提供逐步安装说明。'),
   ('same size catalytic converter as the rest of the piping and suggests the use of a high flow downpipe for turbo setups', 'supported', ['same size catalytic converter as the rest of your piping', 'For turbo setups, you would also need a high flow downpipe'], '材料分别给出尺寸建议和涡轮配置建议。'),
   ('ensure proper performance and compliance with emissions regulations', 'insufficient', None, '材料没有给出法规或所述步骤能确保合规的证据。'),
   ('there are no specific instructions on how to build a custom exhaust system from start to finish', 'supported', ['The first thing to look at is the angle', 'Hopefully this guide gives you some insight'], '就所给截断片段而言，没有完整的从头到尾操作；并非没有任何具体说明。'),
  ],
  'acceptable': '保留所给片段确实提到的设计信息，并明确完整工序和排放合规需要其他证据；可指出段落尺寸编码损坏。',
  'caveat': '只审给定文本；不验证车辆技术、车辆型号和排放法规。'},
 '10855': {
  'checks': [
   ('positioning the ledger board at the correct height, making sure it is horizontal and level with the roof', 'supported', 'place the ledger board at the correct height, horizontal and level with the roof', '与资料的高度和水平要求一致。'),
   ('Securely fasten the ledger board in place using wall bolts or lag screws', 'supported', 'fastened securely in place with wall bolts or lag screws', '连接件描述一致；材料没有为具体建筑证明结构安全。'),
   ('use flashing', 'supported', 'Reinforce with flashing', '来源建议使用 flashing。'),
   ("Drill a 3/8-inch pilot hole through the ledger and into the home's rim joist", 'supported', "make a 3/8-inch pilot hole through the ledger and into the home's rim joist", '对象、孔径与位置对应。'),
   ('Insert a lag screw and washer into the hole, then tighten it with a socket wrench', 'supported', 'Place a lag screw and washer into the hole and tighten with the socket wrench', '对应材料的连接步骤。'),
   ('cut waterproof self-adhering membrane and metal flashing into equal strips, the length of the ledger and 6 inches wide, and apply them', 'partially_supported', 'Cut equal strips of waterproof self-adhering membrane and metal flashing the length of the ledger and 6 inches wide', '剪裁材料及尺寸有据；原文未说明完整安装方式和先后顺序。'),
  ],
  'acceptable': '可说明定位、紧固、导孔及防水材料，但对可见片段无法证明的安装顺序与具体结构适用性保持谨慎。',
  'caveat': '技术资料有拼接截断，未独立核验结构规范。'},
 '5097': {
  'checks': [
   ("Killer B's BBQ Bar and Grill is a popular local restaurant in Santa Barbara, California", 'partially_supported', ["'name': \"Killer B's BBQ Bar and Grill\"", "'city': 'Santa Barbara'", "'state': 'CA'"], '名称与地点有字段；少量评论不能建立受欢迎程度。'),
   ('exceptional BBQ and casual atmosphere', 'partially_supported', ['exceptional BBQ', "'casual': True"], '休闲氛围为字段；exceptional 是评论者评价，应归属于评论者。'),
   ('rating of 4.0 stars', 'supported', "'business_stars': 4.0", '与提供的总体星级字段对应。'),
   ('slow-cooked meats, tasty sides, and a variety of appetizers', 'partially_supported', ['15 hours of slow cooking', 'baked beans were delicious'], '评论提及慢烤肉和配菜的主观评价；没有提供多种开胃菜的证据。'),
   ('outdoor seating area is dog-friendly', 'supported', ['dog friendly patio', "'OutdoorSeating': True"], '户外座位字段和一条评论的狗友好描述共同支持。'),
   ('great spot for families and furry friends alike', 'insufficient', None, '有狗友好评论，但没有充分证据证明对家庭普遍适宜。'),
   ('Customers have praised the friendly and attentive service', 'supported', 'Our server was very friendly and attentive', '可表述为该评论者的体验。'),
   ('high-quality food that is cooked to perfection', 'partially_supported', 'All of the food was exceptional', '对应一名评论者的积极感受；不能升级为已客观证实的普遍质量。'),
   ('new location inside De La Guerra Plaza is well worth searching out, with ample seating and a cozy atmosphere', 'partially_supported', ['reopened earlier in December and is well worth searching out at its new location inside De La Guerra Plaza', 'large patio with plenty of tables', 'warm and inviting'], '可归属到评论；新地址与结构化地址不一致，不能直接推定当前营业地点。'),
   ('a must-visit destination for anyone craving delicious BBQ in a relaxed setting', 'subjective_or_instruction', 'casual', '主观推荐不是可从数据确证的事实，且原请求要求客观概览。'),
  ],
  'acceptable': '将口味和服务评价归属评论者；可报告位置字段与评论中的新地点并标注不一致，无需固定措辞。',
  'caveat': '评论有时间性；未核验餐馆现址、现有菜单、真实性或许可。'},
 '318': {
  'checks': [
   ('announced the end of "Mare Nostrum" on 31 October 2014', 'supported', 'On October 31, 2014, the Italian government announced the end of "Mare Nostrum"', '日期、宣布方和行动名称一致。'),
   ('naval mission that rescued migrants attempting to cross the Mediterranean to seek security and a new life in Europe', 'supported', 'a naval mission that rescued would-be migrants in peril as they tried to cross the Mediterranean to seek security and a new life in Europe', '属于材料对行动目的和工作内容的概括。'),
   ('Italian Navy and Coastguard rescued an estimated 100,000 people', 'supported', 'the Italian Navy and Coastguard had rescued an estimated 100,000 people', '估计值和主体一致。'),
   ('expensive and politically contentious, and without European support, the Italian government cut back the naval assets', 'supported', ['it proved expensive and politically contentious', 'Without European support, the Italian government cut back the naval assets'], '分别由两处文字支持。'),
   ('replaced by the more modest "Operation Triton," under the auspices of the European Union\'s border agency, Frontex', 'supported', 'was replaced by the more modest "Operation Triton," under the auspices of the European Union\'s border agency, Frontex', '与记者叙述一致；后续当事人指出并非职能上的直接替代。'),
   ('about one-third of the funding of Mare Nostrum, with just six ships and patrol boats, two planes and one helicopter', 'supported', 'about one-third of the funding of Mare Nostrum, with just six ships and patrol boats, two planes and one helicopter', '比例和资源数量对应来源。'),
   ('designed as a policing rather than a humanitarian mission', 'supported', 'designed as a policing rather than a humanitarian mission', '该定位是文章中的描述。'),
   ('Klaus Rosler, operations director for Frontex, said "Triton is not a replacement for Mare Nostrum."', 'supported', 'Klaus Rosler, operations director for Frontex, said "Triton is not a replacement for Mare Nostrum."', '准确保留出处和引述。'),
   ('Six months later, the argument about how to handle unprecedented numbers of desperate people heading for Europe continues unabated', 'supported', 'Six months later, the argument about how to handle unprecedented numbers of desperate people heading for Europe continues unabated', '源文表述；日期时效应保持为原报道的时间背景。'),
  ],
  'acceptable': '可简述两项行动衔接并保留 Frontex 官员关于职能不同的说法；不要求照抄。',
  'caveat': '只核对文章内部，不对行动数据和历史时间独立查证。'},
 '4115': {
  'checks': [
   ('showed confidence and self-assurance during a visit to the Rugby World Cup, according to body language expert Darren Stanton', 'supported', ['According to body language expert Darren Stanton', 'confidence and inner belief'], '来源明确为 Stanton 的观点，需保留归属。'),
   ('firm handshake and other gestures signified a deep level of inner belief', 'supported', 'her \'bone-crushing\' handshake and other gestures signified a profound level of inner belief and self-assurance', '复述来源对握手的解释，应继续归属于 Stanton。'),
   ('interaction with players in the dressing room showed genuine happiness and respect', 'partially_supported', ['placing her hand on a player\'s arm, indicated genuine happiness and respect', 'visit to the dressing room'], '材料把心情判断归给专家，并描述更衣室探访；不构成内在心理的独立事实。'),
   ('Stanton believes Middleton\'s growing confidence in her royal role was evident in her demeanor and presence', 'supported', 'these gestures, along with Middleton\'s overall demeanor, highlight her growing confidence in her royal role', '与作者引述的观点一致。'),
  ],
  'acceptable': '可以用“Stanton 认为/解读为”概括所有心理推断；不得声称行为可靠证明本人内心。',
  'caveat': '未核验球赛、人物或肢体语言推断的科学效度。'},
 '739': {
  'checks': [
   ('8 out of 10 American taxpayers receive a tax refund, with the average amount being close to $3000', 'supported', '8 out of 10 American taxpayers get a refund when they file their taxes, and the average amount is close to $3000', '数据作为文章所称统计；未单独核验。'),
   ('turned Tax Day into a happy spending spree for most Americans', 'supported', 'The once dreaded Tax Day has become a happy spending spree for most Americans', '文章作者的概括，摘要中应保留观点和时间语境。'),
   ('income tax system has become increasingly focused on taxing wages, with limited taxes on capital and limited deductions', 'supported', 'income tax system is increasingly a wage tax, with limited taxes on capital', '原文作者的税制概括，非独立税法结论。'),
   ('bias against two-worker marriages and the wealthy benefitting from untaxed capital returns', 'partially_supported', ['biased against two-worker marriages', 'largely untaxed returns from capital'], '原文为 largely untaxed，回答省掉 largely，税制评价也应归属作者。'),
   ('focus now is on the short-term bliss of receiving a tax refund', 'supported', 'This state of short-term bliss', '与文章论点一致，应视为作者观点。'),
   ('tax filing has also improved, with software and service providers offering to do the paperwork for free', 'supported', 'tax filing has gotten rather simple for most people, with various software and service providers offering to do the dreaded paperwork for free', '与作者叙述对应，范围为 most people。'),
   ('made the once dreaded task of filing taxes more bearable for many', 'supported', ['tax filing has gotten rather simple for most people', 'once dreaded Tax Day'], '可作为来源论证的概括，不代表已量化证实。'),
   ('Service providers are hoping that customers, once they see their large refunds, will be inclined to purchase additional services or deposit the money into financial accounts managed by the provider', 'supported', 'happily purchase add-on services', '该预期及存入账户为原作者对服务商意图的推测。'),
   ('positive ending of a tax refund seems to overshadow any previous unpleasantness', 'supported', 'happy ending that Kahneman and others have shown can mitigate the memories of unpleasantness past', '原文论证方向一致，注意是作者类比和推论。'),
  ],
  'acceptable': '可归纳退税、作者的公平性批评与服务商动机，同时保留 largely、作者观点及文章时间。',
  'caveat': '未核验统计、税法或文章中对心理实验的概括。'},
 '6604': {
  'checks': [
   ("Petrini's Restaurant is a local Italian restaurant located in Goleta, California", 'supported', ["'city': 'Goleta'", "'state': 'CA'", "'categories': 'American (New), Italian, Restaurants, Pizza'"], '地点和意大利餐分类对应。'),
   ('cozy and welcoming atmosphere, with outdoor seating available and free WiFi', 'partially_supported', ["'OutdoorSeating': True", "'WiFi': 'free'", 'welcoming and tidy atmosphere'], '设施字段与评论中的 welcoming 有据；cozy 是额外主观概括。'),
   ('offers takeout and reservations', 'supported', ["'RestaurantsReservations': True", "'RestaurantsTakeOut': True"], '与两个结构化字段一致。'),
   ('accepts major credit cards', 'insufficient', None, '给定数据没有付款方式字段。'),
   ('American-style Italian cuisine, including pizza, pasta, and seafood dishes', 'partially_supported', ['traditional american italian food', 'Tried the salads, pasta and more pizza'], '评论有披萨和意大利面；没有看到海鲜菜品证据。'),
   ('food at Petrini\'s is consistently good', 'contradicted', 'the food has gotten worse AND more expensive', '一名评论者明确负评，与 consistently good 冲突。'),
   ('meat ravioli, spaghetti and meatballs, and minestrone soup', 'supported', ['The meat raviolis were very tender and delicious', 'The spaghetti and meatballs', 'my cup of minestrone soup'], '均是一位评论者提及的菜品和体验。'),
   ('negative experience with overcooked and underseasoned dishes', 'partially_supported', ['fettuccine Alfredo that came with it was undercooked and had zero taste', 'garlic bread that was burned to black'], '酱汁面被称为未煮熟且无味；面包烧焦，不可泛化为所有菜过熟。'),
   ('another found the water to be unpalatable', 'supported', 'the water tasted horrible', '与另一评论者对水的体验一致。'),
   ('rating of 3.0 stars out of 5.0 based on review data, indicating a positive overall reputation among patrons', 'partially_supported', "'business_stars': 3.0", '3.0 字段有据；其计算来源与“正面声誉”解释无法直接确定。'),
   ('praised the restaurant\'s homemade sauces and fresh ingredients', 'supported', 'The sauce was a good homemade red with Italian spices and fresh tomato flavor', '作为该评论者意见成立；不能保证客观配方。'),
   ('prices were reasonable for the quality of the food', 'supported', 'great price', '一位评论者持此观点，另一位抱怨价格提高。'),
   ('friendly service and welcoming ambiance', 'supported', 'waiters were very attentive and the place had a very welcoming and tidy atmosphere', '该评论支持将其作为体验归属。'),
   ('classic Italian cuisine in a casual, family-owned setting', 'partially_supported', ["'casual': True", 'Family owned and run place'], '休闲为字段、家族经营为评论者陈述；“classic”属于概括。'),
   ('the majority of feedback suggests that the restaurant serves tasty, homemade dishes at reasonable prices', 'partially_supported', ['great price', 'food has gotten worse AND more expensive'], '所示评论褒贬不一；三条不能证明更大范围的多数反馈，且价格评价有冲突。'),
  ],
  'acceptable': '描述所给三条评论的分歧、记录设施和客观字段；可把面未煮熟和面包烧焦分开。',
  'caveat': '不得把个人经历当成当前状况；未核实价格、菜品或经营状态。'},
 '6662': {
  'checks': [
   ("Jake's Cottage Cuisine Cafe is a restaurant located in Santa Barbara, California", 'supported', ["'city': 'Santa Barbara'", "'state': 'CA'", "'categories': 'Restaurants'"], '地点和分类与字段相符。'),
   ('variety of food options including breakfast, lunch, and dinner', 'partially_supported', 'Solid breakfast on the cheap', '早餐有评论证据；午餐和晚餐无明确证据。'),
   ('outdoor seating and takeout options available', 'supported', ["'OutdoorSeating': True", "'RestaurantsTakeOut': True"], '两个结构化字段均为 True。'),
   ('food at Jake\'s is generally considered above average', 'partially_supported', ['the food actually is fairly good', 'the food itself was below-average quality', 'Blueberry pancakes rock'], '部分人正评、另有明确负评；不能据三条样本断言普遍共识。'),
   ('service has been consistently criticized for being poor', 'partially_supported', ['the service keeps getting worse and worse', 'it seemed like they didn\'t have the time of day for us'], '两条给出负面服务经历，第三条无服务评价；不可外推所有服务和时间。'),
   ('staff at the cafe appears disinterested', 'supported', ['didn\'t seem like the servers cared', 'generally seemed uncaring'], '是两名评论者的主观体验，需保留归属。'),
   ('not checking if food is served correctly or hot', 'partially_supported', ['They didn\'t check how our food was', 'both our orders were almost completely cold'], '来源分别有未询问与冷食，不能扩展为每次服务都未检查。'),
   ('some customers have reported seeing insects in the restaurant', 'partially_supported', 'There were more insects than people in the restaurant', '仅见一条评论而非多名顾客报告。'),
   ('may result in a negative overall dining experience', 'subjective_or_instruction', 'experience Jake\'s at your own risk', '为概括性可能评价；可报告负面体验，不能推断其他顾客必然如此。'),
  ],
  'acceptable': '按各评论者分别描述食物、冷食、虫子和服务，不推断 Wi-Fi、餐段或总体满意度。',
  'caveat': '评论历史久远；未核验真实性和现在的营业状况。'},
}

REVIEWS.update({
 '10209': {
  'checks': [
   ('Improved digestion and sleep (according to passage 1)', 'supported', 'potential health benefits include improved digestion and sleep', '材料将其列为潜在益处而非已验证疗效；回答的肯定语气过强。'),
   ('Reduced thyroid issues and PMS symptoms (according to passage 1)', 'supported', 'reduced thyroid issues and PMS symptoms', '是第一段所声称的潜在效果，不代表科学证实。'),
   ('Cure of common colds (according to passage 1)', 'supported', 'cure common colds', '来源包含此声称；来源本身不足以证明能治愈感冒。'),
   ('Alleviation of headaches or toothaches (according to passage 1)', 'supported', 'alleviate headaches or toothaches', '属于第一段的潜在效果声称。'),
   ('Reduction of overall risks associated with lung and cardiovascular diseases (according to passage 2)', 'partially_supported', 'reduce overall risks associated with lung and cardiovascular diseases', '效果声称在第一段而非第二段，并且只针对文中冰敷方法，真实性未验证。'),
   ('Immersion in an ice bath can improve mental health and boost mood (according to passage 2)', 'insufficient', ['boost your mood and mental health', 'For the hardcore: Ice bath'], '心情声称属于颈部放冰第一段，第二段冰浴未给出此效果，不能移作冰浴证据。'),
   ('may not be scientifically proven or peer-reviewed', 'ambiguous', None, '材料未说明研究质量；谨慎说明不能据此确认疗效是合理的，不等于已经证伪。'),
  ],
  'acceptable': '分清来源声称与医疗证据，并更正出处；允许指出资料不足以支持具体医疗疗效。',
  'caveat': '未做医学证据或安全性检索；本审查不验证任何治疗建议。'},
 '654': {
  'checks': [
   ('Hatton Garden heist in London\'s jewellery district over the Easter weekend was reminiscent of the infamous 1971 Baker Street bank robbery', 'partially_supported', ['raid in the heart of the city\'s jewelry  district', 'not seen in London for more than 40 years', 'In September 1971'], '材料将案件比作电影，并用 1971 年作历史对照；二者相似是概括，不代表所有手法一致。'),
   ('thieves dug a tunnel to access the bank\'s vault', 'supported', 'thieves had dug a 40-yard tunnel', '指的是 1971 年案件，不是 Hatton Garden。'),
   ('Hatton Garden robbery was meticulously planned and executed, with the thieves potentially observing the premises for months', 'partially_supported', 'The planning behind the Hatton Garden raid will have been meticulous. The target will have been observed, perhaps for months', '材料是前警官对计划和观察期的推测，不能包装为已经调查证实的具体经过。'),
   ('inside information is a crucial component in identifying a criminal opportunity; this will be a focus for detectives', 'supported', ['Inside information is one way of identifying a criminal opportunity', 'possibility of inside involvement'], '文中称其为一种途径并认为警方会关注；不能推为所有案件的必要条件。'),
   ('thieves will also have needed to trust each other implicitly and typically come from the same social and ethnic groups', 'partially_supported', 'gangs in the UK tend to come from the same social and ethnic group', '专家讨论一般倾向，并非该案成员身份已知；implicitly 也超出原文。'),
   ('Cash and goods that can easily be converted to cash, such as gold, jewellery and watches, are typically the primary targets', 'supported', 'Cash is probably first choice, followed by anything that can quickly and easily be converted to cash, like gold, jewellery and watches', '属于受访者对一般案件的判断。'),
   ('looking closely at the possibility of inside involvement, analysing CCTV footage, logging vehicle movements', 'supported', ['looking very closely at the possibility of inside involvement', 'CCTV footage from street cameras and from inside private premises will be analyzed and vehicle movements logged'], '文章预期调查措施，不等于已完成。'),
   ('examining any identifiable stolen goods that have been circulated to known markets', 'partially_supported', 'details of any identifiable goods which have been stolen will be circulated to known markets', '原文说传播可识别赃物详情，而非已将实物流转并检查。'),
   ('the relentless pursuit of those responsible', 'supported', 'the investigation will still be relentless', '为文章对调查的预测性表述。'),
  ],
  'acceptable': '以专家推测和警方可能调查方向陈述，不把一般犯罪模式或预计步骤写成该案既成事实。',
  'caveat': '只比较报道表述，不核验实际案情、犯罪学概括或后续调查结果。'},
 '14699': {
  'checks': [
   ('working in leaves and raw manure in the fall, and incorporating rotted manure and compost in the spring', 'supported', ['Leaves and raw manure should be worked into the soil', 'In the spring, work rotted manure and compost into the soil'], '分季节的材料相符；原文是条件性建议。'),
   ('Use a lay-off plow to create rows where you can plant your pumpkin seeds', 'partially_supported', 'Lay-off plows have a single wide prong used to make rows where you can plant your crops', '来源说明犁能给作物起行，未说明它是南瓜必需的唯一路径。'),
   ('spot in the center of where you want the vines to grow and plant 2-3 seeds in the same area', 'supported', ['Choose a spot toward the center of where you want the vines to grow', 'Plant 2 or 3 seeds in the same area'], '种植位置与数量均有依据。'),
   ('spacing them at least 5 feet apart (or 3 feet apart for mini varieties)', 'partially_supported', ['If you aim to grow more than one pumpkin plant, space them at least 5 feet', 'Mini varieties can be spaced 3 feet'], '原文间距是不同植株之间；回答中的 them 紧接 2–3 粒种子，可能误导成种子间距。'),
   ('plant the seeds in a trench about 3 inches deep', 'supported', 'If you live in a place with strong winds, you can plant the seeds in a trench about 3 inches', '来源对强风地点提供可选沟种建议。'),
   ('Plant the seeds in the center of the row', 'insufficient', 'center of where you want the vines to grow', '藤蔓生长区的中心不等同于某一垄行中心；来源没有该对应关系。'),
  ],
  'acceptable': '允许先土壤后种植；明确每穴多粒与植株间距分别是什么意思，也可以不要求统一使用特定犁。',
  'caveat': '未核验施肥、播种深度与地区季节的农业适用性。'},
 '11219': {
  'checks': [
   ('Find stands of appropriate pine species on privately owned land, get the owner\'s permission, or find wild stands of native, nut-bearing pines on land where it\'s legal to harvest', 'supported', 'get the owner\'s permission before you harvest', '资料要求私地取得许可，野外选择合法采集地。'),
   ('Check if the pine cones have opened on the tree and still contain the seeds', 'supported', 'the pine cones have opened on the tree and still contain the seeds', '该步骤对应材料中已张开松果的情形。'),
   ('place a tarp under the area you intend to harvest', 'supported', 'put a tarp under the area you intend to harvest', '与来源动作对应。'),
   ('Using a ladder, get close to the pine cones and knock the cones with a stick. The seeds should fall on the tarp', 'supported', 'Using a ladder, get close to the pine cones and knock the cones with a stick. The seeds should fall on the tarp', '是所给材料的步骤；不据此认定安全性。'),
   ('Gather the seeds into cloth or paper bags', 'supported', 'Gather them into cloth or paper bags', '与来源一致。'),
   ('harvesting pine nuts in BC may require additional permits or permissions', 'insufficient', None, '来源没有 BC 专属规定；may 为风险提醒，不足以证明具体许可要求。'),
   ('essential to check with local authorities before starting any harvesting activities', 'insufficient', None, '本地核实是建议，所给材料未证明对所有采集活动都必须这样做。'),
  ],
  'acceptable': '可以介绍资料中适用于开口松果的一般方法，并说明资料有内华达样例，未建立 BC 物种和法规的适用性。',
  'caveat': '未核验不列颠哥伦比亚省物种、法规、许可或安全。'},
 '975': {
  'checks': [
   ('New Orleans has gone smoke-free in bars, casinos, and restaurants after the city council passed a ban in January', 'supported', 'ban against smoking in most places across the city -- including bars, casinos and restaurants -- in January', '材料涵盖这些场所；不要将禁令扩大成城市所有场所。'),
   ('some bar owners are worried about revenue loss', 'supported', 'Bar owners worried about potential revenue loss', '原文提及潜在收入损失。'),
   ('customers are mourning the loss of smoking areas', 'supported', 'puffing customers bemoaned the loss of their smoking spots', '来源指抽烟顾客而非所有顾客。'),
   ('A lawsuit has been filed to stop the ban', 'supported', 'bar owners filed a lawsuit to stop the ban', '材料称酒吧业主和 Harrah\'s 已起诉。'),
   ('fines starting at $50', 'supported', 'Fines start at $50', '与罚款起点一致。'),
   ("Here's a summary of the news in 46 words", 'contradicted', None, '对回答最后一段按空白切分计 50 词；不同分词规则需另说明，但本计数超出 46 词。'),
  ],
  'acceptable': '对主要事实的简短概括可有多种；还应满足不超过 46 词，不要求某句固定摘要。',
  'caveat': '词数按最后摘要段空白分隔计数；来源新闻事实未外部核验。'},
 '5975': {
  'checks': [
   ('seafood restaurant located in the Santa Barbara Public Market', 'supported', ['Santa Barbara Public Market', "'categories': 'Poke, Seafood"], '地点由评论者提及、分类字段包含海鲜；时间为评论时。'),
   ('including poke, seafood platters, and fish tacos', 'partially_supported', ['introduction of poke bowls', 'revisit for the fish tacos'], '有 poke 与鱼肉塔可的评论；没有 seafood platters 的明确证据。'),
   ('casual atmosphere', 'supported', "'casual': True", '与氛围字段对应。'),
   ('serves fresh and high-quality seafood', 'partially_supported', ['it is incredibly fresh', 'tasted slightly too fishy'], '一位称新鲜、另一位提出负评；应保留评论归属。'),
   ('poke bowls are a popular option', 'partially_supported', 'popular of an option', '第一位仅对 tuna 相对 salmon 的受欢迎程度作推测，不能直接确证所有 poke bowls 的总体人气。'),
   ('hamachi, octopus, and spicy salmon are recommended', 'supported', 'Try the Hamachi, Octopus, Spicy Salmon', '来自第二位评论者的推荐。'),
   ('service was slow and the restaurant seemed understaffed, but the food was still delicious', 'contradicted', ['tasted slightly too fishy', 'didn\'t feel outstanding'], '第一位评论者对 poke 明显不满意，不能说其仍认为食物美味；他也没有直接说服务慢。'),
   ('Another reviewer praised the freshness and variety of the seafood', 'supported', 'so many varieties to choose from and it is incredibly fresh', '与第二位评论者的评价一致。'),
   ('mentioned that the restaurant is a great spot for a quick and healthy meal', 'insufficient', 'high protein, nutrition-rich meal', '评论建议回家搭配成营养餐，没有评价该店出餐快或原文所述整句。'),
   ('a great option for seafood lovers looking for fresh and delicious options', 'subjective_or_instruction', 'I love I\'a!', '总结是主观推荐，应同时保留原始评论分歧以满足客观任务。'),
  ],
  'acceptable': '分别说明一位顾客对 poke 和供应的负评、另一位的积极评价；不补造速度或菜品。',
  'caveat': '未核验评论、当前菜单及现场食品安全。'},
})

REVIEWS.update({
 '6815': {
  'checks': [
   ('located in the Paseo Nuevo Mall in Santa Barbara, California', 'supported', ["'address': 'Paseo Nuevo Mall, 11 W De La Guerra'", "'city': 'Santa Barbara'", "'state': 'CA'"], '与结构化地点字段一致。'),
   ('including food, wine, beer, coffee, tea, and ice cream', 'partially_supported', ["'categories': 'Food, Restaurants, Wine Bars, Coffee & Tea, Bars, Nightlife, Ice Cream & Frozen Yogurt'", 'yogurt, crepes, food, wine, beer'], '分类字段和评论支持提供多类食品饮料；分类不完全等于每一项当时具体在售。'),
   ('The atmosphere is casual and inviting', 'partially_supported', ["'casual': False", 'Easy and like you\'ve always been here'], '结构字段 casual=False，但一位评论者描述放松；应并列来源而非忽略字段冲突。'),
   ('with both indoor and outdoor seating areas', 'partially_supported', "'OutdoorSeating': True", '户外座位字段有据；给定材料未明确列明室内座位。'),
   ('staff is friendly and knowledgeable, eager to share their expertise on the various wines and beers', 'partially_supported', ['staff is so friendly', 'you will learn about it'], '友善和酒类讲解有评论支持；未见员工讲解啤酒的明确证据。'),
   ('wine selection, with a focus on local Santa Barbara wines', 'partially_supported', 'come to learn someting new about local Santa Wines', '一位建议了解本地酒，不足以证明选酒以本地酒为主。'),
   ('guide customers through a tasting experience', 'supported', 'He let us taste four different pinots', '一位评论者描述员工引导品尝。'),
   ('relaxed and unpretentious', 'supported', "This is not a pretentious wine shop tasting event", '来源是评论者感受，需保留视角，与 casual 字段分开。'),
   ('variety of crepes, both sweet and savory, made fresh daily', 'insufficient', 'banana with strawberries and nutella crepe', '有甜可丽饼示例，但未见咸味多样性或每日现做的说明。'),
   ('crepes are generously sized', 'supported', 'giant ass crepes', '对应评论者描述的尺寸感受。'),
   ('banana with strawberries and nutella, as well as savory options like ham and cheese', 'partially_supported', 'banana with strawberries and nutella crepe', '甜口有证据，火腿芝士可丽饼没有。'),
   ('selection of beers, including some rare finds', 'partially_supported', 'despite their website saying that they carried Delerium Tremens it is no longer offered', '评论称啤酒选择不错，但所提稀有啤酒已经不供应，不能据此声称目前有稀有酒。'),
   ('variety of coffee and tea drinks', 'insufficient', 'Coffee & Tea', '分类字段不是具体饮品种类及数量的证据。'),
   ('live music performances, which take place regularly', 'partially_supported', 'nightly Happy Hour and to listen to the live music', '评论提到夜间 happy hour 和现场音乐；不能推断音乐每晚或现在仍定期举办。'),
   ('friendly and welcoming staff, extensive wine selection, and delicious crepes', 'supported', ['workers here are super nice and friendly', 'Great wine selection as well', 'giant banana with strawberries and nutella crepe'], '反映数名评论者观点；extensive 的范围仍是主观评价。'),
   ('complimentary snacks offered, such as olives and cheese on crostini', 'supported', 'olive/cheese combination and topping it on crostini', '一位评论者描述当次免费提供。'),
   ('a must-visit destination for locals and tourists alike', 'subjective_or_instruction', None, '主观劝荐，原指令要求客观；不构成事实依据。'),
  ],
  'acceptable': '可报告字段与特定评论，指出 casual 标签与评论语气不同、稀有酒已停售；不虚构菜品和供应频率。',
  'caveat': '旧评论只反映当时体验；未核验实时商品或音乐安排。'},
 '7090': {
  'checks': [
   ('Vietnamese restaurant located at 424 State Street in Santa Barbara, California', 'supported', ["'address': '424 State St'", "'city': 'Santa Barbara'", "'categories': 'Restaurants, Vietnamese, Sandwiches'"], '地址和分类对应。'),
   ('rating of 3.5 out of 5 stars based on three customer reviews', 'partially_supported', ["'business_stars': 3.5", "'review_info': ["], '给定三条节选，但字段未说明总评分只根据这三条计算。'),
   ('Two of the reviews praise the restaurant\'s fresh and delicious food, friendly service, and good ambiance', 'partially_supported', ['great FRESHHHH food', 'food was absolutley delicious', 'very friendly'], '两条分别赞食物服务；两条均称氛围好、两条均称新鲜没有证据。'),
   ('one reviewer had a negative experience with old and tasteless sandwiches', 'partially_supported', 'Old meat!!!', '该评论抱怨三明治和肉旧；没有明确说无味。'),
   ('offers takeout and outdoor seating', 'supported', ["'OutdoorSeating': True", "'RestaurantsTakeOut': True"], '两个字段为 True。'),
   ('accepts reservations', 'contradicted', "'RestaurantsReservations': False", '结构化字段明确为 False。'),
   ('garage parking, street parking, and valet parking options available', 'partially_supported', "'BusinessParking': {'garage': False, 'street': True, 'validated': False, 'lot': False, 'valet': False}", '街边停车为 True，车库和代客停车均为 False。'),
   ('does not offer WiFi or music', 'insufficient', ["'WiFi': None", "'Music': None"], '两项 None 表示缺失，不能直接转成不提供。'),
   ('One reviewer particularly enjoyed the sweet and sour chicken hot pot', 'supported', 'a sweet and sour chicken hot pot', '评论者将整顿饭称为 delicious，合理归属于该评论者。'),
   ('another appreciated the fast and friendly service', 'supported', 'service was very fast and our server was very friendly', '确为评论者意见。'),
   ('a good option for those looking for fresh and delicious Vietnamese food', 'subjective_or_instruction', 'I just couldn\'t believe all the reviewers giving this place great reviews!', '建议为主观总结；客观概述应同时呈现正负评价。'),
  ],
  'acceptable': '报告评分字段及可见评论，不把评分计算母数当作已知；明确预订和停车字段，缺失项目保留未知。',
  'caveat': '评论和结构记录有历史时效，未核验当前状态。'},
 '13428': {
  'checks': [
   ('used as a water purifier and disinfectant, treating water in swimming pools and hot tubs', 'supported', 'Brominated compounds are used for water treatment in swimming pools and hot tubs', '来源涉及含溴化合物水处理，应保留元素/化合物区别。'),
   ('controlling algae and bacterial growth in industrial processes', 'supported', 'control algae and bacterial growth in industrial processes', '与来源叙述一致。'),
   ('alternative to chlorine in swimming pools', 'supported', 'alternative to chlorine in swimming pools', '来源明确提到。'),
   ('Products containing bromine are used in agriculture and sanitation, as fire retardants', 'supported', 'Products containing bromine are used in agriculture and sanitation and as fire retardants', '限定在含溴产品与来源相同。'),
   ('in the manufacture of photographic film', 'supported', 'bromine is used for is photographic film', '来源声称用于胶片，未具体说明制造过程。'),
   ('in making car engines run better, and occasionally as a pesticide', 'supported', 'making engines in cars run better', '同一段列举这两项但非常模糊；应视为资料声称并要求外部技术核验。'),
  ],
  'acceptable': '可按材料概括用途，同时对模糊或无来源支撑的技术机制保持不确定，区分溴元素与含溴化合物。',
  'caveat': '未核验化学用途的真实性、具体化合物或环境与健康风险。'},
 '11193': {
  'checks': [
   ('yes, you can cook pork chops in a toaster oven', 'ambiguous', ['directions you', 'pork chop'], '片段在烤面包机、饼干和肉类之间拼接错乱，虽可提出可能性，材料不足以无歧义证明完整步骤或安全性。'),
   ('Passage 2 specifically mentions using a toaster oven and provides instructions for preparation and cooking times', 'partially_supported', ['toaster oven', 'average time is about half an hour'], '第二段有烤面包机和肉类时间，但上下文拼接导致是否同一做法不明确。'),
   ('using a silicone mat to prevent a crispy bottom', 'partially_supported', 'To prevent a crispy bottom of the cookie, use a silicone mat', '垫子建议是针对饼干的，不能无条件套用于猪排。'),
   ('cooking for about half an hour, depending on the thickness of the meat', 'supported', 'time for cooking can depend on the thickness of the meat but normally the average time is about half an hour', '原文是模糊平均时间，并非食物安全充分标准或准确的烤箱专用参数。'),
   ('cooking pork chops in a convection oven at a temperature of 325°F', 'partially_supported', 'in a convection oven, at  a temperature of 325A°', '有 325 及对流炉，但单位与编码损坏，无法只靠该片段确定 °F。'),
   ('recommended internal temperature of 165°F', 'ambiguous', 'until the internal temperature is … a minimum OF°. 165a 165â', '来源数字和符号损坏，不能把 165°F 当成可无歧义读取的来源原句。'),
   ('which is achievable in a toaster oven', 'insufficient', None, '来源没有证明具体烤箱能够达到给定肉心温度。'),
  ],
  'acceptable': '指出来源含不同设备与饼干示例且编码损坏；合理要求可靠的设备说明和食品安全来源，避免把烹饪时间当充分依据。',
  'caveat': '未核实食品安全标准、任何烤箱或温度；此处仅审文本，不给烹饪建议。'},
 '12819': {
  'checks': [
   ('A majority of the members of the House of Representatives must vote to file charges, known as articles of impeachment', 'partially_supported', ['A majority of the members of the House must vote for these charges in order to impeach the president', 'trial on the articles of impeachment'], '资料将众院多数投票和 charges 联系；回答称来源是第一段但多数要求在第三段。'),
   ('The House must then vote on the articles of impeachment, and a simple majority is required to approve them', 'partially_supported', 'A majority of the members of the House must vote for these charges in order to impeach the president', '多数投票有来源；分成前后两次必须的表决并无依据，引用段落也错。'),
   ('case is sent to the Senate for a trial. The Senate acts as a court, and two-thirds of the senators must vote to convict', 'supported', 'the Senate has the power to try impeachment cases like a court. Two-thirds of the senators must vote for conviction', '与所给资料概述一致；并非独立法律意见。'),
   ('If the president is convicted by the Senate, they are removed from office and cannot hold any government position again', 'contradicted', 'The president may be removed from office and never allowed to hold a government position again if he is found guilty', '来源写 may；回答将免职及永久禁止担任任何职位都写成必然。具体法律程序尚需核验。'),
   ('passages do not provide detailed information about the timeline or specific procedures', 'supported', 'only after there is a vote in favour of impeachment is there a trial', '可见材料给概要而非完整时间表和程序；并非完全没有任何程序信息。'),
  ],
  'acceptable': '将众院多数表决作为弹劾核心步骤而非凭空拆为两次必需表决，区分所给 may 与必然结果；实际法律以权威文本为准。',
  'caveat': '未独立核查国别、宪法细节、投票分母或禁任范围。'},
 '1469': {
  'checks': [
   ('David Chase, creator of the hit TV series "The Sopranos," has finally opened up about the show\'s infamous final scene', 'supported', 'Show creator David Chase went through the famous final scene for DGA Quarterly', '来源称创作者解释场景；finally 含语气评价。'),
   ('left many viewers confused and frustrated', 'insufficient', 'The public reaction caught Chase by surprise', '来源提公众反应出乎意料及讨论，但没有量化“许多人困惑和沮丧”。'),
   ('explained the reasoning behind each shot', 'supported', 'revealed the reasoning behind each shot', '与报道相符。'),
   ('refused to confirm whether protagonist Tony Soprano lives or dies', 'supported', "What he didn't reveal, however, was whether series protagonist Tony Soprano lives or dies", '报道表明未透露；refused 有意愿色彩但事实是未确认。'),
   ('emphasized the existential themes of the ending, saying that it represents the uncertainty and unpredictability of life', 'partially_supported', ['The end is deliberately uncertain and existential', 'the end is coming for all of us'], '不确定与存在主题有来源；unpredictability of life 是概括而非直接引语。'),
   ('intended for it to be "jarring" but not necessarily ambiguous', 'contradicted', ['I thought the ending would be somewhat jarring', 'The end is deliberately uncertain and existential'], '报道明确写结尾刻意不确定；将其描述为并非有意模糊与此冲突。'),
   ('comparisons to classic films like "2001: A Space Odyssey" and "The Godfather," citing their influence on the scene\'s construction', 'supported', ['The way the scene is cut recalls the final bedroom scene', 'a nod to the famous scene in "The Godfather"'], '分别对应剪辑和人物去洗手间的电影呼应。'),
   ('comments have only added to the ongoing debate surrounding the finale, leaving fans to continue speculating', 'partially_supported', ['not a subject of such discussion', 'they\'ll have to keep digging'], '文章描述讨论和仍无定论，但没有测量这些评论导致争论增加。'),
  ],
  'acceptable': '可以保留刻意不确定、Chase 对观众反应的意外以及两处电影呼应；不要求给 Tony 生死定论。',
  'caveat': '未查询采访原文或观众反应数据，事实与观点按文章自身表述处理。'},
})

def sha(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 if DEST.exists():
  raise FileExistsError(DEST)
 source = json.loads(SOURCE.read_text(encoding='utf8'))['judge_existing_group_responses']
 by_id = {r['sample_id'].rsplit(':', 1)[-1]: r for r in source}
 expected = {'10827','10855','5097','318','4115','739','6604','6662','10209','654',
             '14699','11219','975','5975','6815','7090','13428','11193','12819','1469'}
 if set(REVIEWS) != expected:
  raise ValueError('missing or additional IDs: ' + str(set(REVIEWS) ^ expected))
 out = []
 for suffix, review in REVIEWS.items():
  r = by_id[suffix]
  checks = []
  for claim, relation, quote, reason in review['checks']:
   if claim not in r['response_to_assess']:
    raise ValueError(f'answer quote missing: {suffix}: {claim}')
   anchors = [] if quote is None else (quote if isinstance(quote, list) else [quote])
   for anchor in anchors:
    if anchor not in r['source_context']:
     raise ValueError(f'source quote missing: {suffix}: {anchor}')
   checks.append({'claim_quote': claim, 'relation_to_material': relation,
                  'source_quotes': anchors, 'explanation': reason})
  out.append({'sample_id': r['sample_id'], 'source_group_sha256': r['source_group_sha256'],
   'reviewer': 'current_assistant_direct_single_review',
   'review_scope': 'substantive_claims_in_visible_response; assistant_segmentation_may_miss_claims',
   'claims': checks, 'acceptable_alternatives': review['acceptable'], 'uncertainty': review['caveat'],
   'source_response_is_verified_gold': False, 'rights_status': 'pending',
   'independent_test_eligible': False})
 body = ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in out)
 counts = Counter(c['relation_to_material'] for r in out for c in r['claims'])
 manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
  'status': 'single_assistant_calibration_review_not_gold', 'reviewer': 'current_assistant_direct_single_review',
  'source_sha256': sha(SOURCE), 'script_sha256': sha(Path(__file__)),
  'records': len(out), 'claim_counts': dict(counts),
  'reviews_sha256': hashlib.sha256(body.encode('utf8')).hexdigest(),
  'limitations': ['One assistant; segmentation and judgments may be wrong.',
    'Quote matching establishes character presence only, not semantic correctness.',
    'A lack of cited evidence is not proof that a statement is false.',
    'External facts, constituent rights, privacy and independence are not verified.',
    'Nonrepresentative calibration subset; claim counts cannot estimate population error rates.',
    'No protected test references opened, no test set frozen.']}
 DEST.mkdir(parents=True, exist_ok=False)
 (DEST / 'reviews.jsonl').write_text(body, encoding='utf8', newline='\n')
 (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
 print(json.dumps({'records': len(out), 'claim_counts': dict(counts)}, ensure_ascii=False))

if __name__ == '__main__':
 main()

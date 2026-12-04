#!/usr/bin/env python3
"""Record a direct AI review of a fixed random training-side sample.

Conditional consistency only concerns the stated evidence and task contract.
Unreviewed items remain pending; none are approved for training by this script.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'outputs/data_audits/random_master_quality_review_20261121_v0_1'
EXPECTED = 'bcd326bda3f0b767f30aad9e45ee65306dcfcbf14a74cded04ec13d637cdb76d'


def r(status, scope, finding, anchors, action):
    return {'status': status, 'review_scope': scope, 'finding': finding,
            'anchors': [{'pointer': a, 'quote': b} for a, b in anchors], 'recommended_action': action}


# A quote anchors the specific observation, not a proof that the inference is correct.
R = {
12: r('issue','代码验证覆盖','min 的修正与规格一致，但给出的六个例子均落在 x 分支，未覆盖 y 分支或相等。', [('/input/specification','smaller of x'),('/reference/corrected_code','return min(')],'补充 y 分支与相等的独立输入；勿把有限例子当完整正确性证明。'),
18: r('issue','逐项结论与理由','s1 标签为 neutral，来源理由却从一个持照人士推断所有人必须持照；s2 的过去式是否排斥现在状态还涉及语用约定。',[('/input/material','Licensed Professional Counselor'),('/reference/items/0/source_annotator_reason','therefore you have to be licensed'),('/reference/items/1/source_annotator_reason','used to be a mom')],'s1 理由需改；s2 保留语用歧义，逐项复核而非沿用整题理由。'),
19: r('conditional','语法编辑','参考补充冠词、代词并大写 I，给定句意大体保留。',[('/input/instruction_and_text','long time ago'),('/reference/edited_text','a long time ago')],'作为有条件的语法编辑；本次未审权利。'),
20: r('defer','中性化与保义','bond 换成 relationship 可能弱化纽带强度，是否为必要的中性化尚不明确。',[('/input/instruction_and_text','bond between dogs and people'),('/reference/edited_text','relationship between dogs and people')],'确认中性化规则和可接受的语义变化。'),
21: r('issue','中性化与保义','liberating 表示解放／夺回，fighting 只表示战斗，参考改变事件状态。',[('/input/instruction_and_text','liberating sections'),('/reference/edited_text','fighting in sections')],'暂缓作为保义参考；若无证据，不补写事件结果。'),
22: r('issue','中性化与保义','删去 left-wing 可能丢失政治评论的具体立场；不能自动等同于移除观点。',[('/input/instruction_and_text','left-wing political commentary'),('/reference/edited_text','political commentary')],'保留事实性立场或核实原任务的删改合同。'),
23: r('defer','中性化与事实','删除 award-winning 却保留 popular；前者也可能是可核验事实，不能凭词面确定应删。',[('/input/instruction_and_text','award-winning advertising'),('/reference/edited_text','popular catchphrase')],'核实获奖及流行的依据后再决定删改。'),
24: r('conditional','改写保义','原句和改写都表示有时必须作出不可能的决定，主语由 you 改为被动表达。',[('/input/instruction_and_text','impossible choices'),('/reference/edited_text','impossible decisions')],'允许措辞多解；此处仅评给定句意。'),
25: r('issue','改写保义','school 不一定指 college，参考将学校类型无依据地缩窄。',[('/input/instruction_and_text','send her to school'),('/reference/edited_text','put her to college')],'建议保留 school，暂缓原参考作为严格保义样本。'),
26: r('defer','改写保义','原句过去时表示某些具体活动未被明确；参考现在完成时和“实施定义活动”的主语关系可能变化。',[('/input/instruction_and_text','were not specified'),('/reference/edited_text','has not defined')],'核对时态与主体后提供改写。'),
27: r('issue','改写实体保留','原句主体 Kabel Deutschland 被写成 Ms Deutschland，不能视作同一实体。',[('/input/instruction_and_text','Kabel Deutschland'),('/reference/edited_text','Ms Deutschland')],'保留原公司名；其余法律语义仍需复核。'),
28: r('defer','改写保义','illegally removed 与 unduly exported 对违法及移出范围的含义可能不同。',[('/input/instruction_and_text','illegally removed'),('/reference/edited_text','unduly exported')],'按法律文本的严格保义合同复核。'),
29: r('conditional','句子整合','参考将课程范围并入 CERAH 提供灵活模块化学习机会的句子，核心关系可追溯。',[('/input/instruction_and_text','flexible and modular opportunities'),('/reference/edited_text','flexible and modular opportunities')],'保留多个忠实改写。'),
30: r('defer','损坏文本修复','输入含重复且缺连接词；参考构成流畅句子，但连接关系部分依赖推断。',[('/input/instruction_and_text',"sport star's college plans sport star"),('/reference/edited_text','his college plans')],'标明原文损坏并核查来源上下文。'),
31: r('defer','因果与上下文','原文顺序相邻但未明确父亲的愿望就是加入铁路；参考用 Respecting his father\'s wish 连接二者。',[('/input/instruction_and_text',"Salam respected his father's wish."),('/reference/edited_text',"Respecting his father's wish")],'避免无上下文地把推断定为事实。'),
32: r('defer','损坏文本修复','原文“Collins was a Collins”损坏，参考恢复为 selector；仅凭此输入无法核实职位。',[('/input/instruction_and_text','Collins was a Collins'),('/reference/edited_text','a selector')],'回查原文或隔离该事实性填补。'),
33: r('defer','损坏文本修复','参考把损坏结尾补成“a gift he foolishly gave her”，当前文本无法独立核实其来源。',[('/input/instruction_and_text','a Don Carlo he foolishly Laura her'),('/reference/edited_text','a gift he foolishly gave her')],'查找未损坏原文；不把流畅当作事实正确。'),
34: r('conditional','语法编辑','of 改为 for 并移除不必要的逗号，原句核心意思保留。',[('/input/instruction_and_text','The main reason of this'),('/reference/edited_text','The main reason for this')],'保留其他语法正确的改写。'),
35: r('issue','代码修改约束','提交描述没有给目标包名；参考还改了公开函数参数名，关键字调用可能改变。',[('/input/commit_description','Change package name'),('/input/original_code','def load_file_as_module(file):'),('/reference/edited_code','def load_file_as_module(file_path):')],'补目标名称及兼容性合同，执行受控行为验证。'),
36: r('defer','代码修改可判定性','描述只说添加模块导入，原文件没有说明要导入哪些模块；参考中的具体模块不能由可见输入唯一确定。',[('/input/commit_description','Add module imports'),('/reference/edited_code','import analysis')],'补仓库上下文或将其排除出可唯一验证集。'),
37: r('defer','代码行为','Popen 改为 run 会改变等待行为；shell=True 与参数列表组合的效果还取决于平台和调用上下文。',[('/input/original_code','subprocess.Popen('),('/reference/edited_code','shell=True')],'补明确行为合同并在隔离环境中执行测试；此处未运行原项目。'),
38: r('defer','代码修改可判定性','提交描述没有最低版本，参考指定 2.6.5 无法从可见输入唯一确定。',[('/input/commit_description','minimum Python version'),('/reference/edited_code','(2, 6, 5)')],'补充版本要求或作为欠指定任务处理。'),
44: r('conditional','阅读题选择','材料明确抱怨菜名误译，C 对应问题；参考没有给出解释。',[('/input/question','mistranslations of Chinese dishes'),('/input/candidates/2/text','mistranslated')],'可作辅助阅读题，不能代表真实方案取舍。'),
45: r('conditional','阅读题选择','材料称停车费两元，C 的低价停车与材料一致。',[('/input/question','two yuan per day'),('/input/candidates/2/text','a little money')],'辅助阅读题；时间背景是文章所述时期。'),
46: r('conditional','阅读题选择','材料讨论何时开始以及如何鼓励而不强迫儿童阅读，B 匹配主题。',[('/input/question','There is no hard and fast rule'),('/input/candidates/1/text','when and how')],'辅助阅读题；不作为教育建议的外部事实验证。'),
47: r('issue','材料内部一致性','事故写作 2009 年，“three years after”紧接的叙述又出现 2011 年；性格选 B 仍有文本依据。',[('/input/question','September 5, 2009'),('/input/question','Three years after the accident'),('/input/question','In spring 2011')],'标记时间冲突；不应将该冲突当作选 B 一定错误。'),
48: r('conditional','阅读题选择','材料说红衣仅改变男顾客小费，B 表达女顾客方面无差异。',[('/input/question','stayed the same from female ones'),('/input/candidates/1/text','female customers')],'限定为材料中小费结果，不推断所有行为无差异。'),
49: r('conditional','阅读题选择','故事将失去左臂与对手无法抓左臂联系起来，A 是给定选项中的可解释主题。',[('/input/question','grab your left arm'),('/input/candidates/0/text','weakness')],'辅助阅读题；不推广为实际柔道防守规则。'),
50: r('issue','材料清洁与选择','候选 B 有文章支持，但 Elm Street 附近出现 prefix 标签残片，属于输入污染。',[('/input/question','prefix = st1 /Elm Streetand'),('/input/candidates/1/text','many choices')],'修复或隔离残片，同时保留原始文本以追溯。'),
51: r('conditional','阅读题选择','材料按时间介绍指纹用于交易、分类及刑事调查，B 概括历史。',[('/input/question','fingerprints taken many centuries ago'),('/input/candidates/1/text','history of fingerprinting')],'只评价文章主旨，不背书未经核实的历史细节。'),
52: r('issue','选择理由与多解','文本只描述大象触碰并覆盖熟睡者，没有直接报告它以为人已死亡；B 的心理动机为推测。',[('/input/question','An old woman fell asleep'),('/input/candidates/1/text','thought she was dead')],'不把 B 作为可由文本唯一证明的答案；补明确证据或改题。'),
53: r('conditional','阅读题选择','材料写事业发展分歧后离婚，C 关于婚姻出现问题有支持。',[('/input/question','we got a divorce'),('/input/candidates/2/text','marriage')],'辅助阅读题；不推出离婚的全部原因。'),
54: r('defer','题干清晰度','车辆靠近时观察者接收的光常增强，但 headlights become more intense 也可能指光源自身强度改变。',[('/input/question','approaches you'),('/input/candidates/0/text','headlights become more intense')],'明确观察位置及照度或视亮度，并考虑环境条件。'),
55: r('issue','选择依据与多解','A 把陪域说成函数能产生的全部输出，容易混同像集；B 的集合定义更清楚，但其自然数是否含 0 也需声明约定。',[('/input/candidates/0/text','all possible output values that the function can produce'),('/input/candidates/1/text','subset of the codomain the function can reach')],'暂缓原偏好；允许更正后的回答，不盲目翻转标签。'),
56: r('defer','候选符合任务与外部事实','B 提供名为 refugio 的项目，A 多是景点或路线；B 的地理、容量等细节未由题目给出。',[('/input/conversation/0/content','refugios de montaña'),('/input/candidates/1/text','Refugio Hielo Azul')],'可条件性比较切题程度，核实每个外部事实后再判断可靠性。'),
57: r('defer','计划完整性与可行性','B 按 21 天给路线；A 主要罗列目的地。路线交通、季节、开放等仍需外部核实。',[('/input/conversation/0/content','tres semanas'),('/input/candidates/1/text','Día 20-21')],'可条件性偏 B，但不把路线可行性视作已验证。'),
58: r('defer','事实与歧义','A 绝对否定沙漠，B 列举海岸；给定对话不提供种类或证据，dessert 亦可能是拼写歧义。',[('/input/candidates/0/text','not found in the ocean or the desert'),('/input/candidates/1/text','oceanside, sandy beaches')],'按物种和地点核对来源，避免绝对化。'),
59: r('issue','选择多解','A 和 B 都正确把负评与 positive 不匹配判为 False；仅凭既有小幅分数不能把 B 当唯一正确。',[('/input/candidates/0/text','False.'),('/input/candidates/1/text','False'),('/input/conversation/0/content','Polarity: positive')],'允许并列或引入明确偏好标准。'),
60: r('defer','方案取舍','两个回答均覆盖资源、教师、家校及健康支持，具体优先级取决于地区和评价标准。',[('/input/candidates/0/text','Teacher training and support'),('/input/candidates/1/text','Provide teacher training')],'保留多解与条件性偏好，不写成唯一客观答案。'),
61: r('issue','真实性与方案取舍','B 更像产品宣传，但添加 AI、拖放界面和安全等题干未确认能力；A 也没有很好地完成产品宣传。',[('/input/conversation/0/content','Low-Code Dynamic Rule Engine'),('/input/candidates/1/text','AI-powered'),('/input/candidates/1/text','top-notch security')],'保留创意草稿性质；删去或标示待确认的功能和安全承诺。'),
62: r('defer','格式与真实性取舍','A 有 Markdown 标题但额外称 tamper-proof；B 更精简但没有明确代码块，偏好依赖对要求的解释。',[('/input/conversation/0/content','using markdown code'),('/input/candidates/0/text','tamper-proof'),('/input/candidates/1/text','decentralized digital ledger')],'明确格式与事实标准，可提供满足两者的第三个回答。'),
63: r('conditional','选择及理由','A 识别 JavaScript 有 const、对象与箭头函数线索，但把 z 称为 Z 不准确。',[('/input/conversation/0/content','return z.request(options)'),('/input/candidates/0/text','object called `Z`')],'选择 A 可有条件成立；修正对象名称和解释。'),
64: r('conditional','文本关系','材料没交代名叫 cartman 的朋友，neutral 与给定材料相容。',[('/input/hypothesis','friend at school named cartman'),('/reference/label','neutral')],'说明未提及不等于事实为假。'),
65: r('conditional','文本关系','材料中说话者明确 aware statement was modified，与 hypothesis 否认知晓冲突。',[('/input/premise','aware that that statement was modified'),('/input/hypothesis','not aware')],'限定同一说话者及给定陈述。'),
66: r('issue','判断结论与依据','想买 iPhone 与想吃苹果可以同时成立，材料没有讨论午餐；contradiction 缺依据。',[('/input/premise','new Iphone 7'),('/input/hypothesis','an apple for lunch'),('/reference/label','contradiction')],'在给定材料合同下建议 neutral，另存建议而不覆盖上游标签。'),
67: r('conditional','文本关系','August 为第八个月，材料出生日期支持假设。',[('/input/premise','August 28, 1926'),('/input/hypothesis','eighth month')],'这是简单文本关系，非复杂证据审核代表。'),
68: r('issue','判断结论与依据','1994 是 crater 列入名录的日期；材料没有说核试验日期，不能因此判假设矛盾。',[('/input/premise','listed on the National Register of Historic Places on March 21, 1994'),('/input/hypothesis','nuke test in 1994'),('/reference/label','contradiction')],'按仅用材料的合同建议 neutral；不以外部真实试验日期补充。'),
69: r('defer','时间与地点','人们离开有天花板的房间并上楼，与某时在室外是否冲突取决于时间和空间解释。',[('/input/premise','ascend a staircase leaving a room'),('/input/hypothesis','outside')],'明确同一时点与楼梯位置后判断。'),
70: r('defer','词义强度','looking 与 staring 不一定等价，后者通常含持续或专注程度。',[('/input/premise','looking over the rail'),('/input/hypothesis','staring')],'允许标注语义强度不确定。'),
71: r('conditional','文本关系','若描述同一时刻，正在穿越障碍与睡觉通常冲突；材料没有显式固定跨句时刻。',[('/input/premise','navigate an obstacle course'),('/input/hypothesis','sleeping on the ground')],'记录同一场景／时点的前提。'),
72: r('conditional','逐字匹配','A 的 90% 出现在所给段落，B 的 00% 不在此处。',[('/input/candidates/0/text','90%'),('/input/passage','over 90%')],'仅是逐字匹配辅助任务。'),
73: r('conditional','材料问答','材料给出 Polish population estimates as high as 20,000，参考对应最高估计。',[('/input/passage','estimates as high as 20,000'),('/reference/output_text','20,000')],'限定为材料中估计，不核验现实人口。'),
74: r('conditional','材料问答','段落把相关袭击描述为 airborne assault。',[('/input/passage','an airborne assault'),('/reference/output_text','airborne')],'允许同义完整答复。'),
75: r('conditional','逐字匹配','候选 A 与段落中的 Kenneth Hamilton 字符一致。',[('/input/passage','Kenneth Hamilton'),('/input/candidates/0/text','Kenneth Hamilton')],'仅作逐字匹配任务。'),
76: r('conditional','材料问答','材料将 suprasegmentals 的研究置于 prosody 下。',[('/input/passage','prosody, the study of suprasegmentals'),('/reference/output_text','prosody')],'可接受完整同义回答。'),
77: r('conditional','材料问答','给定段落列举 semantic、episodic 和 autobiographical memory。',[('/input/passage','semantic, episodic and autobiographical memory'),('/reference/output_text','semantic, episodic and autobiographical memory')],'不将原问题拼写错误自动视为事实错误。'),
78: r('issue','可接受多解','段落既说 gymnosperms 是 open-seed seed-producing plants，也说它们是 woody plants；参考只记录后者。',[('/input/passage','seed-producing plants with open seeds'),('/reference/output_text','woody plants')],'评分合同应接受材料支持的其他恰当描述。'),
79: r('conditional','材料问答','snubber capacitor 被描述为为冲击电流提供绕过触点的路径。',[('/input/passage','A snubber capacitor'),('/reference/output_text','A snubber capacitor')],'只核对给定材料内的回答。'),
80: r('conditional','材料问答','材料说该地区大部分最终并入 Sichuan and Qinghai，参考摘录二者。',[('/input/passage','most of this area was eventually incorporated'),('/reference/output_text','Sichuan and Qinghai')],'保留“该地区大部分”和历史背景，不把题干概括当完整历史。'),
81: r('conditional','不确定性保留','材料写 presumably to cut costs，问题问 why might；参考简答可接受但完整回答应保留推测语气。',[('/input/passage','presumably to cut costs'),('/input/question','Why might')],'评分应接受并鼓励可能／推测措辞。'),
82: r('conditional','材料问答','材料称指数评估各国对 climate change 的脆弱性及适应准备。',[('/input/passage','vulnerable they are to climate change'),('/reference/output_text','climate change')],'限定为所给材料，不评价实际指数方法。'),
83: r('issue','答案完整性','材料写 Jefferson 设计并由 Clérisseau 协助，参考仅记 Jefferson。',[('/input/passage','with the assistance of Charles-Louis Clérisseau'),('/reference/output_text','Thomas Jefferson')],'允许主设计者简答，同时接受包含协助者的完整答案。'),
84: r('conditional','材料问答','段落讨论 Christ 的身体与血，参考与被问对象匹配；段落同时提示新教分支有争议。',[('/input/passage','concerning the presence of Christ'),('/reference/output_text','Christ')],'保留材料中的宗派差异，避免把争议压成无条件教义。'),
85: r('conditional','逐字匹配','韩文 passage 中含 quote 贝京的韩文写法；此处只检查文字是否相同。',[('/input/passage','베이징'),('/input/quote','베이징')],'不将字符串匹配等同于韩文全文语义审核。'),
96: r('issue','摘要归因','材料把可达莫斯科等地的推断归给 Jane\'s 并以伊朗所报射程为条件；摘要把地理可达性归给 Iran。',[('/input/material',"according to Jane's"),('/reference/output_text','southern Italy, Iran says')],'把射程归给伊朗，把有条件的可达性分析归给 Jane\'s。'),
99: r('conditional','证据关系','材料称 Boston Marathon bombing drama，没有给出 action drama 标签；信息不足与严格合同相容。',[('/input/evidence','Boston Marathon bombing drama'),('/reference/label','not_enough_information')],'不把材料未说当事实反驳。'),
100: r('conditional','数字与结论','给定材料 4.98/10 小于 5，170 reviews 与题中 170 views 用词略有不同。',[('/input/evidence','170 reviews'),('/input/evidence','4.98/10')],'核对 views/reviews 用词，但不改变数值比较。'),
101: r('conditional','数字与结论','材料 US/Canada 109.8、其他 12.1、总计 121.9，均低于主张的对应阈值。',[('/input/evidence','$ 109.8 million'),('/input/claim','over $ 110 million')],'限定为所给时点及材料。'),
102: r('conditional','时间与归因','材料称 2015 年 4 月演出并计划返回 Boston；与主张中 2015 年 5 月之前相符。',[('/input/evidence','April 2015'),('/input/evidence','return to Boston')],'计划不是实际已经返回。'),
103: r('defer','文本损坏','主张写作 capital of the Austrian team，可能原想表达 captain，但不能无标记修正并当原题。',[('/input/claim','capital of the Austrian team'),('/input/evidence','captained Austria')],'保留原题并回查原文；修复后再判断日期。'),
104: r('defer','数量边界','材料说 planning for a year；一年可能是约数，是否严格排除超过 14 个月须明确合同。',[('/input/evidence','planning for a year'),('/input/claim','more than 14 months')],'约数规则未确定前，不视作严格可判。'),
105: r('conditional','文本关系','relocated to Waldorf 与 moved to Waldorf 对应。',[('/input/evidence','relocated to Waldorf'),('/reference/label','supported')],'记录实体及材料限定。'),
106: r('issue','证据充分性','可见证据只称 BC 四人康复，未明示疾病与 2020 年；supported 超出当前截取材料。',[('/input/claim','Covid-19 recuperations in 2020'),('/input/evidence','four in BC'),('/reference/label','supported')],'先补能建立疾病、年份和地区的上下文；否则按材料不足处理。'),
107: r('issue','主张损坏','主张缺少关键谓语，不能把无法读通的句子当作完整事实主张来评判。',[('/input/claim',"would Richard 's second wife as an enemy"),('/input/evidence','would see her as an enemy')],'回查原始主张；修复需保留证据及修订来源。'),
108: r('conditional','实体指代','证据列 Universitas Atmajaya，但没有明确是 Yogyakarta 的同名机构；信息不足合理。',[('/input/evidence','Universitas Atmajaya'),('/input/claim','Universitas Atma Jaya Yogyakarta')],'不因名字相似自动合并实体。'),
109: r('conditional','证据与因果叙述','材料明确 District 5 女选手由 Peeta 的行为以为浆果可食并食用。',[('/input/evidence',"from Peeta 's actions"),('/input/evidence','were edible')],'限定在提供的叙事材料内。'),
110: r('conditional','材料关系与事实区分','给定材料说 2014 年 10 月，和主张的 2013 年 12 月冲突；材料是否真实另查。',[('/input/evidence','October 25 , 2014'),('/input/claim','2013 film released in December')],'这是材料内部关系判断，不能据此宣称现实发行日期。'),
111: r('defer','证据与外部事实','材料说没有导演且完全即兴，支持部分主张；演员是否即兴与材料真实性仍需单独核查。',[('/input/evidence','without any director'),('/input/evidence','complete improvisation')],'限定为材料关系题；不当作已核验的电影事实。'),
112: r('issue','指代与证据','证据只用 It 指影片，当前截取材料没有明确把 It 连接到 Deadpool；不能直接据此反驳。',[('/input/evidence','It is the eighth installment'),('/input/claim','Deadpool is the second installment')],'补全来源中可追溯的先行词；否则按信息不足处理。'),
113: r('conditional','回答与材料','材料明确 Aquarius 由 Radofin 设计、Mattel 1983 发布，回答 Aquarius 得到支持。',[('/input/material','Aquarius is a home computer designed by Radofin'),('/input/response','Aquarius')],'只是简单单项证据核对。'),
114: r('conditional','选择与时间限定','材料连接 Bilawal 的出生医院和其担任主席的信息，B 有支持；current 应限定材料时点。',[('/input/material','gave birth to a son Bilawal'),('/input/candidates/1/text','Lady Dufferin Hospital')],'评分时保留当前时点和材料范围。'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(record, pointer):
    value = record
    for part in pointer.lstrip('/').split('/'):
        part = part.replace('~1', '/').replace('~0', '~')
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def main():
    sample = DIR / 'sampled_records.jsonl'
    if sha(sample) != EXPECTED:
        raise ValueError('fixed random sample hash mismatch')
    rows = [json.loads(line) for line in sample.read_text(encoding='utf-8').splitlines()]
    if len(rows) != 114 or len({x['review_item'] for x in rows}) != 114:
        raise ValueError('unexpected sample IDs/count')
    output, holds = [], []
    counts = defaultdict(Counter)
    checked_anchors = 0
    for row in rows:
        n = row['review_item']
        record = row['record']
        review = R.get(n)
        if review is None:
            review = {'status': 'pending', 'review_scope': None, 'finding': None,
                      'anchors': [], 'recommended_action': '尚未直接语义审核。'}
        for anchor in review['anchors']:
            value = resolve(record, anchor['pointer'])
            if not isinstance(value, str) or anchor['quote'] not in value:
                raise ValueError(f'item {n}: invalid anchor {anchor}')
            checked_anchors += 1
        op = record.get('operation')
        result = {'review_item': n, 'pool': row['pool'], 'source_path': row['source_path'],
                  'source_sha256': row['source_sha256'], 'source_line_1based': row['source_line'],
                  'sample_id': row['sample_id'], 'operation': op,
                  'source_dataset_id': (record.get('source') or {}).get('dataset_id'),
                  'known_quarantine_flags_at_sampling': {
                      'existing_cross_split_quarantine': row.get('existing_cross_split_quarantine'),
                      'known_prompt_overlap_id_match': row.get('known_prompt_overlap_id_match')},
                  'review': review,
                  'rights_status': 'not_decided_by_this_review',
                  'split_isolation_status': 'not_decided_by_this_review',
                  'approval_for_training_or_test': False}
        output.append(result)
        counts[row['pool'] + '/' + str(op)][review['status']] += 1
        if review['status'] in ('issue', 'defer'):
            holds.append({'source_path': row['source_path'], 'source_sha256': row['source_sha256'],
                          'source_line_1based': row['source_line'], 'sample_id': row['sample_id'],
                          'review_item': n, 'review_status': review['status'],
                          'reason': review['finding'], 'action': 'hold_pending_resolution'})
    dest, hold_file, manifest_path = DIR / 'reviews.jsonl', DIR / 'semantic_hold_keys.jsonl', DIR / 'review_manifest.json'
    if any(p.exists() for p in (dest, hold_file, manifest_path)):
        raise FileExistsError('review output already exists; use a new version')
    dest.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in output), encoding='utf-8')
    hold_file.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in holds), encoding='utf-8')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'reviewer': 'current AI assistant',
                'sample_sha256': EXPECTED, 'script_sha256': sha(Path(__file__)),
                'counts_by_stratum': {k: dict(sorted(v.items())) for k, v in sorted(counts.items())},
                'anchor_substring_checks': checked_anchors, 'hold_key_count': len(holds),
                'outputs': {p.name: sha(p) for p in (dest, hold_file)},
                'limits': ['Anchors prove only that quoted strings occur at the recorded paths.',
                           'conditional means narrow consistency, not globally valid or training approved.',
                           'issue and defer are conservative review holds, not proven population error rates.',
                           'pending is not reviewed and is never counted as a pass.',
                           'Reviews come from one AI assistant and are not independent corroboration.',
                           'Rights, privacy, source and train/test isolation are not decided here.',
                           'Holds are an overlay only; existing training scripts do not automatically consume them.']}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'counts_by_stratum': manifest['counts_by_stratum'], 'holds': len(holds),
                      'anchors': checked_anchors}, ensure_ascii=False))


if __name__ == '__main__':
    main()

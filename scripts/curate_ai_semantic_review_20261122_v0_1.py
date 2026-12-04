#!/usr/bin/env python3
"""Persist this assistant's direct, itemized review of selected training candidates.

This file records judgments made by the assistant; it does not infer them with
rules or change the underlying data. Anchors and identity checks are mechanical.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'outputs/data_audits/random_master_quality_round2_20261121_v0_1/sampled_records.jsonl'
PRIOR = ROOT / 'outputs/data_audits/random_master_round2_direct_review_20261121_v0_1/reviews.jsonl'
OUT = ROOT / 'outputs/data_audits/ai_semantic_review_round2_20261122_v0_1'
SAMPLE_SHA = 'e64898a40ef9a2fe11d81dea06f43872c151f40d0e664b7e9f6e234b8b7a02bc'

# item, status, scope, input anchor, reference anchor, direct-review finding
REVIEWS = [
 (180,'issue','逐项 NLI 核对','friends with Will for thirteen years','contradiction','s2：朋友关系和像家人都不能排除实际亲属关系；s3 的名字拼写与人物指代需区分。'),
 (181,'issue','逐项 NLI 核对','may I ask the Leader','contradiction','s3：问领袖是否作声明不证明议员没有被要求通过法案；s1 的 may 和 s2 的称谓有解释歧义。'),
 (182,'hold','逐项 NLI 核对','President Bush gave','entailment','s1：材料没有区分老布什与小布什，不能仅据截段锁定 Bush Sr.；s2 的家族事实不在材料中。'),
 (183,'issue','逐项 NLI 核对','quite covered them from sight','entailment','s1：蛋是被羽毛遮住，而不是巢中没有蛋；原参考 entailment 与材料及来源理由冲突。'),
 (184,'hold','逐项 NLI 核对','based in London','long and short term investment','所在地与法律注册地未必相同，长期投资及 overlooked 的确切含义需要明确合同。'),
 (185,'issue','逐项 NLI 核对','it is free for anyone','Its not clear if food will be available','s2：活动免费不等于餐饮免费；s3 句子不完整，不能以稳定的命题判定。'),
 (186,'hold','逐项 NLI 核对','His eyes began to hurt immediately','sun only hurt Mike','s1 从个案泛化到所有人的眼睛；s2 的 planet 和损坏句式妨碍明确解释。'),
 (187,'hold','逐项 NLI 核对','Before you can properly dress a wound or scab','Sterile gauze','s1 的干燥要求限于处理前；s2 的 scan 可能是拼写错误，不能擅自修为 scab 再判。'),
 (188,'issue','逐项 NLI 核对','3 feet wide','24 square feet','s1 体积 24 立方英尺；s2 来源理由将立方英尺误写为平方英尺，面积类型也未指定；s3 最大尺寸未由最低要求确定。'),
 (189,'issue','逐项 NLI 核对','dropped into the cup','double negatives fool the AI','s1 双重否定按字面肯定转弯和落杯，与 contradiction 参考不符；s3 还需约定指代。'),
 (190,'hold','逐项 NLI 核对','Rensselaer County, New York','multiple lakes called Spring Lake','s1 要说明同名湖是否指同一实体；s2 材料未给人口不等于现实中人口未知，neutral 可成立。'),
 (191,'issue','逐项 NLI 核对','stock was up $6.20 to $17.20','dipped below $17','s1 一次价格不足以证明全天持续高于 17；s2 的 offering price 与开盘价含义应区分。'),
 (192,'issue','逐项 NLI 核对','population was 11,093 at the 2016 census','2017 census is never mentioned','s1 是不同年份，2016 数据不能直接反驳 2017；s3 的 most 在通常逻辑下不必排除全部。'),

 (193,'conditional_consistent','改写保义与语法','first in 1748','first in 1748','在给定单句范围内保留莎士比亚与 1748 年，逗号和时态修改可通顺地表达过去记载。'),
 (194,'issue','改写保义与语法',"teacher's helping","helping assistance",'参考仍有不自然的重复表达 helping assistance；可改为 needs the teacher’s help。'),
 (195,'issue','改写保义与语法','too much exceptions','many expectations','把 exceptions 改成 expectations 需要推测原意，不能仅因语法修正而替换语义。'),
 (196,'issue','改写保义与语法','policy of neutrality','policy of nonalignment','neutrality 和 nonalignment 相关但不等同，材料不足以授权改动政策性质。'),
 (197,'issue','改写保义与语法','a large training ground','a training ground','删除 large 会丢失规模信息，原句未展示该形容词为何必须删除。'),
 (198,'conditional_consistent','改写保义与语法','selfish queen','queen -karishma','删除带贬义的 selfish 并保留姓名和称谓；只评价这一处去主观修订。'),
 (199,'issue','改写保义与语法','enormously expensive','also expensive','仍保留缺少量化标准的主观判断 expensive；去掉程度词不等于完成中性化。'),
 (202,'issue','改写保义与语法','become pregnant','have children','想怀孕不等于想有孩子，参考还把征求医生建议弱化成泛泛交谈。'),
 (204,'hold','改写保义与语法','solid smoke','actual torches flickering','solid smoke 是有修辞性的描述，参考引入 actual 和 flickering；强度与新增细节需上下文。'),
 (205,'issue','改写保义与语法','flagship paper','part of the Sun-Times','仅说属于媒体集团，丢失旗舰报纸这一关键关系。'),
 (206,'issue','改写保义与语法','for unknown reasons','However, she left','遗漏原因未知，并在脱离上下文时用 she 取代 Tosca；however 也预设转折语境。'),
 (207,'issue','改写保义与语法','In 1976','team then moved','删除年份 1976 并加入 then；无上下文时改变了可用时间信息。'),
 (209,'conditional_consistent','改写保义与语法','shares a border','next to every country','保留所有南美国家及厄瓜多尔、智利两个例外；next to 近似转述接壤但精确合同可优先 retains shares a border。'),
 (210,'issue','改写保义与语法','Greek word for turtles','particular genus of turtles','参考引入属名冲突并遗漏原文词源和 chelys 用法，不能视为原句简化。'),
 (211,'hold','改写保义与语法','does not appear to be routine','common thing','routine 可以表示例行程序，common 表示常见；缺上下文不能保证等价。'),
 (212,'issue','改写保义与语法','design improved','design improves','原句过去时改为现在时，不是必要的语法修正，可能改变时间指向。'),
 (213,'hold','改写保义与语法','life support systems','maintaining living conditions','life support 范围与 maintaining living conditions 不完全确定，intact 与 untouched 也非严格同义。'),
 (214,'issue','改写保义与语法',"forgotten her","forgot about it",'her 改成 it 丢失人物指代，不是保义改写。'),
 (215,'hold','改写保义与语法',"when I'm in town",'when I get to the city','在城里期间与到达城市时并非严格等同，town 与 city 也可能指不同地点。'),
 (216,'issue','改写保义与语法','for the transformation',"you'il",'you’il 拼写损坏；metamorphosis 可能比 transformation 更窄，缺少上下文。'),
 (217,'hold','改写保义与语法','Like a hawk','as a hawk','参考 as a hawk 可能读成她本身是鹰，原句是明示类比。'),
 (218,'issue','改写保义与语法','several deficiencies','have also been identified','新增 also 预设其他事项；surveillance 改为 supervision 有语义范围差异。'),
 (219,'issue','改写保义与语法',"what he can and can't do","what he's capable of and I don't",'参考句语法损坏，也没有清晰保留既了解能做什么又了解不能做什么。'),
 (220,'issue','改写保义与语法',"own dialect",'own idiolect','dialect 与 idiolect 含义不同；literated 亦不是此处自然表达。'),
 (221,'issue','改写保义与语法','goes into foreclosure','house is impounded','foreclosure 的住房止赎过程不等同于物品被扣押；参考改变法律情境。'),
 (223,'hold','改写保义与语法','presentation of the files','submission of proposals','files 未必是 proposals；仅凭此句无法确认替换后范围和委员会措辞保持一致。'),
 (224,'conditional_consistent','改写保义与语法','in 1930','in 1930','合并重复片名，保留 Krugers、1930 年与 Yuhana 作品改编关系。'),
 (225,'conditional_consistent','改写保义与语法','for personal reasons','for personal reasons','连接残缺句并保留赛季、早期结果及因个人原因离开；不额外断言结果导致离开。'),
 (226,'conditional_consistent','改写保义与语法','make boiled egg','make a boiled egg','补充单数可数名词冠词，原义保留。'),
 (227,'conditional_consistent','改写保义与语法','avoid her from committing suicide','prevent her from committing suicide','修正动词搭配并保留防止其自杀的目的。'),
 (228,'hold','改写保义与语法','a concerning matter of discussion','a concerning matter for discussion','介词调整不一定解决整句不自然的表达；concerning 的 intended sense 及保义需要上下文。'),

 (293,'conditional_consistent','候选回答相对比较','suma de vectores de manera simple','rank_chosen','A 说明分量相加和首尾连接；B 对图形拼接的描述较含糊。这个偏好有依据，但 A 的完整性仍可改进。'),
 (294,'conditional_consistent','候选回答相对比较','allowed to be around children','rank_chosen','A 清晰反对仅基于性取向限制教学；B 的 nothing will happen promise 过于绝对。只判相对偏好。'),
 (295,'hold','候选回答相对比较','крупнейшие 5 городов','rank_chosen','两项给出相同五城市；A 多了年份和人口但原题无来源，不能仅凭详略把 A 定为唯一优选。'),
 (296,'conditional_consistent','候选回答相对比较','adrianus herman','score_chosen','A 比 B 少大量未经材料支持的履历；但 A 的年龄、教团展开也需证实，因此不是完整事实通过。'),
 (297,'conditional_consistent','候选回答相对比较','programmer<sep>Tail: write ai','score_chosen','规则允许一般能力和专门能力；B 的 Yes 与题设相符，A 承认可能后却给 No。'),
 (298,'issue','候选回答相对比较','A dog and a dust storm','score_chosen','B 明确回答 No，但 dog 是 animal、dust storm 是 weather event；A 也偏题，二者均不适作高质量正例。'),
 (299,'issue','候选回答相对比较','sixteen years later','score_chosen','A 说诗作原发表于 1887，但原文是弟弟在 1887 年去世、十六年后诗才出版；两候选均含未证实细节。'),
 (300,'conditional_consistent','候选回答相对比较','ابحث عن المطاعم','score_chosen','A 相比 B 的大量无关续写更贴近原句，但 ask for 非 search for，且附加解释、不全小写；只认可相对排序。'),
 (301,'hold','候选回答相对比较',"victoria beckham kids names",'score_chosen','两项都给出四个名字；B 增加中间名，不足以使 A 唯一更优；外部人物事实未独立核实。'),
 (302,'issue','候选回答相对比较','My friend is ill','score_chosen','A 的首个 No 之外生成多道未经请求的题及答案；B 只有 Ye。即便 A 相对可读，也不是符合合同的高质量答案。'),
 (303,'issue','候选回答相对比较','credit card combination','score_chosen','B 将奖励点数直接与金额相加，并按各卡完整消费分别计分、选前两张，不能证明组合最优；A 也未完成可用方案。'),
 (304,'hold','候选回答相对比较','Translate it from the English language to the Telugu language','score_chosen','指令说英语译泰卢固语，输入却已是泰卢固语；B 输出英语，A 的译文质量也需熟悉泰卢固语的独立复核。'),
 (305,'conditional_consistent','候选回答相对比较','Reverse all words of length','score_chosen','B 指出两个单字符 a 倒置后仍为 a；A 错说不存在单字符词，B 的理由更符合输入。'),
 (306,'conditional_consistent','候选回答相对比较','ice cream likes to eat children','score_chosen','A 直接指出冰淇淋不会进食；B 的拒答较多余。A 对冰淇淋材料的概括不应理解为排除非乳版本。'),
 (307,'issue','候选回答相对比较','15 distinct and diverse job titles','score_chosen','A 在第 10 项处截断，未完成 15 项及代码；B 也未完成且提供不正确的 dict(string) 示例。'),
 (308,'issue','候选回答相对比较','first digit denotes the candies in tens','score_chosen','B 把第一位当百位并声称唯一 615；条件有多解。例：按首位为十位、次位为个位、第三位为百位的约定，165 与 264 均符合首减第三等于次位。'),
 (309,'issue','候选回答相对比较','including hazardous waste','score_chosen','B 对危险废物的分类处理和无法闭环情况没有交代，还暗示 3D 建模可确保闭环；不能作为完整可靠方案。'),
 (310,'conditional_consistent','候选回答相对比较','person fly without the help of any tools','score_chosen','在日常“自主持续飞行”解释下 B 纠正前提且解释人体限制；不评价自由落体等不同飞行定义。'),
 (312,'hold','候选回答相对比较','comprehensive immigration reform proposals','score_chosen','A、B 对 2013 年 S.744 与 Gang of Eight 的关系叙述不一致；具体法案与时效需外部权威来源核实。'),
 (313,'conditional_consistent','候选回答相对比较','plan for reducing employee turnover','score_chosen','A 比 B 多诊断、薪酬、访谈与持续评估，作为一般计划较完整；B 亦合理，缺少组织情境与量化目标。'),

 (314,'conditional_consistent','前提与假设关系','US non-profit think tank','neutral','前提未说明 Google 是否赞助，neutral 符合所给内容。'),
 (315,'conditional_consistent','前提与假设关系','appears to entirely retaliatory','neutral','引述只是个人对报复性的判断，不能推出评论经事实认定具有报复性。'),
 (316,'hold','前提与假设关系','progressing in his recovery','entailment','恢复和争取季后赛回归暗示当前缺阵，但并未明确说当前无法出场；需区分直接蕴含与合理推测。'),
 (317,'hold','前提与假设关系','Going into a fight blind','entailment','blind 指对战斗情况缺乏了解，不必严格等同不知道周围环境；措辞可能是合理解释但非确定同义。'),
 (318,'conditional_consistent','前提与假设关系','hunting the smaller ones','contradiction','前提明确较大的动物在猎捕较小动物，与较小动物没有被猎捕矛盾。'),
 (319,'conditional_consistent','前提与假设关系','an 0-for-4 day','contradiction','在完整同一场赛事记录的正常解释下，0-for-4 与同一日 0-for-5 不一致。'),
 (321,'conditional_consistent','前提与假设关系','around 240 inmates','neutral','材料提及拘押及争议，没有给出其违法与否，neutral 合适。'),
 (322,'hold','前提与假设关系','Saudi Arabia, the biggest oil producer','contradiction','国家与个人作为油生产者的比较口径可能不同；若按同一唯一排名则矛盾，合同需界定。'),
 (323,'hold','前提与假设关系','near Christmas time','entailment','圣诞节是冬季假日依赖北半球季节语境，前提未明确采用该地理约定。'),
 (324,'conditional_consistent','前提与假设关系','reading a paper','neutral','正在看报不能确定人在室外或阅读体育版。'),
 (325,'issue','前提与假设关系','talks to guests about various tomato varieties','entailment','厨师谈番茄并展示番茄，不能必然推出过去用番茄烹饪过；neutral 更符合所给前提。'),
 (326,'conditional_consistent','前提与假设关系','officer saluting','entailment','敬礼是一种姿势或动作，在一般用法下可归为 gesturing。'),
 (328,'issue','前提与假设关系','two boys that are eating ice creams','contradiction','吃冰淇淋、牵手与踢球不必互斥；父子关系和踢球未证实，不能直接认定矛盾。'),
 (329,'issue','前提与假设关系','selling art on the street','contradiction','同一人卖艺术品不排除也售马车乘坐服务；街道也可能位于画廊前，假设缺证据但不必矛盾。'),
 (330,'conditional_consistent','前提与假设关系','admire a birthday cake','neutral','蛋糕主人、婴儿生日及家庭关系均未给出，因此不能蕴含假设。'),
 (331,'conditional_consistent','前提与假设关系','tries to stop him','neutral','试图阻拦没有交代是否成功；不能确定对方是否突破。'),
 (332,'conditional_consistent','前提与假设关系','another man in the background wears headphones','entailment','一人站在电子设备前，另一人戴耳机，符合较宽泛的转述。'),
 (333,'conditional_consistent','前提与假设关系','Two women look at a camera','neutral','前提未说明身高；只从 women 能推出 humans，不能推出 tall。'),
 (334,'conditional_consistent','前提与假设关系','showing a red meat','neutral','前提没有说明肉是否 kosher 或人物是否在 inspect，neutral 合适。'),

 (445,'hold','回答与材料核对','It has been covered by bands','non_hallucinated','材料支持 Fu Manchu 是南加州乐队并翻唱 it，但截段未明确 it 指 Godzilla；需补上下文。'),
 (446,'hold','依据材料比较回答',"Parton's rerecording of",'B','B 对应原文重录歌曲线索，但材料没有明确证明该重录版本收录于 Heartbreak Express；题目前提需核实。'),
 (447,'issue','回答与材料核对','Dawn of the Planet of the Apes is a 2014','hallucinated','回答未给出片名且不完整，但二分类合同要求检查无依据或矛盾，不能自动把未回答等同于编造；需单列不回答。'),
 (448,'issue','依据材料比较回答','3 full length albums','B','只给出 Nude 的专辑数量，没给 Sum 41 的数量；A、B 都无法仅凭材料完成比较，应允许信息不足。'),
]

# Additional item-level opinions for the assembled ANLI examples. Each quote is
# checked against the supplied material, not against knowledge outside it.
ANLI_ITEMS = {
180:[('s1','conditional_consistent','thirteen years','13 年是友谊时长，不是年龄。'),('s2','issue','basically family','像家人和是朋友都不排除他们也有亲属关系。'),('s3','hold','Chad had been friends','若谈名字拼写可数 z；若谈人物则主张含义不明。')],
181:[('s1','hold','may I ask the Leader','may 可指可能性或许可，材料只是提出询问。'),('s2','hold','Honourable senators','honourable 可为议会称谓，不必证明道德品性。'),('s3','issue','make a full statement','请求声明不排除另有法案请求。')],
182:[('s1','hold','President Bush gave','未指定 Sr. 或 Jr.，不能只据节选确定是老布什。'),('s2','conditional_consistent','President Bush gave','节选没有说明总统之父的任职经历。')],
183:[('s1','issue','quite covered them from sight','蛋被遮住，与没有蛋不同。'),('s2','conditional_consistent','a great bird','材料没说鸟的种类。'),('s3','conditional_consistent','Blacky looked straight down','没有说明鸟是否认识 Blacky。')],
184:[('s1','hold','based in London','公司所在地与法律身份或注册地需要区分。'),('s2','hold','based in London','overlooked 可表示忽视或误用为监管，IRS 关系未说明。'),('s3','hold','support investors','支持投资不自动限定投资期为长期。')],
185:[('s1','conditional_consistent','May 12','五月是第五月。'),('s2','issue','food, drinks and games','提供食物饮料及活动免费不能推出食物饮料免费。'),('s3','issue','The Rock Festival','假设在 b 处截断，不是完整可判断命题。')],
186:[('s1','hold','His eyes began to hurt','个案不足以严格推出对所有眼睛的普遍结论。'),('s2','hold','looked to the sides','sun 被称为 planet 且语句损坏，待澄清后再判断 any angle。')],
187:[('s1','hold','Before you can properly dress','原文要求处理前干燥，泛化成任何时候都应干燥有歧义。'),('s2','hold','sterile non-adhering gauze','scan 不是 scab，不能无记录地修正后判标签。'),('s3','conditional_consistent','sterile non-adhering gauze','针对伤口建议不粘纱布，未说粘性纱布在所有场景永远不可用。')],
188:[('s1','conditional_consistent','3 feet wide','3×2×4 为 24 立方英尺。'),('s2','issue','2 feet deep','来源理由将体积 24 标成平方英尺；要区分底面积、表面积或其他面积。'),('s3','hold','a minimum of','最低尺寸不决定市场最大可购尺寸。')],
189:[('s1','issue','one last turn','逐个消去双重否定后仍为转弯且落杯，与 contradiction 不符。'),('s2','hold','sole survivor of par','需要明确 sole survivor 和 survived par 的赛事范围。'),('s3','hold','The ball','若 puck 指同一球则与球形对象冲突，若独立对象则材料未谈及。')],
190:[('s1','hold','Rensselaer County, New York','若复指该湖则与北卡罗来纳地点冲突；其他同名湖另论。'),('s2','conditional_consistent','Town of Berlin','材料没给人口，不能据此说真实人口未知。')],
191:[('s1','issue','to $17.20','仅给定一个价格，不能推断全天持续超过 17。'),('s2','hold','initial offering price of $11','发行价不必等同开盘价；started 的时间口径需要明确。')],
192:[('s1','issue','at the 2016 census','2016 数值不能直接反驳 2017 数值。'),('s2','conditional_consistent','at the 2016 census','1016 与 2016 是不同年份，不能自行当作笔误。'),('s3','issue','Most of the Village','most 在该合同下不必排除全体，不能必然推出有一部分不在内。')],
}


def digest(path: Path) -> str:
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def text_values(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, list):
        for y in x:
            yield from text_values(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from text_values(y)


def has_quote(obj, quote):
    return any(quote in value for value in text_values(obj))


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if digest(SAMPLE) != SAMPLE_SHA:
        raise ValueError('Frozen sample SHA-256 differs')
    samples = {r['review_item']: r for r in map(json.loads, SAMPLE.read_text(encoding='utf-8').splitlines())}
    prior_items = {r['round2_review_item'] for r in map(json.loads, PRIOR.read_text(encoding='utf-8').splitlines())}
    if len(samples) != 448 or len(REVIEWS) != len({x[0] for x in REVIEWS}):
        raise ValueError('Unexpected sample count or duplicate review items')
    rows, holds = [], []
    for item, status, scope, input_quote, reference_quote, finding in REVIEWS:
        if item in prior_items:
            raise ValueError(f'Already in prior review: {item}')
        r = samples[item]
        record = r['record']
        reference_pointer = '/reference'
        if reference_quote in {'rank_chosen', 'score_chosen'}:
            reference_pointer = '/reference/answer_id'
            reference_quote = record['reference']['answer_id']
        if not has_quote(record['input'], input_quote) or not has_quote(record['reference'], reference_quote):
            raise ValueError(f'Anchor missing for item {item}')
        if status not in {'issue', 'hold', 'conditional_consistent'}:
            raise ValueError(f'Unexpected status: {status}')
        checks = []
        if item in ANLI_ITEMS:
            candidates = {x['item_id']: x for x in record['input']['candidate_response']}
            references = {x['item_id']: x for x in record['reference']['items']}
            if set(candidates) != {x[0] for x in ANLI_ITEMS[item]} or set(references) != set(candidates):
                raise ValueError(f'ANLI item coverage differs: {item}')
            for part, part_status, quote, note in ANLI_ITEMS[item]:
                if quote not in record['input']['material']:
                    raise ValueError(f'Material quote missing: {item}/{part}')
                checks.append({'item_id': part, 'candidate_text': candidates[part]['text'],
                               'source_label': references[part]['label'], 'status': part_status,
                               'evidence_quote': quote, 'finding': note})
        identity = {'round2_review_item': item, 'pool': r['pool'], 'source_path': r['source_path'],
                    'source_sha256': r['source_sha256'], 'source_line_1based': r['source_line_one_based'],
                    'sample_id': r['sample_id'], 'operation': record['operation'],
                    'source_dataset_id': record['source']['dataset_id']}
        row = {**identity, 'review': {'status': status, 'review_scope': scope, 'finding': finding,
                'anchors': [{'pointer': '/input', 'quote': input_quote},
                            {'pointer': reference_pointer, 'quote': reference_quote}],
                'item_checks': checks,
                'recommended_action': ('暂缓并按意见补充上下文、修订参考或评分合同，再复核' if status != 'conditional_consistent'
                                       else '仅表明本意见覆盖的方面可接受；许可、隐私、隔离和其他维度待审')},
               'reviewer': 'current_assistant_single_ai_reviewer',
               'rights_status': 'not_decided_by_this_review',
               'split_isolation_status': 'not_decided_by_this_review',
               'approval_for_training_or_test': False}
        rows.append(row)
        if status in {'issue', 'hold'}:
            holds.append({k: identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')}
                         | {'reason': finding, 'review_status': status, 'action': 'hold_pending_resolution'})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ai_review_', dir=OUT.parent) as tmp:
        stage = Path(tmp)
        write_jsonl(stage / 'reviews.jsonl', rows)
        write_jsonl(stage / 'semantic_hold_keys.jsonl', holds)
        manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
                    'status': 'direct_ai_review_not_independent_not_training_approval',
                    'sample_sha256': digest(SAMPLE), 'prior_review_sha256': digest(PRIOR),
                    'script_sha256': digest(Path(__file__)),
                    'review_count': len(rows), 'hold_count': len(holds),
                    'counts_by_status': dict(Counter(r['review']['status'] for r in rows)),
                    'counts_by_operation_and_status': dict(Counter(r['operation'] + '/' + r['review']['status'] for r in rows)),
                    'anli_item_checks': sum(len(r['review']['item_checks']) for r in rows),
                    'outputs': {x: digest(stage / x) for x in ('reviews.jsonl','semantic_hold_keys.jsonl')},
                    'limits': ['One AI reviewer, not independent cross-checking.',
                               'Quoted-string checks establish anchors, not semantic correctness.',
                               'Conditional consistency is scoped, not overall approval.',
                               'No rights, privacy or split isolation determination.',
                               'Judgmental selection within the frozen stratified sample; no population accuracy estimate.',
                               'Original candidate rows and labels are not changed.']}
        (stage / 'review_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({k: manifest[k] for k in ('review_count','hold_count','counts_by_status','counts_by_operation_and_status','anli_item_checks')},ensure_ascii=False))


if __name__ == '__main__':
    main()

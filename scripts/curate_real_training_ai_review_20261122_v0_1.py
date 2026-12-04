#!/usr/bin/env python3
"""Record the current assistant's direct review of the fixed training sample."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SAMPLE_DIR=ROOT/'outputs/data_audits/real_training_ai_review_sample_20261122_v0_1'
SAMPLE=SAMPLE_DIR/'sampled_records.jsonl'
OUT=ROOT/'outputs/data_audits/real_training_ai_semantic_review_20261122_v0_1'
EXPECTED='1de878c7834db9e27697060bf5020a7c287b287144b024558255e0e34bd3bb5a'

# (sample item, status, input anchor, reference anchor, scoped opinion, next action)
# The opinions are direct AI readings of the frozen examples, not independent review.
REVIEWS=[
 (1,'conditional_consistent','he was a great captain','he was a captain','去掉主观褒义 great，同时保留职业列举；仅在普通去观点合同下有条件一致。','保留本意见；姓名、许可与其他维度另审。'),
 (2,'issue','an important scottish mathematician','an scottish mathematician','删除主观 important 达到目标，但参考中的 an scottish 有明显冠词错误，应为 a Scottish；原始日期连接符为正常 en dash，并非数据编码错误。','提出保留日期与人物信息的语法修订，复核后再考虑使用。'),
 (3,'conditional_consistent','ageing problems','aging problems','参考将 governments 改成单数以配合 its，并采用 aging 拼法；未发现所查范围内的含义冲突，英美拼法都可接受。','勿把英式 ageing 本身判错；其他维度待审。'),
 (4,'issue','purchasing your own housing','access their own accommodation','参考把购买自有住房变为获得住宿，购买关系和所有权不再明确，their 的指代也不清。','修订为保留购买和自有住房关系的多种可接受改写。'),
 (5,'hold','shows a positive result to this result','shows a positive result for this disease','原句重复 result，参考推测阳性结果针对疾病；材料未交代何种测试或疾病，不能完整确认这一补写，医学因果也未经验证。','暂缓；取得上下文或限定为不增加医学事实的语言编辑。'),
 (6,'issue','no immediate prospect of having one','will not have any railway systems','没有近期建造前景变成断言近期不会有；would be 还被改为 would have been，条件与时态均发生变化。','重写时保留前景不确定性、条件和原时态。'),
 (7,'hold','Add `analyze` to `expyfun` init','from . import analyze','参考增加包内 analyze 导入，与摘要表面目标一致；未提供该模块、导入依赖或运行环境，不能确认导入可用。','保留待核；补仓库上下文及受限验证。'),
 (8,'hold','This ensures the welcome post is sufficiently welcoming.','Welcome to IATI Discuss','参考增加欢迎帖地址、XPath 与断言，形式符合测试目的；页面快照、工具定义和网络依赖缺失，无法判断断言有效性。','取得可固定的页面和依赖后再核，不以静态外观代替执行。'),
 (9,'hold','Fix manual path hack after relocate','sys.path.append','提交说明没有提供搬迁后的实际路径；参考替换为机器相关的绝对路径，单凭题目无法推导，也需检查是否暴露环境信息。','暂缓或重构成可移植且有明确目标路径合同的任务。'),
 (10,'conditional_consistent','Remove leading underscores from variables.','decimal_spaces','静态检查中局部变量去下划线后各处引用保持一致；未执行，unicode 等运行时兼容性及仓库行为未确定。','补 Python 版本和行为测试；此处仅为静态范围一致。'),
 (11,'hold','Convert path to lowercase when normalizing','if path is None','小写转换放入 to_slug，同时额外将 None 输入从原有错误路径改为空字符串；摘要未说明是否允许这些外围行为变化。','补全接口及保留行为合同后复核，分别检验字符串与 None。'),
 (12,'hold','¿Cuáles son las ventajas y desventajas','B','A 先澄清海盗行为的含义；B 假设数字盗版并给出利弊，但部分质量和风险表述过于概括。按是否优先澄清可有不同取舍。','记录适用条件与双方缺陷，不把来源单选当唯一客观真值。'),
 (13,'conditional_consistent','Què puc fer si he perdut el bus','A','A 给出交通、联系和改期选择；B 也提供可用的出租车与通知建议。A 较全面但更长，偏好取决于简洁性和情境。','把 B 作为可能可接受的备选，不把长度当作唯一依据。'),
 (14,'hold','Quyển sách Nghìn lẻ một đêm','B','A 给出作品类别与地域；B 给类别与常见故事例子。两者各有可取之处，是否要求例子、地域与版本差异未指定。','允许条件偏好或并列；不同版本的故事收录需另核。'),
 (15,'hold','оптимизации ее производительности','B','B 提到并行数据、注意力和量化，但声称剪枝量化不会损失准确率，且把 BLEU 比较对象说成原文而非参考译文；A 也有不稳妥建议。','分别评估相对偏好与候选自身技术正确性，不把来源高排名当可靠教程。'),
 (16,'issue','small but functional Python example','A','被选 A 的 SHA-256 内核明确留空，list_of_data 未定义，不能作为可运行示例；B 也没有提供要求的功能示例。','保留相对排序为待判断；若允许拒选应考虑均不合格，需构造可运行替代示例。'),
 (17,'conditional_consistent','being better at googling','A','A 提供关键词、引号和站点限制等可操作建议；B 主要自我推销。隐私窗口不保证消除全部个性化。','A 的相对优势有依据，保留隐私窗口效果限定。'),
 (18,'issue','unknown number of values','B','A 的 return 列表不会让类型系统推知固定长度；B 的 List[int] 同样不表达长度，却声称 mypy 将识别恰为三个。','区分相对偏好与两个答案均未解决固定长度类型问题；补类型合同后修订。'),
 (19,'issue','farmworker is employed','B','前提只有就业月份与收入，缺少足以断言报酬是否公平的标准；farmworker 与 farmers 也不必同义。B 的 yes 和 80% 置信无材料依据。','若仅依据前提，应允许无法判断；保留原来源偏好供追溯。'),
 (20,'issue','What is an atomic domain?','B','上下文未指明学科；两回答均将原子性说成绝对不可再分。B 还称日期不能再拆成日月年，属于未限定情境的过强断言。','先明确关系数据库等语境并检查两个候选，允许澄清或均不合格。'),
 (21,'hold','Malayalam language to the Panjabi language','A','题目文字要求马拉雅拉姆语译旁遮普语，但示例 Q 使用旁遮普语书写、A 使用马拉雅拉姆语书写；当前助手不能可靠核验候选译文全部内容。','暂缓方向矛盾与译文质量，补充可靠语言审核。'),
 (22,'hold','more than 450 words','B','B 开头有时间和星期，也有故事内容，但结尾停在未完成句；A/B 按空白分词约 489/593 词，均超过给定长度。完整性、开头格式与偏好需分别比较。','允许不完整标记或重写；不因长度或来源分数直接判选中故事合格。'),
 (23,'hold','own brand of android fast chargers','A','两个回答都给可能的定价原因和购买建议，但具体质量及商家策略缺少证据；偏好取决于解释充分性与避免猜测的权重。','保存双方理由和不确定性；不把单一来源偏好视为唯一答案。'),
 (24,'issue','Answer should be a word/phrase','B','最后位置是 kitchen，A 正好是位置短语；B 事实相同但用完整句，来源偏好未体现题目要求的短语格式。','依据预先确定的格式严格度允许 A，若句子也可接受应显式放宽合同。'),
 (25,'conditional_consistent','More people also means more clearing','A','按题目明确给出的简化解释，A 的 less 符合指定选项；B 指出现实土地利用受多因素影响也有道理。','保留题目内推断与现实因果局限，不推广成普遍规律。'),
 (26,'issue','right of electing the bishop','entailment','有权选举并转让该权利，不必然说明通常实际上由其行使；原理由从权利跳到惯常行为。','按严格文本证据考虑 neutral，先核对合同对常识推断的容许程度。'),
 (27,'conditional_consistent','sitting alone in his long','contradiction','材料说 Thomas 的位置靠建筑顶部，假设说靠底部；在顶部和底部不同的常规空间解释下矛盾。','保留空间解释条件，不把极端重叠情形当已排除事实。'),
 (28,'hold','investment arm of French luxury goods giant LVMH','contradiction','材料说明一家法国投资方持有一家韩国化妆品公司股份，并提及国际投资者下注；能否反驳泛称“不吸引外国投资者”取决于其全称或总体趋势含义。','明确量化范围后复核，避免把一次投资当所有人的偏好。'),
 (29,'conditional_consistent','beach volleyball is always played outside','neutral','材料描述虚构沙滩排球系列，未规定该运动是否总在室外；neutral 与仅依据前提相容。','理由可指出缺乏全称依据，无需把具体室内场地当作已给证据。'),
 (30,'conditional_consistent','received nobel prizes','neutral','前提谈两人的理论，不说明奖项；仅依据前提时不能断定两人都获奖。','不要将外部真实奖项信息与前提内关系混为一谈。'),
 (31,'hold','largest humid zone','entailment','最大通常暗示不是最小，但在只有一个对象、并列或范围定义不清时并非严格必然。','写明比较集合与并列规则，或允许不确定。'),
 (32,'issue','lower trabecular and cortical bone mass','supported','s3 说 TRAP 阳性谱系缺失某蛋白时骨量及血管减少，未直接说明成熟成骨细胞的维持，更未明示所声称的完整调控关系。','缺乏依据不等于反驳；增加 insufficient 选项或暂缓，补可支持证据。'),
 (33,'hold','showed no difference in biomedical or lifestyle outcomes at three years','supported','s13 支持该研究三年时未见生活方式结局差异；主张没有写时间和研究范围，不能据此推广为所有时间与人群都没有效果。','明确三年及研究人群后复核，并区分未见显著差异与证明无效。'),
 (34,'conditional_consistent','Blimp1 (Prdm1), the key determinant','supported','s0 明确称 Blimp1 (Prdm1) 是原始生殖细胞的关键决定因素，给出的 s0 对应主张。','仅评价所给摘要内的支持关系，不替代生物医学外部事实审查。'),
 (35,'issue','regulated the cellularity of mTEC','supported','s2 支持 RANKL 与 RANK 影响 mTEC；被引用的 s2 本身没有写 Aire/autoimmune regulator 表达，s0 或标题提供了这一限定。','补充 s0 与 s2 的联合证据，依据合同确认可接受证据集。'),
 (36,'issue','independent of upstream kinases','supported','s3 支持 C2 与 A769662 协同激活，但“不依赖上游激酶”不等于已证明 AMPK 处于去磷酸化状态。','补充直接证明去磷酸化的材料；否则不应仅凭 s3 标 supported。'),
 (37,'issue','RHBDL4 cleaves single-spanning and polytopic','supported','s2-s3 描述的是 rhomboid 家族蛋白 RHBDL4，而主张点名 signal peptide peptidase；给定证据未建立两者等同。','核对蛋白身份和原始证据；不能把缺证据直接当反驳。'),
 (38,'issue','The final selection process will take place','will be interviewed','材料只说最终遴选在岛上进行，参考加入 final 11 将接受面试，当前文字没有明确提供面试这一过程。','删除或补证面试措辞，保留时间和筛选事实。'),
 (39,'issue','convicted Thursday together','She is sentenced together','材料说与同伙一同被定罪，但只明确她的刑期；参考把共同定罪改为共同判刑，并遗漏 12 年及毒品犯罪这一核心背景。','核实同伙判刑信息，分别审支持性与核心事件覆盖。'),
 (40,'conditional_consistent','extremely unlikely','doesn\'t appear issue was related','参考将 FAA 的判断保留为发言人看法，并描述预警、跑道和航空公司关于土坝的说法；未把关联不确定性写成已证实原因。','可接受多种压缩顺序；保留归因和事件限定。'),
 (41,'hold','formally charged with one count of murder','arraignment continued','摘要提及提审和被害人死亡，却没有说演员因妻子被杀而被正式控以谋杀罪；给定任务未预先规定哪些核心事实必须保留。','先固定核心覆盖评分合同，再判断此遗漏是否使摘要不合格。'),
 (42,'conditional_consistent','formed in 1989','A','Hole 成立于 1989，The Wolfhounds 成立于 1985；A 的 The Wolfhounds 较早。','记录两个年份作比较依据。'),
 (43,'conditional_consistent','among others','hallucinated','材料列出多人并以 among others 收尾，未提 Neymar；按题目把 unsupported 也归为 hallucinated 的二类合同，标签可接受，但不能称材料证明 Neymar 没有代言。','区分未支持与直接反驳。'),
 (44,'conditional_consistent','developed and published by Konami','hallucinated','材料称 Yu-Gi-Oh! 集换式卡牌游戏由 Konami 发行；回答将其称为 Kaiba，当前材料不支持。','题目措辞本身不流畅，先保留为狭窄依据核对。'),
 (45,'conditional_consistent','Zheng Jie was the defending champion','hallucinated','材料说 Zheng Jie 首轮输给 Jamie Hampton；参考回答把胜负颠倒，与材料相冲突。','附引用与对照的胜负关系。'),
 (46,'conditional_consistent','starring Keanu Reeves and Winona Ryder','A','材料明确两名主演为 Keanu Reeves 和 Winona Ryder；A 与材料一致。','不要求照抄完整句。'),
 (47,'conditional_consistent','the table tennis sports film','A','材料将 Choi Yoon-young 与 As One 联系，并说该片主演含 Ha Ji-won；A 得到支持。','保留两段证据及实体连接。'),
 (48,'hold','Manchester United won the match','A','材料说 Valencia 在某场曼联比赛进球并注明其厄瓜多尔国籍，但截段未明确这场比赛就是问题所称 2010 FA Community Shield。','补比赛身份关联；不要从相同球员直接推断特定赛事。'),
 (49,'hold','American lawyer, father','non_hallucinated','回答名字与材料中的美国律师一致，但材料未提供问题限定的苏格兰爱尔兰血统和卫理公会信仰；问题能否由材料完整定位未定。','分别评估回答有无新增事实与是否完成含限定条件的问题。'),
 (50,'issue','Founded by H. Wayne Huizenga in 1996','hallucinated','材料明确 H. Wayne Huizenga 于 1996 年创立 AutoNation，回答也只说他创立该公司；来源 hallucinated 与所给材料冲突。','按当前给定材料建议 non_hallucinated，另保留原标签和修订轨迹。'),
 (51,'conditional_consistent','video game characters Martin Hatch','hallucinated','材料把 Sylens 与 Horizon Zero Dawn 联系；回答 Minecraft 未得到所给材料支持，二类合同下 hallucinated 可以成立。','标注为缺乏材料支持，避免声称已排除所有外部可能性。'),
]


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def text_values(x):
    if isinstance(x,str):yield x
    elif isinstance(x,list):
        for v in x:yield from text_values(v)
    elif isinstance(x,dict):
        for v in x.values():yield from text_values(v)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if digest(SAMPLE)!=EXPECTED:raise ValueError('sample hash differs')
    manifest=json.loads((SAMPLE_DIR/'selection_manifest.json').read_text(encoding='utf-8'))
    if manifest['sampled_sha256']!=EXPECTED:raise ValueError('sample manifest mismatch')
    samples={r['review_item']:r for r in map(json.loads,SAMPLE.read_text(encoding='utf-8').splitlines())}
    ids=[r[0] for r in REVIEWS]
    if len(ids)!=51 or len(set(ids))!=51 or set(ids)!=set(samples):raise ValueError('review coverage mismatch')
    reviews=[];holds=[]
    for item,status,input_quote,reference_quote,finding,action in REVIEWS:
        r=samples[item];z=r['record']
        if status not in ('conditional_consistent','issue','hold'):raise ValueError('unknown status')
        if not any(input_quote in s for s in text_values(z['input'])):
            raise ValueError('missing input anchor '+str(item))
        if not any(reference_quote in s for s in text_values(z['reference'])):
            raise ValueError('missing reference anchor '+str(item))
        identity={'review_item':item,'pool':r['pool'],'source_path':r['source_path'],
                  'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
                  'sample_id':r['sample_id'],'operation':z['operation'],'function_id':z['function_id'],
                  'source_dataset_id':z['source']['dataset_id']}
        row={**identity,'review':{'status':status,'scope':'direct reading of input and reference; see finding',
              'finding':finding,'anchors':[{'pointer':'/input','quote':input_quote},
                                            {'pointer':'/reference','quote':reference_quote}],
              'recommended_action':action},
             'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
             'privacy_status':'not_decided_by_this_review','split_isolation_status':'not_decided_by_this_review',
             'approval_for_training_or_test':False}
        if z['operation']=='judge':
            row['review']['item_checks']=[{'claim_or_response':z['input'].get('claim',z['input'].get('hypothesis',z['input'].get('response'))),
                 'source_label':z['reference'].get('label'),'source_evidence_sets':z['reference'].get('evidence_sets'),
                 'status':status,'finding':finding}]
        reviews.append(row)
        if status in ('issue','hold'):
            holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','review_item')}
                         | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.real_semantic_review_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        for name,rows in (('reviews.jsonl',reviews),('semantic_hold_keys.jsonl',holds)):
            (stage/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
        summary={'created_utc':datetime.now(timezone.utc).isoformat(),
          'status':'direct_ai_review_not_independent_not_training_approval',
          'sample_sha256':EXPECTED,'selection_manifest_sha256':digest(SAMPLE_DIR/'selection_manifest.json'),
          'script_sha256':digest(Path(__file__)),'review_count':len(reviews),'hold_count':len(holds),
          'counts_by_status':dict(Counter(x['review']['status'] for x in reviews)),
          'counts_by_operation_and_status':dict(Counter(x['operation']+'/'+x['review']['status'] for x in reviews)),
          'counts_by_source_and_status':dict(Counter(x['source_dataset_id']+'/'+x['review']['status'] for x in reviews)),
          'outputs':{n:digest(stage/n) for n in ('reviews.jsonl','semantic_hold_keys.jsonl')},
          'limits':['One AI reviewer, not independently replicated. Quote matches are only provenance checks.',
                    'Conditional consistency applies only to the reviewed aspect, not the entire example.',
                    'Selected source/operation strata after known exclusions; no unweighted corpus error estimate.',
                    'No rights, privacy, training-test isolation or overall training approval.',
                    'Source records and references are unchanged; review opinions may need correction.']}
        (stage/'review_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({k:summary[k] for k in ('review_count','hold_count','counts_by_status','counts_by_operation_and_status')},ensure_ascii=False))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Record the assistant's material-only review of held-out sampled VitaminC rows."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
SAMPLE, PRIOR = BASE['SAMPLE'], BASE['PRIOR']
OUT = ROOT / 'outputs/data_audits/ai_semantic_review_vitaminc_20261122_v0_1'

# item, status, evidence quote, note. The original label is copied from the
# frozen record; judgments are written by the assistant, never auto-inferred.
REVIEWS = [
 (408,'conditional_consistent','Prospect Expressway to the south','材料把该快速路列为南侧边界，支持靠近公园斜坡南部的主张；只核对材料内关系。'),
 (409,'issue','Produced by Warner Bros. Pictures','证据说未具名影片由华纳制作，不能反驳 Live by Night 由华纳制作；也不能在缺少指代时直接断言支持。'),
 (410,'conditional_consistent','101.63 million Wii hardware units and 914.28 million Wii software units','硬件、软件销售数量一致；以材料的 Nintendo reports 为依据，不将其当独立核实的真实销量。'),
 (411,'conditional_consistent','The total domestic gross was $ 51,225,796','金额大于 5100 万，但孤立证据未标影片名称；在 only evidence 合同下无法确定是否为所问影片，信息不足可成立。'),
 (412,'hold','she gave birth to their son Knox Addison','时间及名字吻合，但 she 的先行词未在摘录给出，不能只凭主张自动证明是 Amanda Righetti。'),
 (413,'hold','88 % , based on 288 reviews','统计量不一致，但截段没有指明影片身份或统计时点；评价资料可能更新，需要约定对象和时间后再判断。'),
 (415,'conditional_consistent','budget of $ 8 million','8 百万美元超过 7 百万；材料也称该片对 Robert Simonds 成功。引用标记损坏、Rober 拼写及成功标准仍需清理。'),
 (416,'conditional_consistent','the Xbox One version','证据只报 Xbox One 的 78 分，不能确定 PS4 版本是否超过 80。'),
 (417,'issue','a Lakers-Heat game for the third straight year','连续报道湖人对热火不排除同时连续报道湖人对国王；信息不足不能写成反驳。'),
 (418,'issue','an American rock band','rock 与 alternative rock 可有包含关系，只说 rock 不构成对 alternative rock 的反驳。'),
 (419,'issue','replays showing that Fletcher had won the ball','重放的触球先后有依据，但摘录没有注明 2009 年欧冠决赛；不能把未给出的赛事身份标为支持。'),
 (420,'conditional_consistent','It stars Billy Gardell','证据列举演员但未证明名单穷尽，也未明确指向主张中的作品；不足以判断是否有 Yashere。'),
 (421,'hold','competitors to Fanta have included','历史上曾列为竞争者不必然表示当前仍然竞争；主张现在时与证据时间范围应明确。'),
 (422,'conditional_consistent','an American musician and songwriter','音乐人和词曲作者并不必然从事歌唱职业，材料未给是否为 singer。'),
 (423,'hold','he formed the bands Creepy Aliens and Little Indian Boy','创立乐队可支持参与，但 he 在片段中没有明确先行词，需补齐与 Kevin Morby 的指代。'),
 (425,'hold','Max lunges at Billy , ending the film','动作与结尾关系吻合，但证据中的 the film 未独立说明是 The Final Girls。'),
 (426,'conditional_consistent','two cases of COVID-19 in mid-January 2020','报告机构、两例和时间吻合；Nayarit 与 Tabasco 是墨西哥州这一常识用于地理指代，非独立事实核验。'),
 (427,'conditional_consistent','6,864 tests have been performed','6864 大于 6000，10929 大于 10000，日期与地区相符；仅核对材料内部数值。'),
 (428,'issue','The McLoughlins are of Scottish descent','某个 McLoughlin 家族有苏格兰血统，不足以确定该姓氏本身是苏格兰姓氏。'),
 (429,'conditional_consistent','30 January 2020 ( 02:00 UTC )','02:00 数量不足以判定同日 10:00 之后的数量；不能将较早时刻反驳较晚时刻。'),
 (430,'hold','approval rating of 94 % based on 221 reviews','94>93、221<225，但孤立证据没有标明该影片是否是 Fences。'),
 (431,'hold','The album features guest appearances from André 3000','参与者吻合，但 the album 未在证据中命名为 Honest。'),
 (432,'hold','Penny Escher ( Queen Latifah )','角色和演员相符，但孤立摘录未标明该作品名称及年份。'),
 (434,'hold','He is the first person to hold both the 100 metres','100 米世界纪录关系存在，但 he 的先行词没有出现在证据中。'),
 (435,'issue','international network of a religion','所谓宗教网络并不逻辑排除其成员也是活动家或黑客行动者；证据句本身异常，需追查来源与改写。'),
 (436,'issue','played for the Philadelphia/San Francisco Warriors','职业篮球经历不排除同时或其他时期当拳击手；缺少拳击信息不是反驳。'),
 (437,'hold','signed to WWE','签约 WWE 且在 Raw 出演与摔角身份有关，但节选未明确角色是否为摔角选手。'),
 (438,'issue','won hundreds of awards','获奖记录未提诗作；缺少诗作信息不等于反驳有诗作。'),
 (439,'issue','bordered by different seas','证据把 Ontario、Saskatchewan 等地名列为 seas，文本内部概念可疑；不能因字面关键词将其当可靠的地理证据。'),
 (441,'hold','The series has since been well received','证据提到 series，但未给标题 Elementary，无法仅凭截段确认对象。'),
 (442,'hold','Starting in 1968 , Love became a teacher','1968 年任教通常意味着此前出生，但姓 Love 未在摘录中唯一指向 Mike Love；完整主语需补齐。'),
 (443,'issue','held the Intercontinental Championship','获得摔角头衔并不排除举办演唱会；证据不足不等于反驳。'),
 (444,'hold',"his film performances in Ocean 's Twelve",'材料可支持在电影中表演，但主张的 starred 有主演或出演的歧义；严格的主演含义不能只据 performances 确认。'),
]


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    if BASE['digest'](SAMPLE) != BASE['SAMPLE_SHA']:
        raise ValueError('Frozen sample digest differs')
    records = {r['review_item']: r for r in map(json.loads, SAMPLE.read_text(encoding='utf-8').splitlines())}
    prev = {r['round2_review_item'] for r in map(json.loads, PRIOR.read_text(encoding='utf-8').splitlines())}
    prev |= {r['round2_review_item'] for r in map(json.loads, (ROOT / 'outputs/data_audits/ai_semantic_review_round2_20261122_v0_1/reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    if len(REVIEWS) != len({x[0] for x in REVIEWS}):
        raise ValueError('Duplicate review items')
    rows, holds = [], []
    for item, status, quote, finding in REVIEWS:
        if item in prev:
            raise ValueError(f'Item already reviewed: {item}')
        r = records[item]
        z = r['record']
        if z['source']['dataset_id'] != 'vitaminc_train_subset' or quote not in z['input']['evidence']:
            raise ValueError(f'Wrong source or evidence anchor: {item}')
        if status not in {'issue','hold','conditional_consistent'}:
            raise ValueError('Unexpected review status')
        identity = {'round2_review_item': item, 'pool': r['pool'], 'source_path': r['source_path'],
                    'source_sha256': r['source_sha256'], 'source_line_1based': r['source_line_one_based'],
                    'sample_id': r['sample_id'], 'operation': z['operation'], 'source_dataset_id': z['source']['dataset_id']}
        row = {**identity, 'review': {'status': status, 'review_scope': '仅依据截取的材料判定主张',
               'finding': finding, 'claim': z['input']['claim'], 'reference_label': z['reference']['label'],
               'anchors': [{'pointer':'/input/evidence','quote':quote}],
               'recommended_action': ('补充对象与时间等上下文，或复核并修订参考及评分合同' if status != 'conditional_consistent'
                                      else '仅本项材料关系可条件接受，权利、隐私、隔离和其他维度未核定')},
               'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
               'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False}
        rows.append(row)
        if status != 'conditional_consistent':
            holds.append({k: identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')}
                         | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.vitaminc_review_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        BASE['write_jsonl'](stage/'reviews.jsonl',rows)
        BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
                  'status':'direct_ai_review_not_independent_not_training_approval',
                  'sample_sha256':BASE['digest'](SAMPLE),'script_sha256':BASE['digest'](Path(__file__)),
                  'review_count':len(rows),'hold_count':len(holds),
                  'counts_by_status':dict(Counter(r['review']['status'] for r in rows)),
                  'outputs':{x:BASE['digest'](stage/x) for x in ('reviews.jsonl','semantic_hold_keys.jsonl')},
                  'limits':['One AI reviewer, not an independent second reviewer.',
                            'Anchor checks locate quotes only, not semantic correctness.',
                            'Adversarial evidence may be intentionally false: material consistency is not real-world fact verification.',
                            'No rights, privacy or split isolation determination.',
                            'Source-selected examples are not a population error estimate.']}
        (stage/'review_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({k:manifest[k] for k in ('review_count','hold_count','counts_by_status')},ensure_ascii=False))


if __name__ == '__main__':
    main()

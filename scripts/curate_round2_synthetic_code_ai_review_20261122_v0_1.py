#!/usr/bin/env python3
"""Record direct assistant reviews of sampled synthetic code-repair references.

Arithmetic below checks stated IO contracts; source code is never executed.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import runpy
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = runpy.run_path(str(ROOT / 'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT = ROOT / 'outputs/data_audits/ai_semantic_review_round2_synthetic_code_20261122_v0_1'

# item, status, manually identified formula, constants, source-code anchor, finding
DATA = [
 (116,'conditional_consistent','strip',('-838505',),"text.strip().lower() + '-838505'",'参考先去除首尾空白，再转小写并追加后缀；已有用例均为短英文字符串。'),
 (117,'conditional_consistent','floor',(1846,82),'((x + 1846) // 82) * 82','参考先加1846，再以82作整除向下取整；六个给定预期与该规则相符。'),
 (118,'hold','min',(453,-875),'min(x + 453, y + -875)','参考表达了指定的较小值；现有用例仅让右支较小，缺少左支与相等边界，需补齐验证。'),
 (119,'conditional_consistent','abs',(72,1553),'72 * abs(x) + 1553','参考使用绝对值后乘72并加1553；给定负数、零和正数用例符合规则。'),
 (120,'conditional_consistent','floor',(201,78),'((x + 201) // 78) * 78','参考先加201，再向下取78的倍数；六个预期符合该规则。'),
 (121,'conditional_consistent','clamp',(-2358,1517),'max(-2358, min(x, 1517))','参考把数限制在闭区间，已有用例包括端点、内部和区间外。'),
 (122,'conditional_consistent','linear',(10,377),'10 * x + 377','参考为10倍输入加377；检查的六个预期与规格一致。'),
 (123,'conditional_consistent','linear',(71,228),'71 * x + 228','参考为71倍输入加228；检查的六个预期与规格一致。'),
 (124,'hold','min',(-155,-619),'min(x + -155, y + -619)','参考表达了指定的较小值；现有用例只覆盖右支，缺少左支与相等边界。'),
 (125,'hold','min',(-353,443),'min(x + -353, y + 443)','参考表达了指定的较小值；现有用例只覆盖左支，缺少右支与相等边界。'),
 (126,'conditional_consistent','abs',(61,1417),'61 * abs(x) + 1417','参考为61倍绝对值加1417；检查的负数、零和正数预期符合规格。'),
 (128,'conditional_consistent','abs',(51,1748),'51 * abs(x) + 1748','参考为51倍绝对值加1748；检查的负数、零和正数预期符合规格。'),
 (129,'conditional_consistent','clamp',(-1605,2061),'max(-1605, min(x, 2061))','参考实现闭区间限制；用例包括两端点、内部及外部数值。'),
 (130,'conditional_consistent','strip',('-979022',),"text.strip().lower() + '-979022'",'参考先去除首尾空白，再转小写并追加后缀；已有用例为短英文字符串。'),
 (131,'conditional_consistent','threshold',(868,-1568),'x if x >= 868 else -1568','参考在等于868时返回 x，否则阈值以下返回-1568；用例包含阈值与相邻值。'),
 (133,'conditional_consistent','discount',(51,61),'(price * (100 - 51)) // 100 + 61','参考保留价格的49%，向下取整后加61；给定整数用例符合该解释。'),
 (134,'hold','min',(-872,-511),'min(x + -872, y + -511)','参考表达了指定的较小值；现有用例只覆盖左支，缺少右支与相等边界。'),
 (135,'conditional_consistent','discount',(59,1156),'(price * (100 - 59)) // 100 + 1156','参考保留价格的41%，向下取整后加1156；给定整数用例符合该解释。'),
 (136,'conditional_consistent','clamp',(-1627,144),'max(-1627, min(x, 144))','参考实现指定闭区间限制；已有端点、内部及外部数值。'),
 (137,'conditional_consistent','clamp',(-312,2186),'max(-312, min(x, 2186))','参考实现指定闭区间限制；已有端点、内部及外部数值。'),
 (138,'hold','min',(-572,586),'min(x + -572, y + 586)','参考表达了指定的较小值；现有用例只覆盖左支，缺少右支与相等边界。'),
 (139,'conditional_consistent','floor',(2091,34),'((x + 2091) // 34) * 34','参考先加2091，再向下取34的倍数；六个预期符合该规则。'),
 (140,'hold','min',(-241,-208),'min(x + -241, y + -208)','参考表达了指定的较小值；现有用例只覆盖左支，缺少右支与相等边界。'),
 (141,'conditional_consistent','threshold',(500,-4240),'x if x >= 500 else -4240','参考在等于500时返回 x，否则阈值以下返回-4240；用例包含阈值与相邻值。'),
 (142,'hold','min',(133,-640),'min(x + 133, y + -640)','参考表达了指定的较小值；现有用例只覆盖右支，缺少左支与相等边界。'),
]


def expected(kind, constants, args):
    if kind == 'strip': return args[0].strip().lower() + constants[0]
    if kind == 'floor': return ((args[0] + constants[0]) // constants[1]) * constants[1]
    if kind == 'min': return min(args[0] + constants[0], args[1] + constants[1])
    if kind == 'abs': return constants[0] * abs(args[0]) + constants[1]
    if kind == 'clamp': return max(constants[0], min(args[0], constants[1]))
    if kind == 'linear': return constants[0] * args[0] + constants[1]
    if kind == 'threshold': return args[0] if args[0] >= constants[0] else constants[1]
    if kind == 'discount': return (args[0] * (100 - constants[0])) // 100 + constants[1]
    raise ValueError(kind)


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    if BASE['digest'](BASE['SAMPLE']) != BASE['SAMPLE_SHA']: raise ValueError('sample hash mismatch')
    samples = {r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
    names=('random_master_round2_direct_review_20261121_v0_1','ai_semantic_review_round2_20261122_v0_1',
           'ai_semantic_review_vitaminc_20261122_v0_1','ai_semantic_review_code_20261122_v0_1',
           'ai_semantic_review_produce_20261122_v0_1','ai_semantic_review_squad_20261122_v0_1',
           'ai_semantic_review_choice_20261122_v0_1','ai_semantic_review_multilingual_choice_20261122_v0_1',
           'ai_semantic_review_round2_remaining_20261122_v0_1','ai_semantic_review_prior_mechanical_20261122_v0_1',
           'ai_semantic_review_prior_redaction_20261122_v0_1')
    prior={r['round2_review_item'] for n in names for r in map(json.loads,(ROOT/'outputs/data_audits'/n/'reviews.jsonl').read_text(encoding='utf-8').splitlines())}
    rows=[];holds=[]
    for item,status,kind,constants,anchor,finding in DATA:
        if item in prior or any(r['round2_review_item']==item for r in rows):raise ValueError(f'duplicate {item}')
        r=samples[item];z=r['record'];x=z['input'];ref=z['reference']
        assert z['function_id']=='executable_python_repair_synthetic' and anchor in ref['corrected_code'],item
        cases=x['public_tests']+ref['hidden_tests']
        assert all(expected(kind,constants,c['args'])==c['expected'] for c in cases),item
        if kind=='min':
            branches={('x' if c['args'][0]+constants[0] < c['args'][1]+constants[1] else 'y' if c['args'][0]+constants[0] > c['args'][1]+constants[1] else 'tie') for c in cases}
            assert not {'x','y'} <= branches and status=='hold',item
        identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],
                  'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
                  'sample_id':r['sample_id'],'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
        rows.append({**identity,'review':{'status':status,'review_scope':'规格、参考表达式和所给输入输出',
                    'finding':finding,'anchors':[{'pointer':'/input/specification','quote':x['specification']},
                                                 {'pointer':'/reference/corrected_code','quote':anchor}],
                    'checked_io_case_count':len(cases),
                    'task_limit':'合成数学或字符串函数；不代表真实项目修复。没有执行来源代码，边界和环境覆盖仍有限。'},
                    'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
                    'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False})
        if status!='conditional_consistent':
            holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.synthetic_code_ai_',dir=OUT.parent) as tmp:
        stage=Path(tmp);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
        m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
           'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
           'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(r['review']['status'] for r in rows)),
           'outputs':{p:BASE['digest'](stage/p) for p in ('reviews.jsonl','semantic_hold_keys.jsonl')},
           'limits':['One AI reviewer; no independent code review.', 'Source code not executed.',
                     'Synthetic short functions are not representative of real project repair.',
                     'Rights, privacy and split isolation remain unresolved.']}
        (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
    print(json.dumps({'reviews':len(rows),'holds':len(holds),'counts':m['counts_by_status']},ensure_ascii=False))


if __name__=='__main__':main()

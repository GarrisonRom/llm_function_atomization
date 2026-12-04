#!/usr/bin/env python3
"""Record AI review of sampled commit-description code changes, train side only."""
import ast
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import json,runpy,tempfile,types,xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
BASE=runpy.run_path(str(ROOT/'scripts/curate_ai_semantic_review_20261122_v0_1.py'))
OUT=ROOT/'outputs/data_audits/ai_semantic_review_code_20261122_v0_1'

# item, status, description anchor, reference code anchor, directly reviewed finding
DATA=[
 (229,'hold','support for channels','channel_urls=data.get','增加 channel_urls 看起来相关，但 spec 的具体结构、API 合同与保义行为未提供。'),
 (230,'conditional_consistent','more complex array','self.add(9, self.get_7() + self.get_10())','参考增加函数调用组成的数组测试，7、10、9+(7+10)=26 与期望一致；未运行 Thinglang。'),
 (231,'hold','RunSQL instead of RunPython','migrations.RunSQL(','SQL 文字保留并改成 RunSQL，但数据库、多库和事务行为未由现有样本验证。'),
 (232,'hold','Fix the migration','def create_openslides_groups','问题描述没有具体故障、Group 模型和数据库状态；无法确认新建逻辑或回滚安全。'),
 (233,'hold','match the package','python-dateutil==2.4','任务没有给 Cloud:Tools 的 dateutil 版本，无法仅据输入确定应为 2.4。'),
 (234,'hold','given a UID','ctx.mail_account.uid(','参考由 fetch 改为 uid fetch，方向相关；调用方的 message_set 约定及协议行为未提供。'),
 (235,'hold','Python 2.4','%(filename)s:%(lineno)d','参考改日志字段，但是否解决 2.4 的实际兼容问题缺少环境和运行证据。'),
 (236,'hold','public fields','"budget_approve"','参考额外排除 budget_approve，但任务和 Event 模型没有说明应开放哪些字段。'),
 (237,'hold','command to list vaults','commands = load_commands()','参考增加动态命令加载和调度，但相关命令实现与 vault 响应均未给出，无法核对目标行为。'),
 (239,'conditional_consistent','test for queue_search_JSON','def test_queue_search_JSON','参考新增针对 /queue/search.json 的解析断言；路由项目和视图未提供，未执行该测试。'),
 (240,'hold','when series plugin is missing','class EstimatesReleasedSeries(object)','参考新增 ImportError 到 DependencyError 的处理，也移除了 SeriesDatabase 继承；缺少上下文判断继承行为是否必须保留。'),
 (241,'hold','Call a spade a spade','\'.collectedstatic\'','提交说明不指明具体修改；仅凭输入无法推断应将 assets 改为 .collectedstatic。'),
 (242,'conditional_consistent','Python 2.6 and 3.3',"python_requires='>=2.7",'参考删除 2.6、3.3 分类并限制版本；3.0—3.2 也被排除，完整兼容策略和安装行为未验证。'),
 (244,'conditional_consistent','Remove 0.0','if self.amt == 0:','静态代码在数量等于 0 时只返回名称，其他数量沿用旧格式；未运行 Django 环境。'),
 (245,'hold','more data to the api',"'setup_tasks'",'说明未指定新增字段；模型、序列化依赖与接口合同缺失，无法确认这些字段可用或全部符合要求。'),
 (246,'conditional_consistent','before kwargs','self.links = []','三个默认容器先初始化，再应用 kwargs；能避免相应传入值被后续默认赋值覆盖，未执行项目。'),
 (247,'issue','response time for messages','if prompt.party == sms.party:','sms 是 ElementTree 元素，没有 party 属性：非空短信列表首次循环即抛 AttributeError；即便改成 newSMS，倒序先遇到刚加入的自身也立即 break，无法计算时差。'),
 (248,'hold','description and bump version',"__version__ = '0.2.3'",'版本从 0.2.2 提高且新增描述；项目功能与期望发布版本未给出，不能确认该描述准确或版本号唯一。'),
]


def syntax(code):
 try:ast.parse(code);return {'parsed_by_current_python':True,'scope':'syntax_only_not_execution'}
 except SyntaxError as e:return {'parsed_by_current_python':False,'scope':'syntax_only_not_execution','error':str(e)}


def main():
 if OUT.exists():raise FileExistsError(OUT)
 if BASE['digest'](BASE['SAMPLE'])!=BASE['SAMPLE_SHA']:raise ValueError('sample hash mismatch')
 samples={r['review_item']:r for r in map(json.loads,BASE['SAMPLE'].read_text(encoding='utf-8').splitlines())}
 previous={r['round2_review_item'] for p in (BASE['PRIOR'],ROOT/'outputs/data_audits/ai_semantic_review_round2_20261122_v0_1/reviews.jsonl',ROOT/'outputs/data_audits/ai_semantic_review_vitaminc_20261122_v0_1/reviews.jsonl') for r in map(json.loads,p.read_text(encoding='utf-8').splitlines())}
 if len(DATA)!=len({r[0] for r in DATA}):raise ValueError('duplicate item')
 rows=[]; holds=[]
 for item,status,desc,code_quote,finding in DATA:
  r=samples[item]; z=r['record']
  if item in previous or z['function_id']!='code_edit_from_commit_description':raise ValueError(f'wrong/previous sample {item}')
  if desc not in z['input']['commit_description'] or code_quote not in z['reference']['edited_code']:raise ValueError(f'missing anchor {item}')
  if status not in {'issue','hold','conditional_consistent'}:raise ValueError('bad status')
  identity={'round2_review_item':item,'pool':r['pool'],'source_path':r['source_path'],
            'source_sha256':r['source_sha256'],'source_line_1based':r['source_line_one_based'],
            'sample_id':r['sample_id'],'operation':z['operation'],'source_dataset_id':z['source']['dataset_id']}
  row={**identity,'review':{'status':status,'review_scope':'提交说明、静态差异与可验证条件',
       'finding':finding,'anchors':[{'pointer':'/input/commit_description','quote':desc},
                                     {'pointer':'/reference/edited_code','quote':code_quote}],
       'syntax_check':syntax(z['reference']['edited_code']),
       'recommended_action':'补全仓库与行为规格并设置安全、可执行的独立验证；不直接将原参考作为唯一正确实现'},
       'reviewer':'current_assistant_single_ai_reviewer','rights_status':'not_decided_by_this_review',
       'split_isolation_status':'not_decided_by_this_review','approval_for_training_or_test':False}
  rows.append(row)
  if status!='conditional_consistent':holds.append({k:identity[k] for k in ('source_path','source_sha256','source_line_1based','sample_id','round2_review_item')} | {'reason':finding,'review_status':status,'action':'hold_pending_resolution'})

 # Independent of any repository code: a minimal standard-library object
 # reproduces the attribute issue and the appended-self loop order in item 247.
 element=ET.fromstring('<sms date="2000" type="1" body="hello"/>')
 msg=types.SimpleNamespace(party=element.attrib['type'])
 try:
  result=(msg.party==element.party)
  example={'attribute_comparison_result':result}
 except AttributeError as e:
  example={'attribute_error':type(e).__name__,'message':str(e)}
 example.update({'appended_element_is_first_in_reversed_list':next(reversed([msg])) is msg,
                 'xml_date_type':type(element.attrib['date']).__name__,
                 'scope':'minimal standard-library reproduction; sampled repository code is not executed'})
 OUT.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='.code_review_',dir=OUT.parent) as d:
  stage=Path(d);BASE['write_jsonl'](stage/'reviews.jsonl',rows);BASE['write_jsonl'](stage/'semantic_hold_keys.jsonl',holds)
  (stage/'item_247_minimal_counterexample.json').write_text(json.dumps(example,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'direct_ai_review_not_independent_not_training_approval',
     'sample_sha256':BASE['digest'](BASE['SAMPLE']),'script_sha256':BASE['digest'](Path(__file__)),
     'review_count':len(rows),'hold_count':len(holds),'counts_by_status':dict(Counter(x['review']['status'] for x in rows)),
     'syntax_parse_true':sum(x['review']['syntax_check']['parsed_by_current_python'] for x in rows),
     'outputs':{x:BASE['digest'](stage/x) for x in ('reviews.jsonl','semantic_hold_keys.jsonl','item_247_minimal_counterexample.json')},
     'limits':['One AI reviewer; no independent second reviewer.',
               'Only current-Python parsing; syntax success does not verify functionality or old-version compatibility.',
               'The repository code was not executed; the item 247 reproduction only uses standard-library objects.',
               'Context, rights, privacy and train-test isolation remain unresolved.']}
  (stage/'review_manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');stage.rename(OUT)
 print(json.dumps({'review_count':len(rows),'hold_count':len(holds),'counts_by_status':m['counts_by_status'],'syntax_parse_true':m['syntax_parse_true'],'example':example},ensure_ascii=False))

if __name__=='__main__':main()

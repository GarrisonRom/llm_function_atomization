#!/usr/bin/env python3
"""Record two issue-only calibration observations; no patches/tests accessed."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json
ROOT=Path('/root/autodl-tmp/llm_function_atomization')
SRC=ROOT/'data/processed/natural_function_holdout/swe_change_review_v0.1_quarantine/issues_unreviewed.jsonl.gz'
IDX=ROOT/'outputs/data_audits/swe_change_review_partition_20261120_v0_1/calibration_empty_index.jsonl.gz'
DEST=ROOT/'outputs/data_audits/swe_change_calibration_assistant_review_20261120_v0_1'
REVIEWS=[
('swe_verified:030cfd7f2a70:287','mwaskom__seaborn-3069',
 [('problem_statement','so.Nominal'),('problem_statement','A grid is not shown'),
  ('problem_statement','If on the y axis, the axis is inverted')],
 '真实绘图接口修改：期望 nominal scale 接近既有分类轴的边界、网格及 y 轴方向行为；问题本身对用户强制网格的优先级提出疑问。修改范围、原代码、可接受行为和回归测试需查看对应 base commit 后确认。'),
('swe_verified:030cfd7f2a70:288','mwaskom__seaborn-3187',
 [('problem_statement','legends describing large numbers'),('problem_statement','without their multiplicative offset value'),
  ('problem_statement',"mpl.rcParams['axes.formatter.useoffset']")],
 '真实图例格式问题：大数图例遗漏乘法量级信息，问题给出示例并提示格式化器配置可能相关；复现需要依赖与输入数据，问题作者也未测试所列配置。修复和受保护行为不能只凭文字断言。'),
]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:
   if l.strip():yield json.loads(l)
def main():
 if DEST.exists():raise FileExistsError('destination exists')
 allowed={r['sample_id'] for r in read(IDX)};ids={x[0] for x in REVIEWS}
 if ids!=allowed:raise ValueError('unexpected calibration set')
 source={r['sample_id']:r for r in read(SRC) if r['sample_id'] in ids}
 records=[]
 for sid,upstream,anchors,note in REVIEWS:
  row=source[sid]
  if row['source_id']!=upstream:raise ValueError('upstream id mismatch')
  for f,q in anchors:
   if q not in row[f]:raise ValueError('literal quote missing '+sid)
  records.append({'sample_id':sid,'source_id':upstream,'reviewer':'codex_assistant_single_pass',
   'review_status':'task_fit_observation_only_independent_human_pending',
   'task_fit_candidate':'real_repository_change','original_state':'base_commit_recorded_code_not_retrieved',
   'reference_patch_review':'not_done','test_execution':'not_done',
   'literal_anchors':[{'field':f,'quote':q} for f,q in anchors],'observation':note})
 DEST.mkdir(parents=True,exist_ok=False)
 p=DEST/'reviews.jsonl'
 with p.open('x',encoding='utf8') as f:
  for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 m={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'single_assistant_issue_only_human_pending',
  'records':len(records),'calibration_index_sha256':sha(IDX),'requests_sha256':sha(SRC),
  'script_sha256':sha(Path(__file__)),'reviews_sha256':sha(p),
  'limitations':['Both cases share one repository and are calibration only.',
    'No gold patch, code state, repository license at base commit, or tests inspected.',
    'No independent human review and no population-quality estimate.']}
 with (DEST/'manifest.json').open('x',encoding='utf8') as f:json.dump(m,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
 print('SAVED',len(records),flush=True)
if __name__=='__main__':main()

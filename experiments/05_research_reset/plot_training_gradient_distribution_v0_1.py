#!/usr/bin/env python3
"""Plot logged during-training gradient diagnostics and mixed-batch SFT norms.

Cosines describe an auxiliary eval-mode span-gradient diagnostic computed during
alignment training. They are not saved gradient vectors and cannot form a t-SNE.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/figures/training_gradient_distribution_v0_1'
SOURCE=BASE/'source'
META=ROOT/'outputs/figures/function_data_distribution_v0_1/extraction/metadata.jsonl'
AUDIT=ROOT/'outputs/experiments/research_reset_v0_1/function_gradient_weighting_v0_2/audits/training_dynamics_v0_1.json'
OPS=('produce','judge','choose','change')
LABELS={'produce':'Produce 生成','judge':'Judge 核对','choose':'Choose 选择','change':'Change 修改'}
COLORS={'produce':'#0072B2','judge':'#D55E00','choose':'#009E73','change':'#A34889'}

# Importing the helper also sets a global style; import before selecting CJK font.
_helper=Path.home()/'.codex/skills/pubfig/scripts'
if (_helper/'pubfig_utils.py').exists():
    sys.path.insert(0,str(_helper))
    from pubfig_utils import save_figure as _native_save
else:
    _native_save=None


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def save(fig,name,out):
    if _native_save is not None:return _native_save(fig,name,out,dpi=300)
    paths=[]
    for ext in ('pdf','png','svg'):
        path=out/f'{name}.{ext}'
        fig.savefig(path,dpi=300 if ext=='png' else None,bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def style():
    font_manager.findfont(font_manager.FontProperties(family='Microsoft YaHei'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei'],
        'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'figure.titlesize':17,'legend.fontsize':8,'axes.unicode_minus':False,'pdf.fonttype':42,
        'svg.fonttype':'none','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})


def alignment_figure(groups,missing,out):
    fig,axes=plt.subplots(2,2,figsize=(13.8,8.6),sharex=True)
    fig.subplots_adjust(left=.085,right=.96,top=.80,bottom=.18,hspace=.54,wspace=.22)
    fig.suptitle('训练中记录的四功能梯度相似度',x=.085,y=.97,ha='left',fontweight='bold')
    fig.text(.085,.91,'候选回答片段梯度与同功能参考梯度的余弦 · Q+V LoRA · 方向加权训练组',color='#555555')
    fig.text(.085,.875,'每次记录是一次样本访问；每轮直方图分别按有效记录数归一化',color='#555555',fontsize=9)
    bins=np.linspace(-1,1,41)
    for i,(op,ax) in enumerate(zip(OPS,axes.flat,strict=True)):
        per_epoch=[np.asarray(groups[(op,epoch)],dtype=np.float64) for epoch in (1,2)]
        if any(a.size==0 or np.any(~np.isfinite(a)) or np.any(np.abs(a)>1.00001) for a in per_epoch):
            raise ValueError('invalid logged cosine')
        first,second=per_epoch
        ax.hist(first,bins=bins,weights=np.full(first.size,100/first.size),histtype='stepfilled',
                color=COLORS[op],alpha=.22,edgecolor=COLORS[op],linewidth=1.1)
        ax.hist(first,bins=bins,weights=np.full(first.size,100/first.size),histtype='step',
                color=COLORS[op],linewidth=1.6,label=f'第 1 轮  n={first.size:,}  中位数={np.median(first):.3f}')
        ax.hist(second,bins=bins,weights=np.full(second.size,100/second.size),histtype='step',
                color=COLORS[op],linewidth=2,linestyle='--',label=f'第 2 轮  n={second.size:,}  中位数={np.median(second):.3f}')
        ax.axvline(0,color='#666666',linewidth=.8,linestyle=':')
        ax.set_title(f'{chr(65+i)}  {LABELS[op]}',loc='left',fontweight='bold',pad=8)
        ax.set_xlim(-1,1);ax.set_xticks([-1,-.5,0,.5,1]);ax.set_xlabel('与同功能参考方向的梯度余弦')
        ax.set_ylabel('每个区间的有效记录占比（%）');ax.grid(axis='y',color='#e2e6e9',linewidth=.6)
        ax.set_axisbelow(True);ax.legend(loc='upper left',frameon=True,framealpha=.92,edgecolor='#dddddd')
        if op=='change':
            ax.text(.98,.58,f'缺失梯度记录：{missing[(op,1)]+missing[(op,2)]}',transform=ax.transAxes,
                    ha='right',va='top',fontsize=8,color='#555555')
    fig.text(.085,.10,'参考样本和模型状态随训练变化；同一训练样本可能在两轮中重复出现。',fontsize=9,color='#555555')
    fig.text(.085,.06,'测量时暂时关闭 dropout；候选片段为自动标记，未覆盖所有样本。此图不是梯度向量 t-SNE。',fontsize=9,color='#555555')
    return save(fig,'fig01_logged_span_gradient_cosines',out)


def running_median(values,window=32):
    return np.asarray([np.median(values[max(0,i-window+1):i+1]) for i in range(len(values))])


def norm_figure(logs,out):
    fig,axes=plt.subplots(2,1,figsize=(13.8,7.8),sharex=True)
    fig.subplots_adjust(left=.085,right=.965,top=.81,bottom=.19,hspace=.44)
    fig.suptitle('真实训练中混合批次的梯度范数',x=.085,y=.965,ha='left',fontweight='bold')
    fig.text(.085,.905,'Q+V LoRA · 每次优化器更新前、裁剪前的完整批次梯度范数',color='#555555')
    for ax,(name,label,color) in zip(axes,(('ordinary','A  普通 SFT','#0072B2'),('alignment','B  方向加权 SFT','#A34889')),strict=True):
        rows=logs[name];x=np.array([r['step'] for r in rows]);y=np.array([r['preclip_grad_norm'] for r in rows])
        if len(rows)!=1008 or np.any(y<=0) or not np.isfinite(y).all():raise ValueError('bad training norm')
        ax.scatter(x,y,s=5,color=color,alpha=.27,rasterized=True,label='每步记录')
        ax.plot(x,running_median(y),color=color,linewidth=1.8,label='最近 32 步中位数')
        ax.axhline(1,color='#666666',linestyle='--',linewidth=1,label='裁剪阈值 1.0')
        ax.axvline(504,color='#888888',linestyle=':',linewidth=1)
        ax.text(.995,.98,f'超过阈值 {int(np.sum(y>1))} / {len(y)} 步',transform=ax.transAxes,
                ha='right',va='top',fontsize=8,color='#444444')
        ax.set_yscale('log');ax.set_title(label,loc='left',fontweight='bold',pad=5)
        ax.set_ylabel('裁剪前梯度范数\n（对数坐标）');ax.grid(axis='y',color='#e2e6e9',linewidth=.6)
        ax.legend(loc='lower left',ncol=3,frameon=True,framealpha=.9,edgecolor='#dddddd')
    axes[-1].set_xlabel('优化器更新步数（虚线为两轮训练分界）')
    fig.text(.085,.105,'每步梯度来自同一批混合功能样本；该日志没有保存四种功能各自的完整梯度向量。',fontsize=9,color='#555555')
    fig.text(.085,.06,'两组训练的参数轨迹会分叉，曲线差异不能单独归因于加权策略。',fontsize=9,color='#555555')
    return save(fig,'fig02_logged_batch_gradient_norms',out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    dest=Path(args.output)
    if not dest.is_absolute():dest=ROOT/dest
    partial=dest.with_name(dest.name+'.partial')
    if dest.exists() or partial.exists():raise FileExistsError(dest)
    audit=json.loads(AUDIT.read_text(encoding='utf8'))
    if sha(SOURCE/'alignment_train_log.jsonl')!=audit['conditions']['alignment']['training_log_sha256']:
        raise ValueError('alignment training log does not match prior audit')
    if sha(SOURCE/'alignment_result.json')!=audit['conditions']['alignment']['training_result_sha256']:
        raise ValueError('alignment result does not match prior audit')
    results={name:json.loads((SOURCE/f'{name}_result.json').read_text(encoding='utf8')) for name in ('ordinary','alignment')}
    logs={name:read_jsonl(SOURCE/f'{name}_train_log.jsonl') for name in results}
    for name in results:
        if (results[name]['status']!='complete' or results[name]['seed']!=20261117 or
            results[name]['data_sha256']!=audit['source_sha256']):raise ValueError('bad training provenance')
        if [r['step'] for r in logs[name]]!=list(range(1,1009)):raise ValueError('missing or reordered training step')
    metadata=read_jsonl(META);index={r['sample_id']:r for r in metadata}
    if len(index)!=4096:raise ValueError('bad original sample metadata')
    groups=collections.defaultdict(list);missing=collections.Counter();subtasks=collections.Counter()
    unique=collections.defaultdict(set)
    for row in logs['alignment']:
        epoch=row['epoch']
        if epoch not in (1,2):raise ValueError('unexpected training epoch')
        for item in row['weights']:
            op=item['operation'];info=index[item['sample_id']]
            if op not in OPS or info['operation']!=op:raise ValueError('sample operation mismatch')
            unique[op].add(item['sample_id']);subtasks[(op,info['task_kind'])]+=1
            cosine=item['cosine']
            if cosine is None:
                if item['valid_gradient']:raise ValueError('missing cosine marked valid')
                missing[(op,epoch)]+=1
            else:
                if not item['valid_gradient'] or not math.isfinite(cosine):raise ValueError('invalid cosine')
                groups[(op,epoch)].append(float(cosine))
    for op in OPS:
        previous=audit['conditions']['alignment']['groups'][op]
        values=groups[(op,1)]+groups[(op,2)]
        if (len(values)!=previous['cosines']['count'] or
            not math.isclose(statistics.median(values),previous['cosines']['median'],abs_tol=1e-12) or
            sum(missing[(op,e)] for e in (1,2))!=previous['missing_gradient_visits']):
            raise ValueError('training-log totals disagree with prior audit: '+op)
    partial.mkdir(parents=True);style()
    files=alignment_figure(groups,missing,partial)+norm_figure(logs,partial)
    description={op:{'unique_recorded_sample_ids':len(unique[op]),
        'epochs':{str(e):{'valid_visits':len(groups[(op,e)]),'missing_visits':missing[(op,e)],
            'median_cosine':statistics.median(groups[(op,e)]),'mean_cosine':statistics.mean(groups[(op,e)]),
            'negative_visits':sum(x<0 for x in groups[(op,e)])} for e in (1,2)}} for op in OPS}
    report={'status':'complete','training_seed':20261117,'training_data_sha256':audit['source_sha256'],
        'source_sha256':{p.name:sha(p) for p in sorted(SOURCE.iterdir()) if p.is_file()},
        'original_metadata_sha256':sha(META),'script_sha256':sha(Path(__file__)),
        'cosine_by_operation':description,
        'subtask_recorded_visits':{op+'/'+task:n for (op,task),n in sorted(subtasks.items())},
        'batch_norms':{name:{'steps':len(rows),'median_preclip_norm':statistics.median(r['preclip_grad_norm'] for r in rows),
            'steps_above_1':sum(r['preclip_grad_norm']>1 for r in rows)} for name,rows in logs.items()},
        'figure_files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in files},
        'limitations':['Cosines are eval-mode auxiliary span-gradient diagnostics computed during alignment training, not ordinary SFT full-response gradient vectors.',
            'Per-step reference samples and model state change; visits are repeated and correlated.',
            'Within-step singleton operation groups are absent; missing focus or zero gradients are excluded.',
            'The log records scalar cosine and batch norm, not the original per-sample gradient vectors; no gradient t-SNE can be reconstructed.',
            'Batch norms are mixed-operation SFT gradients before clipping, not per-operation gradients.',
            'Span roles are heuristic and unreviewed; operation, subtask, language, source and output format are confounded.']}
    (partial/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(partial,dest)
    print('TRAINING_GRADIENT_PLOTS_COMPLETE',dest,flush=True)


if __name__=='__main__':main()

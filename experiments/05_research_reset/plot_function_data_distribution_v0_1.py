#!/usr/bin/env python3
"""Render reproducible Chinese figures for the four-operation training view."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

# The helper applies its own global style when imported. Import it before our
# Chinese style is selected so that it cannot reset the font at save time.
_helper = Path.home()/'.codex/skills/pubfig/scripts'
if (_helper/'pubfig_utils.py').exists():
    sys.path.insert(0, str(_helper))
    from pubfig_utils import save_figure as _native_save
else:
    _native_save = None

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/figures/function_data_distribution_v0_1'
PROJECTION=BASE/'projection'
OPS=('produce','judge','choose','change')
LABELS={'produce':'Produce 生成','judge':'Judge 核对','choose':'Choose 选择','change':'Change 修改'}
COLORS={'produce':'#0072B2','judge':'#D55E00','choose':'#009E73','change':'#A34889'}
MARKERS={'produce':'o','judge':'s','choose':'^','change':'D'}
LINES={'produce':'-','judge':'--','choose':'-.','change':(0,(1.3,1.2))}
TASKS=(
    ('produce','number','生成 · 数值问题','#0072B2'),
    ('produce','span','生成 · 原文抽取','#56B4E9'),
    ('judge','anli_label_only','核对 · ANLI 标签','#D55E00'),
    ('judge','scifact_judge','核对 · SciFact 证据','#C48500'),
    ('judge','table_judge','核对 · 合成表格','#E69F00'),
    ('choose','mcq','选择 · 选择题','#007B62'),
    ('choose','table_choice','选择 · 合成表格','#65B89A'),
    ('change','python','修改 · Python 修复','#A34889'),
    ('change','redact','修改 · 文本遮盖','#6A4C93'),
)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def style():
    family='Microsoft YaHei'
    font_manager.findfont(font_manager.FontProperties(family=family),fallback_to_default=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':[family],
        'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'legend.fontsize':9,'figure.titlesize':17,'axes.unicode_minus':False,'axes.linewidth':0.8,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
        'axes.spines.top':False,'axes.spines.right':False})


def save_figure(fig,name,out):
    if _native_save is not None:
        return _native_save(fig,name,out,dpi=300)
    paths=[]
    for suffix in ('.pdf','.png','.svg'):
        path=out/(name+suffix)
        fig.savefig(path,dpi=300 if suffix=='.png' else None,bbox_inches='tight')
        paths.append(path)
    plt.close(fig)
    return paths


def scatter_figure(rows,out):
    fig,axes=plt.subplots(1,2,figsize=(14.4,6.2))
    fig.subplots_adjust(left=.045,right=.84,top=.85,bottom=.19,wspace=.12)
    fig.suptitle('四种功能训练样本：输入文本表示分布',x=.045,y=.965,ha='left',fontweight='bold')
    fig.text(.045,.905,'同一批 4,096 条样本 · 冻结 Qwen3 输入表示 → PCA 50 维 → t-SNE',
             color='#555555',fontsize=10)
    ax=axes[0]
    for op in OPS:
        s=[r for r in rows if r['operation']==op]
        ax.scatter([r['tsne_x'] for r in s],[r['tsne_y'] for r in s],s=13,alpha=.60,
                   c=COLORS[op],marker=MARKERS[op],linewidths=0,label=f'{LABELS[op]}  n={len(s):,}')
    ax.set_title('A  按功能着色',loc='left',fontweight='bold',pad=10)
    ax.legend(loc='lower left',frameon=True,framealpha=.92,facecolor='white',edgecolor='#dddddd',markerscale=1.5)
    ax=axes[1]
    handles=[]
    for op,task,label,color in TASKS:
        s=[r for r in rows if r['operation']==op and r['task_kind']==task]
        if not s:raise ValueError('missing task group '+op+'/'+task)
        ax.scatter([r['tsne_x'] for r in s],[r['tsne_y'] for r in s],s=13,alpha=.65,
                   c=color,marker=MARKERS[op],linewidths=0)
        handles.append(Line2D([],[],color=color,marker=MARKERS[op],linestyle='',markersize=6,
                              label=f'{label}  {len(s):,}'))
    ax.set_title('B  相同坐标，按子任务着色',loc='left',fontweight='bold',pad=10)
    ax.legend(handles=handles,loc='center left',bbox_to_anchor=(1.01,.52),frameon=False,
              labelspacing=1.0,handletextpad=.5,borderaxespad=0)
    for ax in axes:
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_facecolor('#f8f9fa')
        ax.set_xlabel('t-SNE 1（无单位）',color='#666666',labelpad=8)
        ax.set_ylabel('t-SNE 2（无单位）',color='#666666',labelpad=8)
    fig.text(.045,.075,'每点是一条训练记录；输入含任务提示。簇可能反映任务模板、来源、语种或长度，不能直接解释为功能能力。',
             fontsize=9,color='#555555')
    fig.text(.045,.035,'仅训练视图；横纵坐标和簇间距离不具备直接的数值解释。',fontsize=9,color='#555555')
    return save_figure(fig,'fig01_function_tsne',out)


def ecdf(ax,rows,field,title,xlabel):
    for op in OPS:
        arr=np.sort(np.array([r[field] for r in rows if r['operation']==op],dtype=np.float64))
        if arr.size!=1024 or np.any(arr<=0):raise ValueError('invalid token length values')
        y=np.arange(1,len(arr)+1,dtype=np.float64)/len(arr)*100
        ax.step(arr,y,where='post',color=COLORS[op],linewidth=2.0,linestyle=LINES[op],
                label=f'{LABELS[op]} · 中位数 {np.median(arr):g}')
    ax.set_xscale('log');ax.set_ylim(0,101)
    ax.set_title(title,loc='left',fontweight='bold',pad=10)
    ax.set_xlabel(xlabel);ax.set_ylabel('不超过该长度的样本比例（%）')
    ax.set_yticks([0,25,50,75,100]);ax.grid(axis='y',color='#e2e6e9',linewidth=.7)
    ticks = [50, 100, 200, 400, 800] if field == 'input_tokens' else [2, 5, 10, 20, 50, 100, 200]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc='lower right',fontsize=8,frameon=True,framealpha=.9,edgecolor='#dddddd')


def composition_figure(rows,summary,out):
    fig,axes=plt.subplots(2,2,figsize=(14.4,9.6))
    fig.subplots_adjust(left=.095,right=.965,top=.84,bottom=.15,hspace=.50,wspace=.29)
    fig.suptitle('四功能数据量、语种与文本长度',x=.095,y=.96,ha='left',fontweight='bold')
    fig.text(.095,.91,'候选训练库与最近的 4,096 条训练视图分开统计；长度以相同 tokenizer 测量',color='#555555')
    ax=axes[0,0]
    candidate=summary['candidate_train_counts'];actual={op:sum(r['operation']==op for r in rows) for op in OPS}
    totals=[sum(candidate.values()),sum(actual.values())]
    counts=[candidate,actual]
    left=np.zeros(2,dtype=float)
    for op in OPS:
        sizes=np.array([source[op]/total*100 for source,total in zip(counts,totals,strict=True)])
        bars=ax.barh([0,1],sizes,left=left,height=.5,color=COLORS[op],label=LABELS[op])
        for j,(start,width) in enumerate(zip(left,sizes,strict=True)):
            if width>=8:ax.text(start+width/2,j,f'{width:.1f}%',ha='center',va='center',color='white',fontsize=9,fontweight='bold')
        left+=sizes
    ax.set_yticks([0,1],[f'候选训练库\n{totals[0]:,} 条',f'实际训练视图\n{totals[1]:,} 条'])
    ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('各功能记录占比（%）')
    ax.set_title('A  样本数量比例',loc='left',fontweight='bold',pad=10)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.50),ncol=2,frameon=False,fontsize=8)
    ax.grid(axis='x',color='#e6e6e6',linewidth=.6);ax.set_axisbelow(True)
    ax=axes[0,1]
    for index,op in enumerate(OPS):
        group=[r for r in rows if r['operation']==op]
        en=sum(r['language']=='en' for r in group)/len(group)*100
        ax.barh(index,en,height=.6,color=COLORS[op])
        ax.barh(index,100-en,left=en,height=.6,color=COLORS[op],alpha=.25,hatch='///',edgecolor='white')
        ax.text(max(en/2,8),index,f'英语 {en:.1f}%',ha='center',va='center',color='white',fontweight='bold',fontsize=9)
        if en<98:ax.text(en+(100-en)/2,index,f'{100-en:.1f}%',ha='center',va='center',fontsize=9)
    ax.set_yticks(range(4),[LABELS[op] for op in OPS]);ax.invert_yaxis()
    ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100]);ax.set_xlabel('训练视图中各语种标签占比（%）')
    ax.set_title('B  英语与其他语种标签',loc='left',fontweight='bold',pad=10)
    ax.text(1.0,-.35,'浅色斜线：非英语标签',transform=ax.transAxes,ha='right',fontsize=9,color='#555555')
    ax.grid(axis='x',color='#e6e6e6',linewidth=.6);ax.set_axisbelow(True)
    ecdf(axes[1,0],rows,'input_tokens','C  输入文本长度','输入长度（token，对数坐标）')
    ecdf(axes[1,1],rows,'target_tokens_with_eos','D  参考输出长度','参考输出长度（token，含结束符；对数坐标）')
    fig.text(.095,.065,'C、D 为真实数据的经验累积分布：例如 50% 水平线对应中位数；未假设数据服从正态分布。',fontsize=9,color='#555555')
    fig.text(.095,.03,'语种取自样本元数据，可能描述材料语言；任务指令仍可能为英文。候选库仅使用已保存的训练计数。',fontsize=9,color='#555555')
    return save_figure(fig,'fig02_training_composition_lengths',out)


def output_histograms(rows,out):
    fig,axes=plt.subplots(2,2,figsize=(13.8,8.3),sharey=True)
    fig.subplots_adjust(left=.075,right=.97,top=.84,bottom=.16,hspace=.54,wspace=.20)
    fig.suptitle('四功能参考输出长度分布',x=.075,y=.965,ha='left',fontweight='bold')
    fig.text(.075,.915,'4,096 条训练记录 · 每类各 1,024 条 · 同一 tokenizer · 输出长度包含结束符',color='#555555')
    edges=np.array([2,4,8,16,32,64,128,256])
    bin_labels=['2–3','4–7','8–15','16–31','32–63','64–127','128–255']
    for index,(ax,op) in enumerate(zip(axes.flat,OPS,strict=True)):
        values=np.array([r['target_tokens_with_eos'] for r in rows if r['operation']==op])
        counts,_=np.histogram(values,bins=edges)
        if counts.sum()!=len(values) or len(values)!=1024:
            raise ValueError('output length outside histogram bounds')
        percentages=counts/len(values)*100
        bars=ax.bar(np.arange(len(counts)),percentages,color=COLORS[op],width=.78)
        for bar,percentage in zip(bars,percentages,strict=True):
            if percentage>=2:
                ax.text(bar.get_x()+bar.get_width()/2,percentage+1.1,f'{percentage:.1f}%',
                        ha='center',va='bottom',fontsize=8)
        ax.set_title(f'{chr(65+index)}  {LABELS[op]}   ·   中位数 {np.median(values):g}',
                     loc='left',fontweight='bold',pad=10)
        ax.set_xticks(np.arange(len(counts)),bin_labels,fontsize=8)
        ax.set_ylim(0,60);ax.set_yticks([0,20,40,60]);ax.tick_params(axis='y',labelleft=True)
        ax.grid(axis='y',color='#e2e6e9',linewidth=.7)
        ax.set_axisbelow(True);ax.set_ylabel('该长度区间的样本比例（%）');ax.set_xlabel('参考输出长度（token）')
    fig.text(.075,.065,'各柱为样本实际比例；横轴区间逐级变宽，适合比较短输出和长输出的分布，未拟合正态分布。',
             fontsize=9,color='#555555')
    fig.text(.075,.03,'此图仅描述本次训练视图；参考输出的格式差异与子任务构成会影响长度。',fontsize=9,color='#555555')
    return save_figure(fig,'fig03_output_length_histograms',out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    dest=Path(args.output)
    if not dest.is_absolute():dest=ROOT/dest
    partial=dest.with_name(dest.name+'.partial')
    if dest.exists() or partial.exists():raise FileExistsError(dest)
    summary=json.loads((PROJECTION/'summary.json').read_text(encoding='utf8'))
    if summary['status']!='complete' or sha(PROJECTION/'points.jsonl')!=summary['points_sha256']:
        raise ValueError('projection artifact checksum mismatch')
    with (PROJECTION/'points.jsonl').open(encoding='utf8') as f:rows=[json.loads(line) for line in f]
    if len(rows)!=4096 or any(sum(row['operation']==op for row in rows)!=1024 for op in OPS):
        raise ValueError('unexpected plotted sample counts')
    if set((r['operation'],r['task_kind']) for r in rows)!={(op,task) for op,task,_,_ in TASKS}:
        raise ValueError('task list differs from plotted data')
    if sum(summary['candidate_train_counts'].values())!=summary['candidate_train_total']:
        raise ValueError('candidate count mismatch')
    style();partial.mkdir(parents=True)
    files=scatter_figure(rows,partial)+composition_figure(rows,summary,partial)+output_histograms(rows,partial)
    report={'status':'complete','figure_files':{path.name:{'bytes':path.stat().st_size,'sha256':sha(path)} for path in files},
            'projection_summary_sha256':sha(PROJECTION/'summary.json'),'points_sha256':sha(PROJECTION/'points.jsonl'),
            'script_sha256':sha(Path(__file__)),'matplotlib':matplotlib.__version__,'font':'Microsoft YaHei',
            'png_dpi':300,'n':len(rows),'notes':['Chinese exploratory report; no journal style assumed.',
                'No final-test samples included. Source texts are not reproduced.',
                'Axes are t-SNE coordinates and do not measure functional ability.']}
    (partial/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if dest.exists():raise FileExistsError(dest)
    os.replace(partial,dest)
    print('DISTRIBUTION_FIGURES_COMPLETE',dest,flush=True)


if __name__=='__main__':main()

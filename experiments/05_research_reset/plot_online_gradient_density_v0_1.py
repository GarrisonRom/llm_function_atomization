#!/usr/bin/env python3
"""Plot 2D densities of actual online SFT gradient sketches and span examples."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
deps=ROOT/'tmp/function_distribution_local_deps_v0_1'
if deps.exists():sys.path.insert(0,str(deps))
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter
import sklearn
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

SOURCE=ROOT/'outputs/experiments/research_reset_v0_1/online_gradient_tsne_v0_1'
OPS=('produce','judge','choose','change')
LABELS={'produce':'Produce 生成','judge':'Judge 核对','choose':'Choose 选择','change':'Change 修改'}
COLORS={'produce':'#0072B2','judge':'#D55E00','choose':'#009E73','change':'#A34889'}
ROLE_LABELS={'task_instruction':'任务指令','table':'表格材料','statements':'待核对陈述',
    'specification':'功能规格','original_code':'原始代码','public_examples':'公开样例',
    'chat_control':'对话控制符','boundary':'边界 token','unknown_instruction':'未解析输入',
    'item_id':'条目编号','conclusion_label':'结论标签','evidence_locator':'证据位置',
    'evidence_value':'证据值','reason_text_candidate':'理由文本','output_format':'输出格式',
    'ambiguous':'跨角色边界','unknown':'未知角色','eos':'结束符',
    'modified_candidate':'候选修改','preserved_candidate':'候选保留',
    'answer_candidate':'答案','selection_candidate':'选择结果','decision_reason_candidate':'理由码',
    'abstention_candidate':'弃答'}
_helper=Path.home()/'.codex/skills/pubfig/scripts'
if (_helper/'pubfig_utils.py').exists():
    sys.path.insert(0,str(_helper))
    from pubfig_utils import save_figure as _native_save
else:_native_save=None


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with path.open(encoding='utf8') as f:return [json.loads(line) for line in f if line.strip()]


def style():
    font_manager.findfont(font_manager.FontProperties(family='Microsoft YaHei'),fallback_to_default=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei'],
        'font.size':10,'axes.titlesize':12,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'figure.titlesize':17,'legend.fontsize':8,'axes.unicode_minus':False,'pdf.fonttype':42,
        'svg.fonttype':'none','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})


def save(fig,name,out):
    if _native_save is not None:return _native_save(fig,name,out,dpi=300)
    paths=[]
    for ext in ('pdf','png','svg'):
        path=out/f'{name}.{ext}'
        fig.savefig(path,dpi=300 if ext=='png' else None,bbox_inches='tight');paths.append(path)
    plt.close(fig);return paths


def densities(points,rows,bins=64,sigma=1.6):
    extent_min=np.min(points,axis=0);extent_max=np.max(points,axis=0)
    width=np.max(extent_max-extent_min)
    if width<=0:raise ValueError('degenerate PCA projection')
    center=(extent_min+extent_max)/2;half=width*.62
    xedges=np.linspace(center[0]-half,center[0]+half,bins+1)
    yedges=np.linspace(center[1]-half,center[1]+half,bins+1)
    dx=xedges[1]-xedges[0];dy=yedges[1]-yedges[0];result={}
    for op in OPS:
        xy=points[[r['operation']==op for r in rows]]
        h,_,_=np.histogram2d(xy[:,0],xy[:,1],bins=(xedges,yedges))
        if int(h.sum())!=len(xy):raise ValueError('outside common density grid')
        smooth=gaussian_filter(h,sigma=sigma,mode='constant')
        result[op]=smooth/smooth.sum()/(dx*dy)
    return result,xedges,yedges


def density_figure(points,rows,pca,out):
    maps,xedges,yedges=densities(points,rows)
    vmax=max(float(x.max()) for x in maps.values())
    fig,axes=plt.subplots(2,2,figsize=(12.8,10.0),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.87,top=.82,bottom=.16,hspace=.28,wspace=.18)
    fig.suptitle('四种功能的训练梯度方向：二维相对密度',x=.095,y=.965,ha='left',fontweight='bold')
    fig.text(.095,.91,'新采集的 SFT 训练 · 每类 256 条样本 · 梯度在裁剪与 AdamW 处理前记录',color='#555555')
    fig.text(.095,.875,f'固定压缩映射 → 单位化 → 共同 PCA；前两维解释 {100*sum(pca.explained_variance_ratio_):.1f}% 的方向差异',
             color='#555555',fontsize=9)
    extent=[xedges[0],xedges[-1],yedges[0],yedges[-1]]
    for i,(op,ax) in enumerate(zip(OPS,axes.flat,strict=True)):
        img=ax.imshow(maps[op].T,origin='lower',extent=extent,aspect='equal',cmap='viridis',
                      interpolation='bilinear',norm=Normalize(vmin=0,vmax=vmax))
        xy=points[[r['operation']==op for r in rows]]
        ax.scatter(xy[:,0],xy[:,1],s=4,c='white',alpha=.18,linewidths=0,rasterized=True)
        ax.set_title(f'{chr(65+i)}  {LABELS[op]}   n={len(xy)}',loc='left',fontweight='bold',pad=8)
        ax.set_xlabel('PCA 1（无单位）');ax.set_ylabel('PCA 2（无单位）')
    color=fig.add_axes([.895,.30,.018,.39]);bar=fig.colorbar(img,cax=color)
    bar.set_label('投影后的相对密度',rotation=270,labelpad=16)
    fig.text(.095,.09,'每幅图在共同坐标与共同平滑尺度下估计，面积积分各为 1；白点对应样本。',fontsize=9,color='#555555')
    fig.text(.095,.055,'这表示投影后的梯度分布，不是原始数据的真实概率；模型状态在训练中变化，模板与功能仍有混杂。',
             fontsize=9,color='#555555')
    files=save(fig,'fig03_online_gradient_density',out)
    np.savez_compressed(out/'density_arrays.npz',xedges=xedges,yedges=yedges,
                        **{op:maps[op] for op in OPS})
    return files,{'bins':64,'gaussian_sigma_bins':1.6,'common_extent':[float(v) for v in extent],
                  'global_density_vmax':vmax,'integrals':{op:float(v.sum()*(xedges[1]-xedges[0])*(yedges[1]-yedges[0]))
                  for op,v in maps.items()}}


def choose_example(op,task,samples,role_rows,input_rows):
    by_sample=collections.defaultdict(list)
    for r in role_rows:by_sample[r['sample_index']].append(r)
    inputs={r['sample_index']:r for r in input_rows}
    required={'judge':{'conclusion_label','evidence_locator','evidence_value','reason_text_candidate'},
              'change':{'modified_candidate','preserved_candidate'}}[op]
    candidates=[]
    for sample in samples:
        if sample['operation']!=op or sample['task_kind']!=task:continue
        idx=sample['sample_index'];roles={r['output_role'] for r in by_sample[idx]}
        if required.issubset(roles) and idx in inputs and inputs[idx]['parsed_expected_markers']:
            candidates.append((abs(idx-512),idx))
    if not candidates:raise ValueError('no illustrative sample with roles '+op+'/'+task)
    _,idx=min(candidates)
    return samples[idx],by_sample[idx],inputs[idx]


def span_figure(samples,role_rows,input_rows,run_summary,out):
    examples=[choose_example('judge','table_judge',samples,role_rows,input_rows),
              choose_example('change','python',samples,role_rows,input_rows)]
    fig,axes=plt.subplots(2,2,figsize=(14.4,9.1))
    fig.subplots_adjust(left=.17,right=.965,top=.79,bottom=.17,hspace=.66,wspace=.50)
    fig.suptitle('把一次训练样本拆成输入与输出片段',x=.085,y=.965,ha='left',fontweight='bold')
    fig.text(.085,.91,'示例来自实际训练反向传播；按角色分组，每个角色可包含不连续的多个 token 片段',color='#555555')
    fig.text(.085,.875,'输入看嵌入梯度敏感度，输出看参数梯度贡献；两个量的单位和含义不同',color='#555555',fontsize=9)
    examples_meta=[]
    for r,(sample,spans,inputs) in enumerate(examples):
        op=sample['operation'];color=COLORS[op]
        input_roles=sorted(inputs['input_regions'],key=lambda q:q['mean_token_embedding_gradient_norm'])
        ax=axes[r,0];labels=[ROLE_LABELS.get(x['role'],x['role'])+f"  (n={x['token_count']})" for x in input_roles]
        values=np.array([x['mean_token_embedding_gradient_norm'] for x in input_roles])
        ax.barh(range(len(values)),values,color=color,alpha=.75)
        ax.set_yticks(range(len(values)),labels,fontsize=8);ax.set_xlabel('平均输入 token 嵌入梯度范数')
        ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,2),useMathText=True)
        ax.set_title(('A' if r==0 else 'C')+f'  {LABELS[op]} · 输入区域',loc='left',fontweight='bold')
        ax.grid(axis='x',color='#e2e6e9',linewidth=.6);ax.set_axisbelow(True)
        spans=sorted(spans,key=lambda q:q['parameter_gradient_norm'])
        ax=axes[r,1];labels=[ROLE_LABELS.get(x['output_role'],x['output_role'])+f"  (n={x['target_token_count']})" for x in spans]
        values=np.array([x['parameter_gradient_norm']/sample['full_gradient_norm'] for x in spans])
        ax.barh(range(len(values)),values,color=color,alpha=.75)
        ax.set_yticks(range(len(values)),labels,fontsize=8);ax.set_xlabel('该角色梯度范数 ÷ 完整样本梯度范数')
        ax.set_title(('B' if r==0 else 'D')+f'  {LABELS[op]} · 输出角色',loc='left',fontweight='bold')
        ax.grid(axis='x',color='#e2e6e9',linewidth=.6);ax.set_axisbelow(True)
        examples_meta.append({'sample_index':sample['sample_index'],'sample_id':sample['sample_id'],
                              'operation':op,'task_kind':sample['task_kind'],
                              'step_before_update':sample['step_before_update']})
    fig.text(.085,.10,'输入区域和输出角色均为自动候选标注；输入梯度范数是局部敏感度，不证明模型依赖该区域。',fontsize=9,color='#555555')
    median_error=100*run_summary['structured_spans']['role_gradient_sum_vs_full_relative_l2_median']
    fig.text(.085,.065,f'角色梯度理论上可相加为完整梯度；本次数值相对误差中位数 {median_error:.2f}%。范数比值不必加和为 1。',
             fontsize=9,color='#555555')
    return save(fig,'fig04_structured_span_examples',out),examples_meta


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    dest=Path(args.output)
    if not dest.is_absolute():dest=ROOT/dest
    partial=dest.with_name(dest.name+'.partial')
    if dest.exists() or partial.exists():raise FileExistsError(dest)
    summary=json.loads((SOURCE/'summary.json').read_text(encoding='utf8'))
    if summary['status']!='complete' or summary['samples']!=1024:raise ValueError('incomplete online run')
    required=('samples.jsonl','training_steps.jsonl','sketch_validation.jsonl','gradient_countsketch_float32.npy',
              'output_role_gradient_countsketch_float32.npy','output_role_spans.jsonl',
              'input_region_sensitivity.jsonl','span_decomposition.jsonl')
    for name in required:
        if sha(SOURCE/name)!=summary['file_sha256'][name]:raise ValueError('source checksum mismatch '+name)
    samples=read_jsonl(SOURCE/'samples.jsonl');roles=read_jsonl(SOURCE/'output_role_spans.jsonl')
    inputs=read_jsonl(SOURCE/'input_region_sensitivity.jsonl')
    matrix=np.load(SOURCE/'gradient_countsketch_float32.npy',allow_pickle=False)
    span_matrix=np.load(SOURCE/'output_role_gradient_countsketch_float32.npy',allow_pickle=False)
    if ([r['sample_index'] for r in samples]!=list(range(1024)) or matrix.shape!=(1024,1024) or
        span_matrix.shape!=(len(roles),1024) or len(inputs)!=summary['structured_spans']['sample_count']):
        raise ValueError('invalid online sample or span arrays')
    counts=collections.Counter(r['operation'] for r in samples)
    if any(counts[op]!=256 for op in OPS):raise ValueError('unbalanced operations')
    norms=np.linalg.norm(matrix,axis=1)
    if not np.isfinite(matrix).all() or np.any(norms<=0):raise ValueError('invalid gradient sketch')
    with threadpool_limits(limits=4):
        pca=PCA(n_components=2,svd_solver='randomized',iterated_power=6,random_state=20261118)
        points=pca.fit_transform(matrix/norms[:,None])
    partial.mkdir(parents=True);style()
    files,density=density_figure(points,samples,pca,partial)
    more,examples=span_figure(samples,roles,inputs,summary,partial);files+=more
    with (partial/'gradient_points.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for row,pt in zip(samples,points,strict=True):
            f.write(json.dumps({'sample_index':row['sample_index'],'sample_id':row['sample_id'],
                'operation':row['operation'],'task_kind':row['task_kind'],'step_before_update':row['step_before_update'],
                'pca1':float(pt[0]),'pca2':float(pt[1])},ensure_ascii=False)+'\n')
    np.savez_compressed(partial/'gradient_pca_basis.npz',components=pca.components_,mean=pca.mean_)
    report={'status':'complete','run_summary_sha256':sha(SOURCE/'summary.json'),'script_sha256':sha(Path(__file__)),
        'n_samples':len(samples),'counts':dict(counts),'span_samples':len(inputs),'output_role_records':len(roles),
        'pca':{'fit_input':'L2-normalized CountSketch of each full response gradient','components':2,
            'solver':'randomized','seed':20261118,'explained_variance_ratio':pca.explained_variance_ratio_.tolist()},
        'density':density,'sketch_validation':summary['anchor_cosine_validation'],
        'span_decomposition_validation':summary['structured_spans'],'span_illustrative_examples':examples,
        'figure_files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in files},
        'artifacts_sha256':{name:sha(partial/name) for name in ('density_arrays.npz','gradient_points.jsonl','gradient_pca_basis.npz')},
        'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'scikit_learn':sklearn.__version__,
                    'matplotlib':matplotlib.__version__},
        'limitations':['Plot is a smoothed empirical density after two-dimensional projection of approximate sample-gradient directions; not true P(X).',
            'Each sample gradient was actually used in a new single-seed SFT run; model state changes at every optimization step.',
            'SFT uses a shared Q/V LoRA and gradients are pre-clipping and pre-AdamW.',
            'Operations remain confounded with data sources, task templates, languages, answer formats and lengths.',
            'Input segment norms are local embedding sensitivity rather than parameter-gradient contributions or causal importance.',
            'Output roles are automatically derived, unreviewed, can be ambiguous and may not exist in short answers.',
            'Selected span examples are illustrations, not representative estimates; final independent test not used.']}
    (partial/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    os.replace(partial,dest)
    print('ONLINE_GRADIENT_DENSITY_COMPLETE',dest,flush=True)


if __name__=='__main__':main()

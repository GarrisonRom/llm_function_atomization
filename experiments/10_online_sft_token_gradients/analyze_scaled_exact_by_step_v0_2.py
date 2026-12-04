#!/usr/bin/env python3
"""Fit and score all overlapping windows in full LoRA space at each SFT step.

The saved vectors are sums of *recorded online token gradients*. Labels guide
within-function clustering; no training gradients or loss terms are changed.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/training/overlapping_span_analysis_scaled_v0_2.json'


def write_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    os.replace(tmp, path)


def normalized(vec, threshold):
    norm = torch.linalg.vector_norm(vec)
    if not bool(torch.isfinite(norm)) or float(norm) <= threshold:
        raise ValueError('degenerate or nonfinite direction')
    return vec / norm


def overlap(a, b):
    return max(0, min(a['end'], b['end']) - max(a['start'], b['start']))


def load_gradient(entry, size):
    meta = entry['meta']
    raw = np.load(ROOT / entry['gradient_file'], mmap_mode='r', allow_pickle=False)
    if raw.shape != (meta['target_tokens'], size) or raw.dtype != np.float32:
        raise ValueError('token gradient file shape or dtype differs from metadata')
    g = torch.from_numpy(np.array(raw[:-1], dtype=np.float32, copy=True)).to('cuda')
    if not bool(torch.isfinite(g).all()):
        raise ValueError('nonfinite token gradient')
    return g


def window_norms(g, starts, ends, threshold):
    # A global 2-D prefix can subtract large unrelated token terms from an
    # extremely small window norm. Sum only the local Gram block in float64.
    gd = g.to(dtype=torch.float64)
    gram = (gd @ gd.T).cpu().numpy()
    del gd
    gram = (gram + gram.T) * 0.5
    norms = np.empty(len(starts), dtype=np.float64)
    fallback = 0
    for i,(start,end) in enumerate(zip(starts,ends)):
        block = gram[start:end,start:end]
        squared = float(np.sum(block, dtype=np.float64))
        magnitude = float(np.sum(np.abs(block), dtype=np.float64))
        if magnitude == 0:
            norms[i] = 0.0
        elif squared <= magnitude * 1e-7:
            # Strong cancellation within this window: sum its vectors directly.
            norms[i] = float(torch.linalg.vector_norm(g[start:end].sum(dim=0, dtype=torch.float64)))
            fallback += 1
        else:
            norms[i] = np.sqrt(squared)
    if fallback:
        print('WINDOW_NORM_DIRECT_FALLBACK', fallback, '/', len(starts), flush=True)
    errors = []
    for i in [0, len(starts)//2, len(starts)-1]:
        direct = float(torch.linalg.vector_norm(g[starts[i]:ends[i]].sum(dim=0, dtype=torch.float64)))
        if direct > threshold:
            error = abs(direct - norms[i]) / direct
            errors.append(error)
            if error > 0.001:
                raise ValueError('Gram and direct window norm disagree: ' + str(error))
    return norms, errors


def contribution(g, starts, ends, norms, valid, select=None):
    """Sum unit window vectors; every sample contributes total weight <= 1."""
    use = valid if select is None else valid & select
    if not use.any():
        return None
    weights = 1.0 / (int(valid.sum()) * norms[use])
    coeff = np.zeros(g.shape[0], dtype=np.float64)
    for start,end,weight in zip(starts[use],ends[use],weights):
        coeff[start:end] += weight
    coeff = torch.as_tensor(coeff, dtype=torch.float64, device='cuda')
    # Full saved coordinates; float64 accumulation, float32 stored cores.
    return (g.to(dtype=torch.float64).T @ coeff).float()


def score(g, starts, ends, norms, valid, centers):
    dot = (g.to(dtype=torch.float64) @ centers.to(dtype=torch.float64).T).cpu().numpy()
    out = np.zeros((len(starts), centers.shape[0]), dtype=np.float64)
    for i in np.flatnonzero(valid):
        out[i] = np.sum(dot[starts[i]:ends[i]], axis=0, dtype=np.float64) / norms[i]
    return out


def main():
    cfg = json.loads(CONFIG.read_text(encoding='utf8'))
    out = ROOT / cfg['output_directory']
    capture = ROOT / cfg['capture_directory']
    dest = out / 'exact_by_step_v0_2'
    if dest.exists():
        raise FileExistsError('refusing to overwrite original-space analysis')
    index_summary = json.loads((out / 'index_summary.json').read_text(encoding='utf8'))
    if index_summary.get('status') != 'indexed':
        raise ValueError('incomplete index')
    if (cfg['min_span_tokens'], cfg['max_span_tokens'], cfg['max_selected_overlap']) != (5, 15, 2):
        raise ValueError('unexpected window contract')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 15.5 * 1024**3:
        raise RuntimeError('insufficient free GPU memory')
    torch.cuda.set_per_process_memory_fraction(0.45)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(2)
    dest.mkdir()
    status = dest / 'status.json'
    write_json(status, {'status':'running', 'phase':'loading'})
    try:
        coordinates = json.loads((capture / 'parameter_coordinates.json').read_text(encoding='utf8'))
        size = coordinates['selected_count']
        if size != coordinates['total_trainable_count']:
            raise ValueError('capture does not include every trainable LoRA coordinate')
        records = []
        sequences = {}
        with gzip.open(out / 'span_index.jsonl.gz', 'rt', encoding='utf8') as stream:
            for line in stream:
                rec = json.loads(line)
                if rec['index'] != len(records) or not 5 <= rec['length'] <= 15 or rec['end']-rec['start'] != rec['length']:
                    raise ValueError('invalid or incomplete span index')
                records.append(rec)
                sid = rec['sample_id']
                if sid not in sequences:
                    meta = json.loads((ROOT / rec['metadata_file']).read_text(encoding='utf8'))
                    if (meta['sample_id'] != sid or meta['step'] != rec['step'] or
                            meta['operation'] != rec['operation'] or meta['analysis_partition'] != rec['analysis_partition']):
                        raise ValueError('index and sequence metadata differ')
                    sequences[sid] = {'meta':meta, 'gradient_file':rec['gradient_file'], 'records':[]}
                sequences[sid]['records'].append(rec)
        if len(records) != index_summary['span_count'] or len(sequences) != index_summary['sequences']:
            raise ValueError('index counts disagree')
        by_step = defaultdict(list)
        for sid, entry in sequences.items():
            entry['sample_id'] = sid
            entry['starts'] = np.array([r['start'] for r in entry['records']], dtype=np.int32)
            entry['ends'] = np.array([r['end'] for r in entry['records']], dtype=np.int32)
            entry['indices'] = np.array([r['index'] for r in entry['records']], dtype=np.int64)
            by_step[entry['meta']['step']].append(entry)
        if len(by_step) != 8 or len(sequences) != 256:
            raise ValueError('unexpected scaled-run step or sample count')
        operations = cfg['operations']
        tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg['model_directory'], local_files_only=True)
        norm_values = np.zeros(len(records), dtype=np.float64)
        norm_checks = []
        result_steps, representatives = [], []
        layer_rows, position_rows, sample_rows = [], [], []
        layer_blocks = defaultdict(list)
        for block in coordinates['coordinates']:
            match = re.search(r'\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)\.lora_([AB])\.', block['name'])
            if not match:
                raise ValueError('unexpected parameter name')
            layer_blocks[int(match.group(1))].append(block)

        for step in sorted(by_step):
            entries = sorted(by_step[step], key=lambda e:e['sample_id'])
            counts = Counter((e['meta']['operation'], e['meta']['analysis_partition']) for e in entries)
            if any(counts[(op, part)] != count for op in operations for part, count in [('discovery', 6), ('holdout', 2)]):
                raise ValueError('invalid same-step discovery/holdout balance')
            if len({e['meta']['pair_id'] for e in entries}) != len(entries):
                raise ValueError('repeated group within step')
            write_json(status, {'status':'running','phase':'norms_and_seeds','step':step})
            print('EXACT_STEP_START',step,'sequences',len(entries),flush=True)
            prototypes = defaultdict(list)
            for entry in entries:
                g = load_gradient(entry, size)
                norms, errors = window_norms(g, entry['starts'], entry['ends'], cfg['min_direction_norm'])
                entry['norms'] = norms
                entry['valid'] = norms > cfg['min_direction_norm']
                if not entry['valid'].any():
                    raise ValueError('sample has no nonzero windows')
                norm_values[entry['indices']] = norms
                norm_checks.extend(errors)
                if entry['meta']['analysis_partition'] == 'discovery':
                    v = contribution(g,entry['starts'],entry['ends'],norms,entry['valid'])
                    prototypes[entry['meta']['operation']].append(normalized(v,cfg['min_direction_norm']))
                del g

            centers = {}
            for op in operations:
                proto = torch.stack(prototypes[op])
                similarities = proto @ proto.T
                similarities.fill_diagonal_(float('inf'))
                first = int(torch.argmin(similarities).item())
                i, j = divmod(first, proto.shape[0])
                centers[op] = torch.stack([proto[i],proto[j]])
            del prototypes

            assignments = {}
            converged = False
            cluster_support = {}
            for iteration in range(1, 21):
                sums = {op:torch.zeros_like(centers[op]) for op in operations}
                support = {op:[set() for _ in range(centers[op].shape[0])] for op in operations}
                current, changed = {}, 0
                for entry in entries:
                    meta = entry['meta']
                    if meta['analysis_partition'] != 'discovery':
                        continue
                    op = meta['operation']
                    g = load_gradient(entry, size)
                    cos = score(g,entry['starts'],entry['ends'],entry['norms'],entry['valid'],centers[op])
                    assign = np.argmax(cos, axis=1).astype(np.int8)
                    assign[~entry['valid']] = -1
                    old = assignments.get(entry['sample_id'])
                    changed += len(assign) if old is None else int(np.count_nonzero(assign != old))
                    current[entry['sample_id']] = assign
                    for k in range(centers[op].shape[0]):
                        mask = assign == k
                        part = contribution(g,entry['starts'],entry['ends'],entry['norms'],entry['valid'],mask)
                        if part is not None:
                            sums[op][k].add_(part)
                            support[op][k].add(meta['pair_id'])
                    del g
                dropped = False
                for op in operations:
                    keep = [k for k, groups in enumerate(support[op]) if len(groups) >= 2]
                    if not keep:
                        raise ValueError('no multi-sample core for ' + op)
                    if len(keep) != len(support[op]):
                        dropped = True
                    centers[op] = torch.stack([normalized(sums[op][k],cfg['min_direction_norm']) for k in keep])
                    cluster_support[op] = [len(support[op][k]) for k in keep]
                print('EXACT_CLUSTER',step,iteration,'changed',changed,'dropped',dropped,flush=True)
                write_json(status, {'status':'running','phase':'clustering','step':step,'iteration':iteration,'changed':changed})
                if dropped:
                    assignments = {}
                else:
                    assignments = current
                    if changed == 0:
                        converged = True
                        break

            center_list, center_desc = [], []
            for op in operations:
                for k in range(centers[op].shape[0]):
                    center_desc.append({'operation':op,'cluster':k,'distinct_discovery_groups':cluster_support[op][k]})
                    center_list.append(centers[op][k])
            all_centers = torch.stack(center_list)
            np.save(dest / f'centers_step_{step:04d}.npy', all_centers.cpu().numpy())
            core_cos = (all_centers @ all_centers.T).cpu().numpy()
            center_by_op = {op:[i for i,c in enumerate(center_desc) if c['operation']==op] for op in operations}
            all_random = torch.empty((len(entries),8,size),dtype=torch.float32,device='cuda')
            random_valid = np.zeros(len(entries),dtype=bool)
            rep_vectors, step_reps, sample_stats = [], [], []
            scores_path = dest / f'scores_step_{step:04d}.jsonl.gz'
            with gzip.open(str(scores_path)+'.partial','wt',encoding='utf8',newline='\n') as out_scores:
                for sample_number,entry in enumerate(entries):
                    meta = entry['meta']
                    g = load_gradient(entry,size)
                    sim = score(g,entry['starts'],entry['ends'],entry['norms'],entry['valid'],all_centers)
                    class_sim = np.column_stack([np.max(sim[:,center_by_op[op]],axis=1) for op in operations])
                    op_index = operations.index(meta['operation'])
                    own = class_sim[:,op_index]
                    rivals = class_sim.copy()
                    rivals[:,op_index] = -np.inf
                    other = np.max(rivals,axis=1)
                    margin = own-other
                    predicted = np.argmax(class_sim,axis=1)
                    ranked = sorted((i for i in range(len(entry['records'])) if entry['valid'][i] and margin[i]>0),
                                    key=lambda i:(-float(margin[i]),-float(own[i]),int(entry['indices'][i])))
                    selected = []
                    for i in ranked:
                        if all(overlap(entry['records'][i],entry['records'][j]) <= cfg['max_selected_overlap'] for j in selected):
                            selected.append(i)
                    selected_set = set(selected)
                    for i,rec in enumerate(entry['records']):
                        use = bool(entry['valid'][i])
                        obj={'index':rec['index'],'sample_id':entry['sample_id'],'partition':meta['analysis_partition'],
                             'usable':use,'norm':float(entry['norms'][i]),'own_cosine':float(own[i]) if use else None,
                             'closest_other_cosine':float(other[i]) if use else None,'margin':float(margin[i]) if use else None,
                             'nearest_function':operations[int(predicted[i])] if use else None,'selected':i in selected_set}
                        out_scores.write(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
                    valid = entry['valid']
                    item={'step':step,'sample_id':entry['sample_id'],'operation':meta['operation'],
                          'partition':meta['analysis_partition'],'source_domain':meta['source_domain'],
                          'windows':int(valid.sum()),'selected':len(selected),
                          'nearest_function_fraction':float(np.mean(predicted[valid]==op_index)),
                          'mean_margin':float(np.mean(margin[valid]))}
                    sample_stats.append(item)
                    sample_rows.append(item)
                    if selected:
                        best = selected[0]
                        r = entry['records'][best]
                        vector = normalized(g[r['start']:r['end']].sum(dim=0,dtype=torch.float64),cfg['min_direction_norm']).float()
                        rep_vectors.append(vector)
                        rep = {'step':step,'sample_id':entry['sample_id'],'operation':meta['operation'],
                               'partition':meta['analysis_partition'],'index':r['index'],'start':r['start'],'end':r['end'],
                               'length':r['length'],'margin':float(margin[best]),
                               'text':tokenizer.decode(meta['target_token_ids'][r['start']:r['end']],skip_special_tokens=False)}
                        step_reps.append(rep)
                        representatives.append(rep)
                    seed=int.from_bytes(hashlib.sha256(('random-window-v2|'+entry['sample_id']).encode()).digest()[:8],'little')
                    rng=np.random.default_rng(seed)
                    eligible=np.flatnonzero(entry['valid'] & ((entry['ends']-entry['starts'])==10))
                    if len(eligible):
                        draws=rng.choice(eligible,size=8,replace=len(eligible)<8)
                        for k,index in enumerate(draws):
                            start=int(entry['starts'][index])
                            all_random[sample_number,k] = normalized(g[start:start+10].sum(dim=0,dtype=torch.float64),cfg['min_direction_norm']).float()
                        random_valid[sample_number]=True
                    del g
            os.replace(str(scores_path)+'.partial',scores_path)
            random_pairs = defaultdict(list)
            for i,a in enumerate(entries):
                for j in range(i+1,len(entries)):
                    if not random_valid[i] or not random_valid[j]:
                        continue
                    b=entries[j]
                    key='same_function' if a['meta']['operation']==b['meta']['operation'] else 'different_function'
                    random_pairs[key].append(float((all_random[i] @ all_random[j].T).mean()))
            random_summary={key:{'sample_pairs':len(values),'mean_pair_cosine':float(np.mean(values))}
                            for key,values in random_pairs.items()}
            del all_random
            for op in operations:
                ids=[i for i,r in enumerate(step_reps) if r['operation']==op]
                if not ids:
                    continue
                vectors=torch.stack([rep_vectors[i] for i in ids])
                for layer,blocks in sorted(layer_blocks.items()):
                    fractions=torch.zeros(len(ids),device='cuda')
                    for block in blocks:
                        fractions += (vectors[:,block['start']:block['end']]**2).sum(dim=1)
                    layer_rows.append({'step':step,'operation':op,'layer':layer,'samples':len(ids),
                                       'mean_fraction_of_squared_norm':float(fractions.mean())})
                mean=vectors.mean(dim=0)
                _,top=torch.topk(mean.abs(),k=min(20,size))
                for flat in top.cpu().tolist():
                    block=next(b for b in coordinates['coordinates'] if b['start']<=flat<b['end'])
                    pos=[int(v) for v in np.unravel_index(flat-block['start'],block['shape'])]
                    vals=vectors[:,flat]
                    position_rows.append({'step':step,'operation':op,'parameter_name':block['name'],
                        'position':pos,'flat_coordinate':flat,'sample_count':len(ids),
                        'mean_signed_normalized_gradient':float(mean[flat]),
                        'same_sign_fraction':float((torch.sign(vals)==torch.sign(mean[flat])).float().mean())})
                del vectors,mean
            part_summary={}
            for part in ('discovery','holdout'):
                part_summary[part]={}
                for op in operations:
                    subset=[r for r in sample_stats if r['operation']==op and r['partition']==part]
                    part_summary[part][op]={'samples':len(subset),'mean_per_sample_nearest_fraction':float(np.mean([x['nearest_function_fraction'] for x in subset])),
                                            'mean_per_sample_margin':float(np.mean([x['mean_margin'] for x in subset]))}
            result_steps.append({'step':step,'clustering_converged':converged,'iterations':iteration,
                'centers':center_desc,'center_cosines':core_cos.tolist(),'sample_summary':part_summary,
                'random_length_10_window_control':random_summary,'random_control_samples':int(random_valid.sum()),
                'selected_representative_samples':len(step_reps)})
            write_json(dest / f'step_{step:04d}_summary.json',result_steps[-1])
            print('EXACT_STEP_COMPLETE',step,'converged',converged,'representatives',len(step_reps),flush=True)
            del centers,center_list,all_centers,rep_vectors

        np.save(dest/'window_norms.npy',norm_values)
        write_json(dest/'representatives.json',{'items':representatives,'note':'Highest positive-margin chosen window per sample; not an independently verified thought process.'})
        with (dest/'sample_statistics.jsonl').open('x',encoding='utf8',newline='\n') as stream:
            for r in sample_rows: stream.write(json.dumps(r,ensure_ascii=False)+'\n')
        with (dest/'top_parameter_coordinates.jsonl').open('x',encoding='utf8',newline='\n') as stream:
            for r in position_rows: stream.write(json.dumps(r,ensure_ascii=False)+'\n')
        with (dest/'layer_statistics.csv').open('x',encoding='utf8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['step','operation','layer','samples','mean_fraction_of_squared_norm'])
            writer.writeheader(); writer.writerows(layer_rows)
        sketch=np.load(out/'span_sketches.npy',mmap_mode='r',allow_pickle=False)
        plot_ids=[]
        for entry in sequences.values():
            indices=entry['indices']
            plot_ids.extend(indices[np.linspace(0,len(indices)-1,min(36,len(indices)),dtype=int)].tolist())
        plot_ids=np.array(plot_ids,dtype=np.int64)
        x=np.array(sketch[plot_ids],dtype=np.float32)
        lens=np.linalg.norm(x,axis=1,keepdims=True)
        x=np.divide(x,lens,out=np.zeros_like(x),where=lens>cfg['min_direction_norm'])
        x-=x.mean(axis=0)
        _,singular,basis=np.linalg.svd(x,full_matrices=False)
        xy=x@basis[:2].T
        labels=np.array([records[i]['operation'] for i in plot_ids])
        colors={'produce':'#4c78a8','judge':'#e45756','choose':'#54a24b','change':'#b279a2'}
        fig,ax=plt.subplots(figsize=(8,6),constrained_layout=True)
        for op in operations:
            mask=labels==op
            ax.scatter(xy[mask,0],xy[mask,1],s=7,alpha=.28,label=op.title(),c=colors[op],linewidths=0)
        var=singular**2
        frac=(var[:2]/var.sum()).tolist() if var.sum() else [0,0]
        ax.set(xlabel=f'PC1 ({frac[0]*100:.1f}%)',ylabel=f'PC2 ({frac[1]*100:.1f}%)',
               title='Exploratory span gradients: CountSketch + PCA')
        ax.legend(markerscale=2,frameon=False); ax.grid(alpha=.15)
        fig.savefig(dest/'span_gradient_pca_approximate.png',dpi=180); plt.close(fig)
        report={'status':'complete','samples':len(sequences),'steps':result_steps,'all_candidates':len(records),
                'selected_windows':sum(r['selected'] for r in sample_rows),
                'norm_check':{'count':len(norm_checks),'max_relative_error':max(norm_checks) if norm_checks else None},
                'pca_variance_fraction':frac,
                'clustering':'label-guided, original LoRA coordinates, separately at each SFT step; initially two cores per function',
                'selection':'positive own-minus-other cosine; greedy at most two overlapping tokens per sample',
                'limitations':['Input is unreviewed template-control data, with function and task/format confounded.',
                    'Entire-answer labels do not constitute semantic labels for each local span.',
                    'Core holdout samples participate in SFT; they are not an independent model ability test.',
                    'Random length-10 windows are drawn from nonzero gradients; pairs share samples and do not remove template confounding.',
                    'Across steps the model state changes; raw LoRA positions are not base-model neuron identities.',
                    'PCA uses approximate CountSketch. Original-space centers, scores, norms and coordinate statistics use full saved token gradients.',
                    'A nonconverged core is exploratory and must not be presented as a stable result.'],
                'finished_utc':datetime.now(timezone.utc).isoformat()}
        write_json(dest/'summary.json',report)
        write_json(status,{'status':'complete','steps':len(result_steps),'all_candidates':len(records)})
        print('EXACT_ANALYSIS_COMPLETE',json.dumps({'steps':len(result_steps),'candidates':len(records),
              'selected':report['selected_windows'],'converged_steps':sum(x['clustering_converged'] for x in result_steps)}),flush=True)
    except BaseException as exc:
        write_json(status,{'status':'failed','type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()

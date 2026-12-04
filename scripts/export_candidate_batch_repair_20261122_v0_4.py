#!/usr/bin/env python3
"""Produce traceable candidate data from the frozen candidate repair index.

This does not approve a training set, certify semantics or evaluate a final set.
"""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import shutil
import sqlite3
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT/'outputs/data_audits/candidate_batch_repair_20261122_v0_1'
OUT = ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_4'
ORDER = ROOT/'data/processed/v010_contract_risk_repair_proposals_20261122_v0_1'
DEDUP = ROOT/'data/processed/v010_synthetic_judge_dedup_proposals_20261122_v0_1'
AI_PATCH = ROOT/'data/processed/duplicate_sample_semantic_repairs_20261122_v0_1'
PRIOR = ROOT/'data/processed/functional_atoms/candidate_repaired_20261122_v0_3'
MATERIAL = ROOT/'outputs/data_audits/cross_wrapper_material_leads_20261122_v0_1'
EXPECTED_TRAIN = 'e899e00857468195266046d6bcc433fdd16a1630bf04743b313070b07d4b19e6'
MIN_SPEC = re.compile(r'Return the smaller of x plus (-?\d+) and y plus (-?\d+)\.')
RESERVE = 30 * 1024**3


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def canonical(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')


def fingerprint(v):return sha256(canonical(v)).digest()


def atomic_status(obj):
    p=OUT/'status.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,p)


def checked_overlays(directory, manifest, filename):
    path=directory/filename
    if digest(path)!=manifest['outputs'][filename]['sha256']:
        raise ValueError('repair proposal hash mismatch: '+str(path))
    result={}
    with path.open(encoding='utf-8') as f:
        for line in f:
            z=json.loads(line);n=z['source_line_one_based']
            if n in result:raise ValueError('duplicate repair source line')
            if z['source_sha256']!=EXPECTED_TRAIN or z['source_path']!='data/processed/functional_atoms/v0.10.1/master/candidate_train.jsonl':
                raise ValueError('repair points to wrong source')
            result[n]=z
    return result


def without_id(z):return {k:v for k,v in z.items() if k!='item_id'}


def apply_repairs(rec,line_no,orders,dedups,mins,applied):
    o=orders.get(line_no)
    d=dedups.get(line_no)
    m=mins.get(line_no)
    for z in (o,d,m):
        if z and z['sample_id']!=rec['sample_id']:
            raise ValueError('repair sample ID mismatch at '+str(line_no))
    if d and not o:raise ValueError('dedup without order overlay')
    flags=[]
    if o:
        if rec['function_id']!='itemized_response_check_synthetic':raise ValueError('unexpected order target')
        old_c={z['item_id']:z for z in rec['input']['candidate_response']}
        old_r={z['item_id']:z for z in rec['reference']['items']}
        new_c={z['item_id']:z for z in o['candidate_response']}
        new_r={z['item_id']:z for z in o['reference_items']}
        maps=o['item_id_map']
        if not (len(old_c)==len(old_r)==len(new_c)==len(new_r)==len(maps)==4):
            raise ValueError('unexpected ordered claim cardinality')
        if {x['old_item_id'] for x in maps}!=set(old_c) or {x['new_item_id'] for x in maps}!=set(new_c):
            raise ValueError('incomplete order mapping')
        for p in maps:
            a,b=p['old_item_id'],p['new_item_id']
            if without_id(old_c[a])!=without_id(new_c[b]) or without_id(old_r[a])!=without_id(new_r[b]):
                raise ValueError('order changed claim or reference')
        rec['input']['candidate_response']=o['candidate_response']
        rec['reference']['items']=o['reference_items']
        flags.append('judge_shuffle_v1');applied['judge_order']+=1
        if d:
            c={z['item_id']:z for z in d['candidate_response']}
            r={z['item_id']:z for z in d['reference_items']}
            maps=d['prior_to_new_item_id_map']
            if len(maps)!=4 or {x['old_item_id'] for x in maps}!=set(new_c) or set(c)!=set(r):
                raise ValueError('incomplete dedup mapping')
            if {x['new_item_id'] for x in maps}!=set(c):raise ValueError('unused dedup item')
            if len({x['text'] for x in c.values()})!=len(c):raise ValueError('remaining repeated claim')
            for p in maps:
                a,b=p['old_item_id'],p['new_item_id']
                if without_id(new_c[a])!=without_id(c[b]) or without_id(new_r[a])!=without_id(r[b]):
                    raise ValueError('dedup would change a claim or its reference')
            rec['input']['candidate_response']=d['candidate_response']
            rec['reference']['items']=d['reference_items']
            flags.append('judge_exact_claim_dedup_v1');applied['judge_dedup']+=1
            applied['judge_duplicate_claim_occurrences_removed']+=4-len(c)
    if m:
        if rec['function_id']!='executable_python_repair_synthetic':raise ValueError('unexpected min target')
        spec=MIN_SPEC.fullmatch(rec['input']['specification'])
        if not spec:raise ValueError('minimum specification did not match')
        a,b=map(int,spec.groups())
        if [a,b]!=[m['offset_x'],m['offset_y']]:raise ValueError('minimum offsets differ')
        existing=rec['input']['public_tests']+rec['reference']['hidden_tests']
        signatures={canonical({'args':c['args'],'expected':c['expected']}) for c in existing}
        for case in m['proposed_cases']:
            x,y=case['args']
            if case['expected']!=min(x+a,y+b):raise ValueError('minimum expected output differs')
            branch='x' if x+a<y+b else ('y' if x+a>y+b else 'tie')
            if branch!=case['branch']:raise ValueError('minimum branch differs')
            clean={'args':case['args'],'expected':case['expected']}
            if canonical(clean) in signatures:raise ValueError('duplicate minimum test')
            signatures.add(canonical(clean));rec['reference']['hidden_tests'].append(clean)
            applied['minimum_additional_cases']+=1
        flags.append('min_derived_tests_v1');applied['minimum_rows']+=1
    return flags


def main():
    if OUT.exists():raise FileExistsError(OUT)
    if shutil.disk_usage(ROOT).free<RESERVE+8*1024**3:raise RuntimeError('insufficient space')
    im_path=INDEX_DIR/'manifest.json';im=json.loads(im_path.read_text(encoding='utf-8'))
    index_path=INDEX_DIR/'index.sqlite'
    if im['status']!='index_complete_not_training_approval' or digest(index_path)!=im['index_sha256']:
        raise ValueError('incomplete index or digest mismatch')
    om_path=ORDER/'manifest.json';dm_path=DEDUP/'manifest.json'
    om=json.loads(om_path.read_text(encoding='utf-8'));dm=json.loads(dm_path.read_text(encoding='utf-8'))
    if om['source_sha256']!=EXPECTED_TRAIN or dm['prior_order_manifest_sha256']!=digest(om_path):
        raise ValueError('repair manifests do not match')
    orders=checked_overlays(ORDER,om,'judge_order_overlays.jsonl')
    mins=checked_overlays(ORDER,om,'minimum_case_additions.jsonl')
    dedups=checked_overlays(DEDUP,dm,'dedup_overlays.jsonl')
    if not set(dedups)<=set(orders):raise ValueError('dedup source absent in order proposals')
    pm=json.loads((AI_PATCH/'manifest.json').read_text(encoding='utf-8'))
    patch_path=AI_PATCH/'patches.jsonl'
    if digest(patch_path)!=pm['patches_sha256']:raise ValueError('AI patch digest mismatch')
    ai_patches={}
    for line in patch_path.read_text(encoding='utf-8').splitlines():
        p=json.loads(line);h=bytes.fromhex(p['input_hash_sha256'])
        if h in ai_patches or p['target_json_pointer']!='/reference/output_text':
            raise ValueError('duplicate or unexpected AI patch')
        ai_patches[h]=p
    if len(ai_patches)!=pm['patches']:raise ValueError('AI patch count mismatch')
    mm_path=MATERIAL/'manifest.json';mm=json.loads(mm_path.read_text(encoding='utf-8'))
    prior_manifest_path=PRIOR/'manifest.json';prior_manifest=json.loads(prior_manifest_path.read_text(encoding='utf-8'))
    if (mm['status']!='material_leads_not_proven_leakage' or
        mm['source_manifest_sha256']!=digest(prior_manifest_path) or
        digest(MATERIAL/'material_leads.sqlite')!=mm['database_sha256'] or
        digest(PRIOR/'decisions.sqlite')!=prior_manifest['outputs']['decisions.sqlite']['sha256']):
        raise ValueError('material lead or preceding candidate mismatch')
    OUT.mkdir(parents=True)
    started=time.monotonic();counts=Counter();applied=Counter();strata=Counter();seen_ai_patches=set()
    try:
        atomic_status({'status':'collecting_related_group_holds'})
        src=sqlite3.connect('file:'+str(index_path)+'?mode=ro',uri=True)
        src.row_factory=sqlite3.Row
        mat=sqlite3.connect('file:'+str(MATERIAL/'material_leads.sqlite')+'?mode=ro',uri=True)
        train_lead_lines={x[0] for x in mat.execute('''SELECT DISTINCT f.line_no FROM fragments f
            JOIN cross_split_groups g USING(normalized_hash) WHERE f.split='train' ''')}
        mat.close()
        if len(train_lead_lines)!=mm['counts']['train_records_with_fragment_lead']:
            raise ValueError('material lead row count mismatch')
        prior=sqlite3.connect('file:'+str(PRIOR/'decisions.sqlite')+'?mode=ro',uri=True)
        prior_rids={rid for rid,line in prior.execute('''SELECT rid,output_line FROM decisions
            WHERE decision='keep' AND output_split='train' ''') if line in train_lead_lines}
        prior.close()
        if len(prior_rids)!=len(train_lead_lines):raise ValueError('material leads do not map to candidate rows')
        cross_wrapper_inputs={src.execute('SELECT input_hash FROM records WHERE rid=?',(rid,)).fetchone()[0]
                              for rid in prior_rids}
        counts['prior_cross_wrapper_train_leads']=len(train_lead_lines)
        held_keys=set()
        for r in src.execute('SELECT group_keys FROM records WHERE known_hold=1'):
            held_keys.update(json.loads(r['group_keys']))
        related_ids={};related_inputs=set()
        for r in src.execute('SELECT rid,input_hash,group_keys,known_hold FROM records'):
            if r['known_hold']:continue
            matched=sorted(set(json.loads(r['group_keys']))&held_keys)
            if matched:
                related_ids[r['rid']]=matched;related_inputs.add(r['input_hash'])
        shared_validation_inputs={r['input_hash'] for r in src.execute(
            'SELECT DISTINCT input_hash FROM records WHERE shared_val_group=1')}
        normalized_leads={r['normalized_input_hash'] for r in src.execute(
            'SELECT normalized_input_hash FROM normalized_groups')}
        counts['normalized_review_lead_groups']=len(normalized_leads)
        counts['known_hold_group_keys']=len(held_keys)
        counts['related_group_rows_before_decision']=len(related_ids)
        out_db=sqlite3.connect(OUT/'decisions.sqlite')
        out_db.execute('PRAGMA journal_mode=DELETE')
        out_db.execute('PRAGMA synchronous=NORMAL')
        out_db.execute('PRAGMA cache_size=-131072')
        out_db.executescript('''CREATE TABLE decisions(rid INTEGER PRIMARY KEY, decision TEXT NOT NULL,
            representative_rid INTEGER, output_split TEXT, output_line INTEGER, repair_flags TEXT NOT NULL,
            related_known_group_keys TEXT NOT NULL, post_input_hash BLOB, post_contract_hash BLOB);''')
        outfiles={k:(OUT/('candidate_'+k+'.jsonl')).open('wb') for k in ('train','validation')}
        output_hash={k:sha256() for k in outfiles}
        output_lines=Counter();batch=[]
        sql='''SELECT r.*,g.n,g.contracts,g.has_known_hold,g.has_invalid,g.has_validation,
                 g.first_validation,g.first_train FROM records r LEFT JOIN input_groups g
                 ON r.input_hash=g.input_hash WHERE r.fid=? ORDER BY r.line_no'''
        for f in src.execute('SELECT * FROM files ORDER BY fid').fetchall():
            if shutil.disk_usage(ROOT).free<RESERVE:raise RuntimeError('disk reserve reached')
            split=f['split'];source=ROOT/f['source_path'];source_hash=sha256();line_no=0
            current=src.execute(sql,(f['fid'],))
            atomic_status({'status':'exporting','file':f['source_path'],'counts':dict(counts)})
            with source.open('rb') as stream:
                for line_no,raw in enumerate(stream,1):
                    source_hash.update(raw);r=current.fetchone()
                    if r is None or r['line_no']!=line_no:raise ValueError('index/source line mismatch')
                    z=json.loads(raw)
                    if z.get('sample_id')!=r['sample_id']:raise ValueError('index/source ID mismatch')
                    group=r['n'] is not None
                    rep=None
                    if r['known_hold']:
                        decision='hold_known_review'
                    elif r['invalid_contract']:
                        decision='hold_invalid_contract'
                    elif group and (r['has_known_hold'] or r['has_invalid']):
                        decision='hold_same_input_as_known_or_invalid'
                    elif r['input_hash'] in related_inputs:
                        decision='hold_related_review_group'
                    elif group and r['contracts']>1:
                        decision='hold_same_input_multiple_contracts'
                    elif r['normalized_input_hash'] in normalized_leads:
                        decision='hold_normalized_duplicate_lead'
                    elif split=='train' and r['input_hash'] in cross_wrapper_inputs:
                        decision='hold_cross_wrapper_material_lead'
                    elif split=='train' and r['input_hash'] in shared_validation_inputs:
                        decision='hold_train_validation_shared_group'
                    elif group and split=='train' and r['has_validation']:
                        decision='hold_train_validation_same_input'
                    else:
                        rep=(r['first_validation'] if group and split=='validation' else
                             r['first_train'] if group else r['rid'])
                        if rep is None:raise ValueError('missing group representative')
                        decision='keep' if rep==r['rid'] else 'duplicate_exact_task_contract'
                    post_input=post_contract=None;flags=[];out_line=None
                    if decision=='keep':
                        if f['source_sha256']==EXPECTED_TRAIN:
                            flags=apply_repairs(z,line_no,orders,dedups,mins,applied)
                        if r['input_hash'] in ai_patches:
                            p=ai_patches[r['input_hash']]
                            if (z['function_id']!='summarization_given_material' or
                                z['reference'].get('output_text')!=p['original'] or
                                any(quote not in z['input']['material'] for quote in p['input_evidence_quotes'])):
                                raise ValueError('AI patch source or evidence mismatch')
                            z['reference']['output_text']=p['replacement']
                            seen_ai_patches.add(r['input_hash']);applied['evidence_linked_ai_summary_repairs']+=1
                            flags.append('ai_evidence_linked_summary_'+str(p['sample_item']))
                        task=[z.get('operation'),z.get('function_id'),z.get('language'),z.get('input')]
                        contract={'reference':z.get('reference'),'has_evaluation':'evaluation' in z,'evaluation':z.get('evaluation')}
                        post_input=fingerprint(task);post_contract=fingerprint(contract)
                        encoded=canonical(z)+b'\n';outfiles[split].write(encoded);output_hash[split].update(encoded)
                        output_lines[split]+=1;out_line=output_lines[split]
                    counts[decision]+=1
                    strata[(split,r['operation'],r['dataset'],decision)]+=1
                    batch.append((r['rid'],decision,rep,split if out_line else None,out_line,json.dumps(flags),
                                  json.dumps(related_ids.get(r['rid'],[]),ensure_ascii=False),post_input,post_contract))
                    if len(batch)>=5000:
                        out_db.executemany('INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?)',batch);batch.clear()
                    if line_no%100000==0:
                        out_db.commit();atomic_status({'status':'exporting','file':f['source_path'],
                          'file_rows':line_no,'counts':dict(counts),'elapsed_seconds':round(time.monotonic()-started,1)})
                        print('exported',f['source_path'],line_no,flush=True)
            if current.fetchone() is not None or line_no!=f['rows'] or source_hash.hexdigest()!=f['source_sha256']:
                raise ValueError('source changed during export: '+str(source))
            print('finished',f['source_path'],line_no,flush=True)
        if batch:out_db.executemany('INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?)',batch)
        out_db.commit()
        for o in outfiles.values():o.close()
        if sum(counts[x] for x in counts if x.startswith('hold_') or x in ('keep','duplicate_exact_task_contract'))!=im['counts']['rows']:
            raise ValueError('row accounting mismatch')
        if out_db.execute('SELECT count(*) FROM decisions').fetchone()[0]!=im['counts']['rows']:
            raise ValueError('missing decisions')
        if seen_ai_patches!=set(ai_patches):raise ValueError('an AI patch was not applied to a kept record')
        atomic_status({'status':'checking_post_repair_exact_input','counts':dict(counts)})
        out_db.execute('CREATE INDEX decisions_post_input ON decisions(post_input_hash) WHERE decision="keep"')
        out_db.commit()
        repeats=out_db.execute('''SELECT count(*),COALESCE(sum(n),0),
             COALESCE(sum(CASE WHEN contracts>1 THEN n ELSE 0 END),0) FROM (
             SELECT count(*) n,count(distinct post_contract_hash) contracts FROM decisions
             WHERE decision='keep' GROUP BY post_input_hash HAVING count(*)>1)''').fetchone()
        counts['postrepair_repeated_exact_input_groups']=repeats[0]
        counts['postrepair_rows_in_repeated_exact_inputs']=repeats[1]
        counts['postrepair_rows_with_multiple_contracts']=repeats[2]
        out_db.close();src.close()
        summaries=[{'split':s,'operation':o,'dataset':d,'decision':k,'rows':n}
                   for (s,o,d,k),n in sorted(strata.items(),key=lambda t:tuple(str(x) for x in t[0]))]
        with (OUT/'counts_by_stratum.jsonl').open('w',encoding='utf-8',newline='\n') as f:
            for z in summaries:f.write(json.dumps(z,ensure_ascii=False)+'\n')
        outputs={}
        for name in ('candidate_train.jsonl','candidate_validation.jsonl','decisions.sqlite','counts_by_stratum.jsonl'):
            path=OUT/name;outputs[name]={'sha256':digest(path),'bytes':path.stat().st_size}
        for s in ('train','validation'):
            if outputs['candidate_'+s+'.jsonl']['sha256']!=output_hash[s].hexdigest():raise ValueError('output hash mismatch')
            outputs['candidate_'+s+'.jsonl']['rows']=output_lines[s]
        result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'working_candidate_not_training_approval',
          'elapsed_seconds':round(time.monotonic()-started,1),'index_manifest_sha256':digest(im_path),
          'index_sha256':im['index_sha256'],'order_manifest_sha256':digest(om_path),'dedup_manifest_sha256':digest(dm_path),
          'ai_patch_manifest_sha256':digest(AI_PATCH/'manifest.json'),
          'prior_material_lead_manifest_sha256':digest(mm_path),
          'script_sha256':digest(Path(__file__)),'counts':dict(counts),'applied_repairs':dict(applied),'outputs':outputs,
          'limits':['All originals remain unchanged. Decision rid joins to index.sqlite records for source path, hash and line.',
            'Related group quarantine is conservative; a shared document or repository does not prove an error.',
            'Training rows sharing selected normalized long fragments with candidate validation are conservatively held; generic shared code may be a false lead.',
            'Same input with different complete reference/evaluation contracts is held, including potentially legitimate alternatives.',
            'Normalized-input leads are held, not declared duplicates; paraphrase, cross-language and semantic near-duplicates are not fully detected.',
            'Shuffle and exact duplicate-claim removal do not establish semantic correctness; variable item count requires scorer compatibility.',
            'Two summaries were revised using cited source excerpts by the same AI reviewer; no independent review.',
            'Derived min cases are not independent tests and candidate code was not executed.',
            'License, privacy, semantic quality, final-test separation and training integration remain unresolved.']}
        (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        atomic_status({'status':'complete','counts':dict(counts),'applied_repairs':dict(applied)})
        print(json.dumps({'counts':dict(counts),'repairs':dict(applied)},ensure_ascii=False),flush=True)
    except BaseException:
        atomic_status({'status':'failed','traceback':traceback.format_exc()})
        raise


if __name__=='__main__':main()

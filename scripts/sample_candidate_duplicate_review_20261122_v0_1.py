#!/usr/bin/env python3
"""Reproducibly sample training-side duplicate groups for AI examination."""
from collections import defaultdict
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json, random, sqlite3

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'outputs/data_audits/candidate_batch_repair_20261122_v0_1'
OUT=ROOT/'outputs/data_audits/candidate_duplicate_ai_sample_20261122_v0_1'
SEED=20261122
PER_STRATUM=4


def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    if OUT.exists():raise FileExistsError(OUT)
    manifest=json.loads((INDEX/'manifest.json').read_text(encoding='utf-8'))
    if digest(INDEX/'index.sqlite')!=manifest['index_sha256']:raise ValueError('index mismatch')
    db=sqlite3.connect('file:'+str(INDEX/'index.sqlite')+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    queries={
      'same_input_same_contract':'''SELECT r.* FROM records r JOIN files f USING(fid)
        JOIN input_groups g USING(input_hash) WHERE f.split='train' AND g.contracts=1 ORDER BY r.rid''',
      'same_input_different_contract':'''SELECT r.* FROM records r JOIN files f USING(fid)
        JOIN input_groups g USING(input_hash) WHERE f.split='train' AND g.contracts>1 ORDER BY r.rid''',
      'normalized_input_lead':'''SELECT r.* FROM records r JOIN files f USING(fid)
        JOIN normalized_groups g USING(normalized_input_hash) WHERE f.split='train' ORDER BY r.rid'''}
    rng=random.Random(SEED);strata=defaultdict(list)
    for kind,q in queries.items():
        grouped=defaultdict(list)
        for row in db.execute(q):
            r=dict(row)
            group=r['normalized_input_hash'] if kind=='normalized_input_lead' else r['input_hash']
            grouped[group].append(r)
        for h,group in grouped.items():
            # Choose a pair demonstrably distinct in the dimension under review.
            first=group[0];second=None
            for r in group[1:]:
                if kind=='same_input_different_contract' and r['contract_hash']==first['contract_hash']:continue
                if kind=='normalized_input_lead' and r['input_hash']==first['input_hash']:continue
                second=r;break
            if second is None:continue
            strata[(kind,first['operation'],first['dataset'])].append((h,first,second))
    picked=[];population={}
    for k,items in sorted(strata.items(),key=lambda x:tuple(str(y) for y in x[0])):
        population[' / '.join(str(x) for x in k)]=len(items)
        for h,a,b in rng.sample(items,min(PER_STRATUM,len(items))):
            picked.append({'kind':k[0],'operation':k[1],'dataset':k[2],'group_sha256':h.hex(),
                           'identities':[{'fid':r['fid'],'source_line_one_based':r['line_no'],
                                          'sample_id':r['sample_id'],'rid':r['rid']} for r in (a,b)]})
    files={r['fid']:dict(r) for r in db.execute('SELECT * FROM files WHERE split="train"')}
    needed=defaultdict(set)
    for p in picked:
        for identity in p['identities']:needed[identity['fid']].add(identity['source_line_one_based'])
    loaded={}
    for fid,numbers in needed.items():
        f=files[fid];h=sha256();last=0
        with (ROOT/f['source_path']).open('rb') as stream:
            for number,line in enumerate(stream,1):
                h.update(line);last=number
                if number in numbers:loaded[(fid,number)]=json.loads(line)
        if h.hexdigest()!=f['source_sha256'] or last!=f['rows']:raise ValueError('source changed')
    for p in picked:
        p['records']=[]
        for ident in p['identities']:
            f=files[ident['fid']];rec=loaded[(ident['fid'],ident['source_line_one_based'])]
            if rec['sample_id']!=ident['sample_id']:raise ValueError('identity mismatch')
            p['records'].append({'source_path':f['source_path'],'source_sha256':f['source_sha256'],
                                 **ident,'record':rec})
    OUT.mkdir(parents=True)
    target=OUT/'sampled_groups.jsonl'
    with target.open('w',encoding='utf-8',newline='\n') as f:
        for p in picked:f.write(json.dumps(p,ensure_ascii=False)+'\n')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'sample_pending_semantic_review',
            'seed':SEED,'maximum_groups_per_kind_operation_dataset_stratum':PER_STRATUM,
            'stratum_populations':population,'sampled_groups':len(picked),
            'index_manifest_sha256':digest(INDEX/'manifest.json'),'script_sha256':digest(Path(__file__)),
            'sample_sha256':digest(target),
            'limits':['Training-side groups only; the sample is stratified and is not a population error-rate estimate.',
                      'A random sample can uncover problems but cannot establish zero remaining errors.']}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'sampled_groups':len(picked),'strata':population},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

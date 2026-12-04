#!/usr/bin/env python3
"""Freeze a diverse-by-cue review queue from a protected candidate pool.

The output is an unreviewed candidate batch, not an accepted test set.
Selection uses only candidate inputs and metadata, never reference responses.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'outputs/data_audits/natural_holdout_20261120'
REQUESTS = BASE/'candidate_requests.jsonl.gz'
REFERENCES = BASE/'candidate_source_responses.jsonl.gz'
MANIFEST = BASE/'candidate_pool_manifest_v0_1.json'
OUT = BASE/'independent_review_batch_v0_1'
SEED = 'natural-holdout-review-20261120-v0.1'
QUOTAS = {'change':300, 'judge':600, 'choose':600, 'produce':600}
ORDER = ('change', 'judge', 'choose', 'produce')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''):h.update(block)
    return h.hexdigest()


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())


def anchors(s):
    words=norm(s).split()
    if len(words)<13:return set()
    d=len(words)-13
    return {hashlib.blake2b(' '.join(words[i:i+13]).encode('utf8'),digest_size=8).hexdigest()
            for i in {0,d//4,d//2,(3*d)//4,d}}


def ranked(cue,sid):
    return hashlib.sha256((SEED+'|'+cue+'|'+sid).encode('utf8')).hexdigest()


def write_gz(path, rows):
    with path.open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding='utf8',newline='\n') as out:
                for row in rows:out.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')


def main():
    if OUT.exists():raise FileExistsError('review batch already exists')
    manifest=json.loads(MANIFEST.read_text(encoding='utf8'))
    if sha(REQUESTS)!=manifest['output_sha256']['requests.jsonl.gz'] or \
       sha(REFERENCES)!=manifest['output_sha256']['source_responses.jsonl.gz']:
        raise ValueError('input digest mismatch')
    candidates=[];seen=set()
    with gzip.open(REQUESTS,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line);sid=row['sample_id']
            if sid in seen:raise ValueError('duplicate request ID')
            seen.add(sid)
            if row['screen_status']=='no_match_candidate':candidates.append(row)
    if len(seen)!=manifest['valid_first_exchange_records']:
        raise ValueError('source request count mismatch')
    selected=[]; selected_ids=set();used_exact=set();used_anchors=set();skips=Counter()
    for cue in ORDER:
        bucket=sorted((x for x in candidates if cue in x['retrieval_cues']),
                      key=lambda x:(ranked(cue,x['sample_id']),x['sample_id']))
        for row in bucket:
            sid=row['sample_id']
            if sid in selected_ids:
                skips[cue+'/already_selected']+=1;continue
            text=row['input'];key=hashlib.sha256(norm(text).encode('utf8')).hexdigest();gram=anchors(text)
            if key in used_exact:
                skips[cue+'/same_normalized_prompt']+=1;continue
            if gram & used_anchors:
                skips[cue+'/shared_positional_anchor']+=1;continue
            selected.append((cue,row));selected_ids.add(sid);used_exact.add(key);used_anchors.update(gram)
            if sum(c==cue for c,_ in selected)>=QUOTAS[cue]:break
    references={}
    with gzip.open(REFERENCES,'rt',encoding='utf8') as stream:
        for line in stream:
            row=json.loads(line);sid=row['sample_id']
            if sid in selected_ids:
                if sid in references:raise ValueError('duplicate selected reference')
                references[sid]=row
    if set(references)!=selected_ids:raise ValueError('selected references missing')
    requests=[];refs=[];review=[];counts=Counter()
    for cue,row in selected:
        sid=row['sample_id'];counts[cue]+=1
        requests.append({**row,'review_assignment_cue':cue,'frozen_review_status':'not_reviewed'})
        refs.append(references[sid])
        review.append({'sample_id':sid,'assignment_cue_only':cue,'task':row['input'],
                       'source_response':references[sid]['source_response'],
                       'reviewer':None,'review_status':'not_reviewed','confirmed_operations':None,
                       'task_fit':None,'reference_completion':None,'evidence_support':None,
                       'reasoning_or_tradeoffs':None,'edit_preservation':None,
                       'uncertainty_and_abstention':None,'language_verified':None,
                       'source_and_rights_checked':None,'input_evidence_quotes':[],
                       'reference_evidence_quotes':[],'notes':None})
    OUT.mkdir(parents=True,exist_ok=False)
    for filename,rows in [('requests.jsonl.gz',requests),('source_responses.jsonl.gz',refs),
                          ('semantic_review_queue.jsonl.gz',review)]:write_gz(OUT/filename,rows)
    summary={'status':'unreviewed_candidate_batch_not_accepted_test','seed':SEED,
             'created_utc':datetime.now(timezone.utc).isoformat(),'quotas':QUOTAS,'assignment_order':ORDER,
             'selected_records':len(selected),'selected_by_assignment_cue':dict(counts),
             'shortfall_by_cue':{k:QUOTAS[k]-counts[k] for k in ORDER},'skips':dict(skips),
             'source_manifest_sha256':sha(MANIFEST),'source_request_sha256':sha(REQUESTS),
             'source_response_sha256':sha(REFERENCES),'script_sha256':sha(Path(__file__).resolve()),
             'output_sha256':{name:sha(OUT/name) for name in ('requests.jsonl.gz','source_responses.jsonl.gz','semantic_review_queue.jsonl.gz')},
             'limitations':['Cues are provisional, overlapping keyword matches, not confirmed functions.',
                 'Responses are upstream model-generated and not gold; all review fields remain empty.',
                 'No-match is a bounded screening result, not proof of independence.',
                 'Within-batch five-anchor screening may miss paraphrases and can reject different prompts sharing boilerplate.',
                 'One source, source language unverified, and Change quota may be underfilled.',
                 'Do not train, select prompts, or choose methods using this candidate batch.']}
    with (OUT/'manifest.json').open('x',encoding='utf8',newline='\n') as out:
        json.dump(summary,out,ensure_ascii=False,indent=2,sort_keys=True);out.write('\n')
    print('REVIEW_BATCH_PREPARED',json.dumps({'selected':len(selected),'by_cue':dict(counts),'shortfall':summary['shortfall_by_cue']}),flush=True)


if __name__=='__main__':main()

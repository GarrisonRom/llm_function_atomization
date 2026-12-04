#!/usr/bin/env python3
"""Find literal cross-source overlap leads in protected *inputs*, not golds.

This is a conservative candidate-group screening aid, not semantic duplicate
detection or proof of independent evaluation.  It neither opens the protected
WikiEdits after-texts nor RAGTruth/HH annotation files. All output contains
only identifiers, field names, normalized character offsets and anchor hashes.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import io
import json
import os
import shutil
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT/'data/processed/natural_function_holdout/real_process_review_v0.1_quarantine'
RP = ROOT/'outputs/data_audits/real_process_calibration_partition_20261120_v0_1'
WIKI = ROOT/'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
MW = ROOT/'outputs/data_audits/multiwoz22_dialogue_partition_20261121_v0_1'
MW_SRC = ROOT/'tmp/multiwoz_local_ranges_20261120_v0_2'
DEST = ROOT/'outputs/data_audits/crosssource_protected_input_screen_20261121_v0_1'
STAGE = DEST.with_name(DEST.name+'.partial')
WINDOW, SOURCE_STRIDE, MAX_GROUPS_PER_ANCHOR = 64, 32, 32
PAIRS = [('wikiedits','ragtruth'),('wikiedits','hh'),('wikiedits','multiwoz'),
         ('wikiedits','coedit'),('ragtruth','hh'),('ragtruth','multiwoz'),
         ('ragtruth','coedit'),('hh','multiwoz'),('hh','coedit'),('multiwoz','coedit')]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read_gz(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def add(docs, seen, stats, dataset, group, sid, field, value):
    if not isinstance(value,str):
        stats[dataset+'/missing_or_nontext'] += 1
        return
    text=norm(value)
    stats[dataset+'/raw_fields'] += 1
    if len(text) < WINDOW:
        stats[dataset+'/shorter_than_window'] += 1
        return
    fingerprint=hashlib.sha256(text.encode('utf8')).hexdigest()
    key=(dataset,group,field,fingerprint)
    if key in seen:
        stats[dataset+'/same_group_field_exact_repeated'] += 1
        return
    seen.add(key)
    docs[dataset].append({'group':group,'sample_id':sid,'field':field,'text':text})
    stats[dataset+'/unique_scanned_fields'] += 1


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('destination or partial output exists')
    if shutil.disk_usage(ROOT).free < 35*1024**3:
        raise RuntimeError('disk reserve below 35 GiB')
    real_m=json.loads((REAL/'manifest.json').read_text(encoding='utf8'))
    rp_m=json.loads((RP/'manifest.json').read_text(encoding='utf8'))
    wiki_m=json.loads((WIKI/'manifest.json').read_text(encoding='utf8'))
    mw_m=json.loads((MW/'manifest.json').read_text(encoding='utf8'))
    inputs={REAL/'requests_unreviewed.jsonl.gz':real_m['files']['requests_unreviewed.jsonl.gz'],
            RP/'protected_reviewer_a_empty_index.jsonl.gz':rp_m['files']['protected_reviewer_a_empty_index.jsonl.gz'],
            WIKI/'protected_before_only.jsonl.gz':wiki_m['files']['protected_before_only.jsonl.gz'],
            MW/'protected_index.jsonl.gz':mw_m['files_sha256']['protected_index.jsonl.gz']}
    for name, meta in mw_m['source_files'].items():
        inputs[MW_SRC/name]=meta['sha256']
    for path, expected in inputs.items():
        if sha(path)!=expected:
            raise ValueError('source checksum mismatch '+str(path))
    protected={r['sample_id']:r for r in read_gz(RP/'protected_reviewer_a_empty_index.jsonl.gz')}
    if len(protected)!=sum(rp_m['protected_records_by_operation'].values()):
        raise ValueError('protected real-process index count mismatch')
    docs=defaultdict(list)
    seen=set()
    stats=Counter()
    found=set()
    for row in read_gz(REAL/'requests_unreviewed.jsonl.gz'):
        sid=row['sample_id']
        if sid not in protected:
            continue
        found.add(sid)
        op=protected[sid]['candidate_operation']
        group=row['source_group_sha256']
        if op=='judge':
            for field in ('source_context','original_user_query'):
                add(docs,seen,stats,'ragtruth',group,sid,field,row.get(field))
        elif op=='choose':
            add(docs,seen,stats,'hh',group,sid,'conversation',row.get('conversation'))
        elif op=='change':
            add(docs,seen,stats,'coedit',group,sid,'source_request',row.get('source_request'))
        else:
            raise ValueError('unexpected protected operation '+str(op))
    if found != set(protected):
        raise ValueError('missing protected records')
    for row in read_gz(WIKI/'protected_before_only.jsonl.gz'):
        add(docs,seen,stats,'wikiedits',row['page_group'],row['sample_id'],'before',row['before'])
    protected_mw=list(read_gz(MW/'protected_index.jsonl.gz'))
    if len(protected_mw) != mw_m['counts']['protected_candidate']:
        raise ValueError('protected dialogue count mismatch')
    by_file=defaultdict(list)
    for row in protected_mw:
        by_file[row['source_file']].append(row)
    for name, ids in by_file.items():
        source=json.loads((MW_SRC/name).read_text(encoding='utf8'))
        for rec in ids:
            d=source[rec['source_array_index_0based']]
            if d['dialogue_id'] != rec['dialogue_id']:
                raise ValueError('dialogue position mismatch')
            text=' '.join(str(t.get('utterance','')) for t in d['turns'])
            add(docs,seen,stats,'multiwoz',rec['dialogue_id'],rec['dialogue_id'],'utterances',text)
    print('SOURCE_FIELDS_READY',json.dumps(dict(stats),sort_keys=True),flush=True)
    results=[]
    pair_summaries={}
    for left, right in PAIRS:
        # Index str windows sampled on the left. Query every position on the
        # right. For any exact shared run of >=WINDOW+SOURCE_STRIDE-1 chars,
        # at least one indexed window fits regardless of relative alignment.
        index={}
        for r in docs[left]:
            local=set()
            for start in range(0,len(r['text'])-WINDOW+1,SOURCE_STRIDE):
                anchor=r['text'][start:start+WINDOW]
                if anchor in local:
                    continue
                local.add(anchor)
                if anchor not in index:
                    index[anchor]=[(r['group'],r['sample_id'],r['field'],start)]
                elif index[anchor] is not None:
                    val=index[anchor]
                    if any(x[0]==r['group'] for x in val):
                        continue
                    if len(val)>=MAX_GROUPS_PER_ANCHOR:
                        index[anchor]=None
                    else:
                        val.append((r['group'],r['sample_id'],r['field'],start))
        suppressed=sum(value is None for value in index.values())
        pairs={}
        for r in docs[right]:
            # One hit per distinct anchor and group pair is sufficient; retain
            # up to three examples and count distinct hashes per pair.
            local=set()
            for pos in range(len(r['text'])-WINDOW+1):
                anchor=r['text'][pos:pos+WINDOW]
                matches=index.get(anchor)
                if not matches or anchor in local:
                    continue
                local.add(anchor)
                digest=hashlib.sha256(anchor.encode('utf8')).hexdigest()
                for group,sid,field,start in matches:
                    key=(group,r['group'])
                    item=pairs.setdefault(key,{'left_dataset':left,'right_dataset':right,
                        'left_group':group,'right_group':r['group'],'evidence':[],
                        '_seen':set()})
                    if digest in item['_seen']:
                        continue
                    item['_seen'].add(digest)
                    if len(item['evidence'])<3:
                        item['evidence'].append({'left_sample_id':sid,'left_field':field,
                            'left_normalized_start':start,'right_sample_id':r['sample_id'],
                            'right_field':r['field'],'right_normalized_start':pos,
                            'normalized_character_length':WINDOW,'anchor_sha256':digest})
        for key in sorted(pairs):
            item=pairs[key]
            item['distinct_matching_anchor_count']=len(item.pop('_seen'))
            item['status']='literal_overlap_lead_needs_semantic_review'
            results.append(item)
        pair_summaries[left+'__'+right]={'group_pairs_with_leads':len(pairs),
            'left_groups_with_leads':len({k[0] for k in pairs}),
            'right_groups_with_leads':len({k[1] for k in pairs}),
            'left_index_anchors_suppressed_for_high_group_frequency':suppressed,
            'left_unique_scanned_fields':len(docs[left]),'right_unique_scanned_fields':len(docs[right])}
        del index,pairs
        print('PAIR_DONE',left,right,json.dumps(pair_summaries[left+'__'+right],sort_keys=True),flush=True)
    STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
    result_path=STAGE/'group_pair_overlap_leads.jsonl.gz'
    with result_path.open('xb') as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as z:
            with io.TextIOWrapper(z,encoding='utf8',newline='\n') as out:
                for row in results:
                    out.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
      'status':'literal_overlap_leads_not_independent_or_accepted_test',
      'algorithm':{'normalization':'Unicode NFKC, casefold, collapse whitespace',
       'window_characters':WINDOW,'left_start_stride_characters':SOURCE_STRIDE,'right_start_stride_characters':1,
       'matching':'exact normalized character windows; output SHA256 of anchor, never the anchor text',
       'max_left_distinct_groups_per_anchor':MAX_GROUPS_PER_ANCHOR,
       'high_frequency_rule':'suppress an anchor completely after it occurs in more than 32 distinct left groups',
       'short_text_rule':'normalized fields shorter than 64 characters skipped entirely',
       'deduplicate':'same dataset, group, field and normalized text SHA256 collapsed',
       'output_unit':'pair of source groups with at least one matching 64-character anchor',
       'max_evidence_per_pair':3},
      'coverage':{'ragtruth':['source_context','original_user_query'],
                  'hh':['conversation'],'coedit':['source_request'],'wikiedits':['before'],
                  'multiwoz':['concatenated protected dialogue utterances']},
      'field_counts':dict(stats),'pair_summaries':pair_summaries,
      'inputs_sha256':{str(p.relative_to(ROOT)):expected for p,expected in inputs.items()},
      'script_sha256':sha(Path(__file__)),'output_sha256':sha(result_path),
      'limitations':['A literal match is a lead, not necessarily a duplicate or leak.',
       'No match does not establish independence; paraphrases, translation, short texts, high-frequency anchors and pretraining are not covered.',
       'Protected candidate inputs were programmatically read; Wiki after-texts and source annotation files were not opened.',
       'This cross-source candidate-vs-candidate screen does not compare with historical training/development data.',
       'Existing quarantine decisions remain in effect; this script does not alter or freeze any partition.',
       'The text of decision candidates and RAGTruth responses was not included in this screen.']}
    (STAGE/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf8')
    os.rename(STAGE,DEST)
    print('SCREEN_COMPLETE',json.dumps(pair_summaries,sort_keys=True),flush=True)


if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Limited protected-before overlap screen, with page-level quarantine.

Only WikiEdits before-texts and actual prior SFT prompt/target texts are used.
Calibration revision-pair JSON is parsed but only the before field is accessed.
Protected after-texts and gold references are not opened. This is not a test.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import shutil
import unicodedata

ROOT = Path('/root/autodl-tmp/llm_function_atomization')
WIKI = ROOT / 'data/processed/natural_function_holdout/wikiedits_source_review_v0.1_quarantine'
SFT = ROOT / 'data/processed/gradient_process_candidates/v0.6_natural_sft_exploration'
DEST = ROOT / 'outputs/data_audits/wikiedits_before_history_screen_20261121_v0_1'
STAGE = DEST.with_name(DEST.name + '.partial')
WIDTH, STRIDE, TRACE_CAP = 40, 20, 12


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC',value).casefold().split())


def digest(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def h64(value):
    return hashlib.blake2b(value.encode('utf8'),digest_size=8).digest()


def rows(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('screen output exists')
    if shutil.disk_usage(ROOT).free < 35*1024**3:
        raise RuntimeError('disk reserve unavailable')
    wm=json.loads((WIKI/'manifest.json').read_text(encoding='utf8'))
    sm=json.loads((SFT/'manifest.json').read_text(encoding='utf8'))
    protected_path=WIKI/'protected_before_only.jsonl.gz'
    cal_path=WIKI/'calibration_source_pairs_unreviewed.jsonl.gz'
    for path in (protected_path,cal_path):
        if sha(path)!=wm['files'][path.name]:
            raise ValueError('WikiEdits checksum mismatch: '+path.name)
    protected=[]
    anchor_index=defaultdict(list)
    exact_index=defaultdict(list)
    for record in rows(protected_path):
        value=norm(record['before'])
        if not value:
            raise ValueError('empty protected before')
        idx=len(protected)
        protected.append({'sample_id':record['sample_id'],'page_group':record['page_group'],
                          'language_as_declared':record['language_as_declared'],
                          'length_chars':len(value),'exact_sha256':digest(value),'traces':[]})
        exact_index[digest(value)].append(idx)
        if len(value)>=WIDTH:
            starts=set(range(0,len(value)-WIDTH+1,STRIDE))
            starts.add(len(value)-WIDTH)
            for start in sorted(starts):
                fragment=value[start:start+WIDTH]
                anchor_index[h64(fragment)].append((idx,start,fragment))
    if len({r['sample_id'] for r in protected})!=len(protected):
        raise ValueError('duplicate candidate ID')
    # Only before fields from calibration revisions participate in this check.
    cal_exact=defaultdict(set)
    for row in rows(cal_path):
        cal_exact[digest(norm(row['before']))].add(row['page_group'])
    direct=defaultdict(list)
    match_events=Counter()
    for part in ('candidate_train','candidate_validation'):
        path=SFT/(part+'.jsonl.gz')
        expected=sm['selection'][part]['sha256']
        if sha(path)!=expected:
            raise ValueError('SFT checksum mismatch: '+part)
        count=0
        for index,record in enumerate(rows(path)):
            count+=1
            for field in ('prompt','target'):
                text=record.get(field)
                if not isinstance(text,str) or not text:
                    continue
                text=norm(text)
                hits=defaultdict(set)
                for idx in exact_index.get(digest(text),[]):
                    hits[idx].add('entire_normalized_text')
                for j in range(max(0,len(text)-WIDTH+1)):
                    fragment=text[j:j+WIDTH]
                    for idx,start,original in anchor_index.get(h64(fragment),()):
                        if fragment==original:
                            hits[idx].add('candidate_40char_anchor_in_history')
                for idx,kinds in hits.items():
                    match_events[idx]+=1
                    if len(direct[idx])<TRACE_CAP:
                        direct[idx].append({'sft_split':part,'history_row_index_0based':index,
                                            'history_sample_id':record.get('sample_id'),
                                            'history_field':field,'match_types':sorted(kinds)})
        print('SFT_READ',part,count,flush=True)
    # A matched item quarantines its entire original page group.
    page_reasons=defaultdict(set)
    for idx,row in enumerate(protected):
        if idx in direct:
            page_reasons[row['page_group']].add('actual_sft_text_match')
        if row['exact_sha256'] in cal_exact:
            page_reasons[row['page_group']].add('calibration_before_exact_match')
    normalized_to_pages=defaultdict(set)
    for row in protected:
        normalized_to_pages[row['exact_sha256']].add(row['page_group'])
    STAGE.mkdir(parents=True,exist_ok=False,mode=0o700)
    out=STAGE/'protected_before_screen_index.jsonl'
    counts=Counter()
    groups=defaultdict(set)
    with out.open('x',encoding='utf8') as f:
        for idx,row in enumerate(protected):
            reasons=sorted(page_reasons.get(row['page_group'],set()))
            status='page_group_quarantine_lead' if reasons else 'no_match_by_this_screen'
            groups[status].add(row['page_group']);counts[status]+=1
            if row['length_chars']<WIDTH:
                counts['shorter_than_40_chars']+=1
            if len(normalized_to_pages[row['exact_sha256']])>1:
                counts['shared_exact_before_across_protected_pages']+=1
            result={k:row[k] for k in ('sample_id','page_group','language_as_declared','length_chars')}
            result.update({'status':status,'page_quarantine_reasons':reasons,
                           'direct_sft_match_events':match_events[idx], 'direct_sft_traces':direct.get(idx,[]),
                           'exact_before_match_in_calibration':row['exact_sha256'] in cal_exact,
                           'exact_before_group_sha256':row['exact_sha256'],
                           'exact_before_group_spans_multiple_protected_pages':len(normalized_to_pages[row['exact_sha256']])>1,
                           'semantic_review':'not_started','accepted_test':False})
            f.write(json.dumps(result,ensure_ascii=False,sort_keys=True)+'\n')
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
      'status':'limited_overlap_leads_unreviewed_not_frozen',
      'counts':dict(counts),'page_groups_by_status':{k:len(v) for k,v in groups.items()},
      'scope':'Protected WikiEdits before texts vs actual v0.6 SFT train/validation prompt and target; exact before-text against calibration; exact before-text groups across protected pages.',
      'algorithm':'NFKC casefold whitespace normalization; exact normalized SHA-256; 40-character candidate anchors at stride 20 and final position compared to every position of SFT text, blake2b-64 then exact string check; whole source page group quarantined if any match.',
      'protected_access':'Protected before-texts processed for matching; after-texts not opened. No before-text output in this index.',
      'source_manifest_sha256':sha(WIKI/'manifest.json'),'sft_manifest_sha256':sha(SFT/'manifest.json'),
      'script_sha256':sha(Path(__file__)),'output_sha256':sha(out),
      'caveats':['Shorter than 40 normalized characters receive exact comparison only.',
                 'A shared fragment or exact short sentence is a lead, not proof of duplicate source or task.',
                 'No match does not establish independence from other history, source URLs, translation, aliases, paraphrases or model pretraining.',
                 'An exact normalized before text across protected pages must be grouped together before any train/dev/test split.',
                 'No source edit instruction, semantic quality, rights, privacy or human review is established.']}
    with (STAGE/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')
    STAGE.rename(DEST)
    print('DONE',json.dumps({'counts':dict(counts),'groups':manifest['page_groups_by_status']}),flush=True)


if __name__=='__main__':
    main()

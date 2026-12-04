#!/usr/bin/env python3
"""Capture accessible source-license statements; never treat a fetch as clearance."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path
import json
import tempfile
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/data_audits/real_review_rights_evidence_20261122_v0_1'
URLS={
 'scifact_hf_api.json':'https://huggingface.co/api/datasets/allenai/scifact',
 'scifact_hf_readme_main.md':'https://huggingface.co/datasets/allenai/scifact/raw/main/README.md',
 'scifact_upstream_readme_main.md':'https://raw.githubusercontent.com/allenai/scifact/master/README.md',
 'scifact_upstream_license_main.txt':'https://raw.githubusercontent.com/allenai/scifact/master/LICENSE',
 'cnn_dm_pinned_readme.md':'https://huggingface.co/datasets/abisee/cnn_dailymail/raw/96df5e686bee6baa90b8bee7c28b81fa3fa6223d/README.md',
 'commitpack_pinned_readme.md':'https://huggingface.co/datasets/bigcode/commitpackft/raw/fc56fe33c030c6daa414c2b112c932b8eed085e6/README.md',
 'expyfun_item7_license_at_commit.txt':'https://raw.githubusercontent.com/LABSN/expyfun/7f42966277eff0d16fd15d5192cffcf7a91aae2e/LICENSE',
 'iati_item8_license_at_commit.txt':'https://raw.githubusercontent.com/IATI/IATI-Website-Tests/fa9e488c3fa008fa2c9b08a787ea9c2655bd3d02/LICENSE',
 'py_item9_license_at_commit.txt':'https://raw.githubusercontent.com/blake-sheridan/py/eff279b0824b4bfb569fa82092c7ce9ac6e8c723/LICENSE',
 'fixedwidth_item10_license_at_commit.txt':'https://raw.githubusercontent.com/ArthurPBressan/py-fixedwidthwriter/3a89181d0adb53a2a3d428485d5e3deaeb950a02/LICENSE',
 'spaces_item11_license_at_commit.txt':'https://raw.githubusercontent.com/jgillick/Spaces/1cd3096322b5d4b4c4df0f1fba6891e29c911c53/LICENSE',
}
LIMIT=3*1024*1024


def fetch(entry,stage):
    name,url=entry
    req=urllib.request.Request(url,headers={'User-Agent':'llm-function-atomization-rights-review/1.0'})
    try:
        with urllib.request.urlopen(req,timeout=20) as res:
            body=res.read(LIMIT+1);resolved=res.geturl();content_type=res.headers.get('Content-Type')
        if len(body)>LIMIT:raise ValueError('response too large')
        (stage/name).write_bytes(body)
        return {'file':name,'url':url,'resolved_url':resolved,'status':'captured',
                'bytes':len(body),'sha256':sha256(body).hexdigest(),'content_type':content_type,
                'captured_utc':datetime.now(timezone.utc).isoformat()}
    except Exception as e:
        return {'file':name,'url':url,'status':'failed','error':type(e).__name__+': '+str(e)[:250],
                'captured_utc':datetime.now(timezone.utc).isoformat()}


def main():
    if OUT.exists():raise FileExistsError(OUT)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rights_evidence_',dir=OUT.parent) as tmp:
        stage=Path(tmp)
        with ThreadPoolExecutor(max_workers=8) as pool:
            files=list(pool.map(lambda x:fetch(x,stage),URLS.items()))
        manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
                  'status':'source_statement_capture_not_clearance','files':sorted(files,key=lambda x:x['file']),
                  'script_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
                  'limits':['Mutable main/master sources are current snapshots, not necessarily the dataset revision used.',
                            'A 404/failed request does not prove absence of license or rights.',
                            'Repository-level statements may not clear underlying text, code, personal data, or redistribution.',
                            'No use, legal or training/test approval is made.']}
        (stage/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        stage.rename(OUT)
    print(json.dumps({'captured':sum(x['status']=='captured' for x in files),
                      'failed':sum(x['status']=='failed' for x in files)},ensure_ascii=False))


if __name__=='__main__':main()

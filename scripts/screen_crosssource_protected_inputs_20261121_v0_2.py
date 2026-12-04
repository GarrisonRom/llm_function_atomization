#!/usr/bin/env python3
"""Repeat the v0.1 input screen with a shorter 32-character window.

The original script is imported without modification; this wrapper records its
own checksum and the changed constants in the resulting manifest. Shorter
literal matches are less specific, and remain review leads rather than gold.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'scripts/screen_crosssource_protected_inputs_20261121_v0_1.py'
DEST=ROOT/'outputs/data_audits/crosssource_protected_input_screen_20261121_v0_2'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    if DEST.exists() or DEST.with_name(DEST.name+'.partial').exists():
        raise FileExistsError('destination exists')
    spec=importlib.util.spec_from_file_location('crosssource_screen_v01',BASE)
    base=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.WINDOW=32
    base.SOURCE_STRIDE=16
    base.DEST=DEST
    base.STAGE=DEST.with_name(DEST.name+'.partial')
    base.main()
    manifest_path=DEST/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf8'))
    if manifest['script_sha256']!=sha(BASE) or manifest['algorithm']['window_characters']!=32:
        raise ValueError('base script or parameters mismatch')
    manifest['base_script_sha256']=manifest['script_sha256']
    manifest['runner_script_sha256']=sha(Path(__file__))
    manifest['algorithm']['short_text_rule']='normalized fields shorter than 32 characters skipped entirely'
    manifest['algorithm']['output_unit']='pair of source groups with at least one matching 32-character anchor'
    manifest['limitations'].append('32-character matches are less specific than the preceding 64-character screen.')
    temp=manifest_path.with_name('manifest.json.wrapper.partial')
    temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,sort_keys=True)+'\n',encoding='utf8')
    os.replace(temp,manifest_path)
    print('WRAPPER_MANIFEST_COMPLETE',flush=True)
if __name__=='__main__':main()

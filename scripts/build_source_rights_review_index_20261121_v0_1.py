#!/usr/bin/env python3
"""Summarize existing rights claims and preserve this round's checked evidence.

An index entry is not a license decision. Underlying material and intended
uses must be assessed separately, including research-only restrictions.
"""
import collections
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINKS = ROOT / 'outputs/data_audits/raw_source_links_20261121_v0_1/families.jsonl'
EXPECTED_LINKS = '6516226ee6ec85f89639365f713153e598d12d76e396571c59a4cbaeccaa0ee2'
OUT = ROOT / 'outputs/data_audits/source_rights_review_index_20261121_v0_1'
SNAP = 'outputs/data_audits/evidence_tradeoff_edits_direct_review_20261121_v0_1/source_evidence/'
EVIDENCE = {
 'aya_dataset': (SNAP+'aya_dataset_README.md','3ac54f63eec84100c155571945da01c7c18cd8ec97ea94639e2b94a6860e8573', ['license: apache-2.0','academic or commercial'],
   '数据卡声明 Apache-2.0 和学术、商业用途；贡献内容权利及隐私仍待核对。'),
 'helpsteer3_process': (SNAP+'helpsteer3_process_README.md','d5d46db58e8374937ea284b33b1583a4a465b232bf74b941745d80e3c35fd8ae', ['license: cc-by-4.0','ShareGPT','WildChat-1M'],
   '数据卡声明 CC BY 4.0，并指出提示来自 ShareGPT/WildChat；须区分署名义务、原提示、生成模型条件及隐私。'),
 'commitpackft_python': (SNAP+'commitpackft_python_README.md','69799047051e9d487d20e8930d73de1b3023ee1c75cf36dc3d2dfca2643f0bb0', ['agpl-3.0','unknown','permissive license'],
   '卡片一处泛称 permissive，但逐记录许可字段列出 unknown、AGPL 和 LGPL；须按仓库、提交和用途核对，不能整体归为 MIT。'),
 'ragtruth_de_translated': (SNAP+'ragtruth_de_translated_README.md','6d44d821a8b69decfda3ad607ae78103a639446f658b2ff9ab7a89d4788828d0',['license: mit','Gemma 3 27B'],
   '译本卡片元数据声明 MIT，称用 Gemma 3 27B 翻译 RAGTruth；原素材、翻译许可和跨语言关联须另核。'),
 'coedit': ('outputs/data_audits/source_rights_evidence_remote_20261121_v0_1/data_raw_coedit_README.md','6ade266ee39776a2e283870eab9c0c5e4099d88eefe951711a110eb045014efd', ['license: apache-2.0','due to licensing restrictions'],
   '公开版卡片声明 Apache-2.0，说明因许可约束移除了部分简化及语体转换数据；底层来源与再分发仍待核。'),
 'ragtruth_processed': ('outputs/data_audits/source_rights_evidence_remote_20261121_v0_1/data_raw_ragtruth_processed_README.md','ef3e756eafb4bbfd430b76d0c0fa4079f84a2274dcc86201ad6fbf774a006cfc', ['This dataset is released under the MIT License.'],
   '卡片正文声明 MIT；新闻、商户评论等底层材料权利与隐私仍待核。'),
 'scifact': ('data/raw/scifact/SOURCE.json',None,['CC BY-NC 2.0'],
   '项目下载记录声明 CC BY-NC 2.0，即非商业限制；本次上游网页连接超时，尚未获得独立原始许可文本，摘要权利须另查。'),
 'process_source_recovered_20261120_v0_1': ('data/raw/process_source_recovered_20261120_v0_1/manifest.json','319176f33326540656437a659bb1bc03f970f7f944ea210dbdd89513f7d13b27',['"declared_license": "cc-by-4.0"','rungalileo/ragbench'],
   '本项目恢复清单记录 RAGBench 声明 CC BY 4.0；此次上游网页连接超时，设备手册、合同等底层材料权利仍待核。'),
 'multiwoz22_quarantine_20261120_v0_1': ('outputs/data_audits/source_rights_evidence_20261121_v0_1/multiwoz_pinned_license.txt','d84d5c0261e1cfc4b4f10f16497feb217800ae6bf89240ee5622a75f659f5124',['The MIT License (MIT)'],
   '固定仓库根许可为 MIT；并不自动证明每个对话的第三方素材权利。此前测试内容暴露，继续隔离相关来源和派生视图。')
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if sha(LINKS) != EXPECTED_LINKS:
        raise ValueError('source-link index changed')
    rows = [json.loads(line) for line in LINKS.read_text(encoding='utf8').splitlines()]
    if len(rows) != 50 or len({x['raw_family'] for x in rows}) != 50:
        raise ValueError('expected 50 distinct folder families')
    checked = {}
    for family, (path, expected, quotes, comment) in EVIDENCE.items():
        p = ROOT / path
        actual = sha(p)
        if expected is not None and actual != expected:
            raise ValueError('evidence checksum mismatch: '+path)
        text = p.read_text(encoding='utf8')
        quote_lines = []
        for q in quotes:
            if q not in text:
                raise ValueError('missing evidence quote: '+path+' '+q)
            quote_lines.append({'quote':q,'line_one_based':text[:text.index(q)].count('\n')+1})
        checked[family] = {'snapshot_path':path,'snapshot_sha256':actual,'matched_quotes':quote_lines,
                           'finding':comment, 'scope':'card_or_project_record_not_constituent_rights_clearance'}
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir(parents=True)
    indexed = []
    for row in rows:
        family = row['raw_family']
        indexed.append({'raw_family':family,'linked_sources':row['linked_sources'],
                        'link_kind':row['link_kind'], 'config_claims':row['config_claims'],
                        'cards':row['cards'], 'link_evidence':row['link_evidence'],
                        'this_round_evidence':checked.get(family),
                        'this_round_status':'specific_evidence_read_constituent_rights_pending' if family in checked else 'existing_metadata_only_not_individually_rechecked',
                        'rights_privacy_and_use_decision':'pending',
                        'training_or_final_test_approved':False})
    path = OUT / 'families.jsonl'
    path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in indexed),encoding='utf8')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'rights_evidence_index_not_clearance',
            'family_count':len(indexed),'this_round_specific_evidence_families':len(checked),
            'other_families_metadata_only':len(indexed)-len(checked),'source_index_sha256':EXPECTED_LINKS,
            'families_sha256':sha(path),'script_sha256':sha(Path(__file__)),
            'limitations':['Folder families may overlap; claims are not legal conclusions.',
              'A project record is weaker evidence than a directly inspected upstream license.',
              'Other families are only linked to previous metadata; their licenses were not all freshly checked.',
              'No rights, privacy, semantic or split approval follows from this index.']}
    (OUT/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

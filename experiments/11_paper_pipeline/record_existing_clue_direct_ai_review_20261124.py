#!/usr/bin/env python3
"""Attach 30 individually written AI observations to the frozen clue packets.

One packet may contain many source locations. Observations describe the matched
text pair, not every possible cross-product of occurrences or answer targets.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "outputs/data_audits/paper_existing_clues_review_packets_20261124_v1"

# key = first 12 hexadecimal characters of each verified input text hash.
# Values: material relation, generic template status, proposed action, direct observation.
REVIEWS = {
    "003304d69036:003304d69036": ("共享具体请求", False, "待复核", "两侧不仅共有 farm 数据表结构，还包含同一条人口大于 1000 的竞赛主题 SQL 问题；另一侧在未选训练候选池，尚未比较目标。"),
    "027c580579d0:027c580579d0": ("不确定", True, "保留", "两侧均为要求依据反馈修订回答的通用功能指令；仅此不足以判断原回答或反馈相同。"),
    "04ac1054a572:04ac1054a572": ("共享具体内容", False, "待复核", "同一中文演员与记者故事和提问；另一侧属于梯度确认区，需要单独核对其用途。"),
    "0c8b188a0197:0c8b188a0197": ("可能共享请求", False, "待复核", "两侧请求均为制定营养均衡的每周饮食计划，文字完全相同，但请求较宽泛；另一侧在未选训练候选池。"),
    "0c9a34b974bb:817ce6f8dbe8": ("共享具体内容", False, "隔离候选", "训练侧单个古埃及木乃伊问题完整包含在开发侧题目列表中；具体任务和目标可能不同。"),
    "0c9a34b974bb:b58a988b8e38": ("共享具体内容", False, "隔离候选", "训练侧另一条古埃及题目完整包含在同一开发题目列表中；与上一条属于同一开发材料组。"),
    "142176dc15b4:002c0f838ce8": ("共享具体内容", False, "隔离候选", "相同的人体到夸克层级序列在训练请求中被继续追问，开发序列完整包含于训练侧。"),
    "142176dc15b4:225f889fe80e": ("共享具体内容", False, "隔离候选", "两侧人体到夸克层级序列高度相似，训练侧在末尾追问；与相邻线索属于同一开发组。"),
    "142176dc15b4:c3040e13b48d": ("共享具体内容", False, "隔离候选", "开发侧层级序列完整包含在训练侧添加 inner universe 的变体中。"),
    "24c481bbf45d:932f6a90dc96": ("共享具体内容", False, "隔离候选", "训练侧生成式 AI 说明段落完整包含在开发材料中；指令和参考目标需要另行比较。"),
    "25ab12660433:25ab12660433": ("不确定", True, "保留", "相同文字是比较候选回答并说明选择的通用功能指令；不能单凭它认定候选或材料重复。"),
    "2d965af20850:2d965af20850": ("共享具体文本", False, "待复核", "关于作曲家的同一段回答文字，在开发候选回答和梯度确认区对话中出现；角色不同，需进一步核对用途。"),
    "34271196b417:9937dfe1c7ed": ("共享具体内容", False, "隔离候选", "开发电商代码请求完整包含于选中训练请求，训练侧多出界面文字。"),
    "385ab67154ab:385ab67154ab": ("共享具体内容", False, "隔离候选", "开发与训练均出现按日期拆分同一 CSV 结构的具体请求；所处对话轮次和目标可能不同。"),
    "3b91ce017e34:3b91ce017e34": ("共享具体内容", False, "隔离候选", "同一关于金沙萨和布拉柴维尔首都距离的真伪问题出现在两侧对话中。"),
    "53fcd36333ce:69959a560499": ("模板相近，具体主题不同", True, "保留", "Etsy 标题请求使用相同句式与字符限制，但开发主题是 Okapi，训练主题是 Dragon；保留模板共用线索供模板泛化分析。"),
    "57a8b0e79dfd:57a8b0e79dfd": ("不确定", True, "保留", "相同的是逐项用文献摘要判定并引用句子编号的功能指令；出现次数较少也仍属通用指令。"),
    "622839f0c5c8:622839f0c5c8": ("不确定", True, "保留", "相同的是 entailment、contradiction、neutral 判定规则；需另查具体材料与主张。"),
    "6d12ed6ded94:056504d67a6c": ("共享具体内容", False, "待复核", "Pink Floyd 专辑的相同说明段出现在开发材料与梯度确认材料中；两侧任务及目标尚未比较。"),
    "7a61960fa17d:7a61960fa17d": ("不确定", True, "待复核", "相同的是概括回答组织与细节不足的通用反馈；它可能对应不同原回答，另一侧包括梯度发现区。"),
    "7a61960fa17d:a6b9b6243ec1": ("不确定", True, "待复核", "反馈句式高度相似且部分措辞不同，不足以判断被评阅原回答是否相同。"),
    "9bbfb1174d4e:9bbfb1174d4e": ("共享具体请求", False, "隔离候选", "文字冒险游戏的同一开场请求出现在开发和较长训练对话中；需另比后续具体任务与目标。"),
    "9ee7161a5734:9ee7161a5734": ("可能共享具体文本", False, "待复核", "两侧包含关于医院数字化转型的同一 edit 句子；另一侧在未选训练候选池。"),
    "a6849d80a11f:4a9027b68d15": ("共享具体内容", False, "隔离候选", "角色姓名和互换身体的具体情景一致，只有少量措辞差异。"),
    "a87fd6dad35e:a87fd6dad35e": ("不确定", True, "保留", "两侧均为依据给定文章生成摘要的通用指令；不代表文章相同。"),
    "ac3e8351e008:e7e32c353e70": ("共享具体内容", False, "待复核", "两侧均出现角色对话与三头龙幼崽的长篇场景，文本高度相似；另一侧在未选训练候选池。"),
    "cf86b834359f:cf86b834359f": ("不确定", True, "保留", "相同的是根据对话评价回答的通用指令，单独比较该字段无法确定对话是否重复。"),
    "f92b91d59071:f92b91d59071": ("共享具体请求", False, "待复核", "同一法语口腔健康软件升级宣传请求出现于开发与梯度确认区，任务及目标需另查。"),
    "fba7784efd9c:fba7784efd9c": ("共享具体请求", False, "待复核", "同一日语请求要求限字数用英语介绍指定 ISBN 书籍；另一侧位于梯度确认区。"),
    "fc2c04a90ead:fc2c04a90ead": ("共享具体请求", False, "待复核", "同一详细饮食时间比较请求出现于开发与梯度确认区，需另核对候选与参考。"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((DIR / "manifest.json").read_text(encoding="utf-8"))
    source = DIR / "evidence.jsonl.gz"
    if digest(source) != manifest["evidence_sha256"]:
        raise ValueError("evidence packet changed")
    out = DIR / "direct_ai_text_pair_review.jsonl"
    result = DIR / "direct_ai_text_pair_review_summary.json"
    if out.exists() or result.exists():
        raise FileExistsError("refusing to overwrite prior review")
    seen, counts, groups = set(), Counter(), set()
    with gzip.open(source, "rt", encoding="utf-8") as src, out.open("x", encoding="utf-8", newline="\n") as dst:
        for line in src:
            item = json.loads(line)
            prefix = item["development_text_sha256"][:12] + ":" + item["protected_text_sha256"][:12]
            if prefix not in REVIEWS or prefix in seen:
                raise ValueError("missing or ambiguous direct observation: " + prefix)
            seen.add(prefix)
            material, template, action, note = REVIEWS[prefix]
            selected_sft = any(x["pool"] == "sft_selected" for x in item["protected_locations"])
            if action == "隔离候选":
                if not selected_sft:
                    raise ValueError("quarantine candidate must include selected SFT material")
                groups.update(x["material_group_id"] for x in item["development_locations"])
            record = {"pair_id": item["pair_id"], "relation": item["relation"],
                "development_locations": item["development_locations"], "protected_locations": item["protected_locations"],
                "development_text_example": item["development_text_example"], "protected_text_example": item["protected_text_example"],
                "material_relation": material, "generic_instruction_or_feedback": template,
                "answer_leakage": "未判定：当前线索只扫描输入字段", "proposed_action": action,
                "review_observation": note, "reviewer": "Codex direct AI review, current session",
                "scope": "one distinct normalized input-text pair; high-frequency locations are not individually target-reviewed"}
            dst.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[action] += 1
    if seen != set(REVIEWS) or len(seen) != manifest["pair_count"]:
        raise ValueError("not every frozen text-pair packet was reviewed")
    summary = {"status": "direct_ai_review_of_existing_text_pair_packets_complete",
               "created_utc": datetime.now(timezone.utc).isoformat(), "reviewed_unique_text_pairs": len(seen),
               "actions": dict(counts), "selected_sft_overlap_candidate_development_groups": sorted(groups),
               "selected_sft_overlap_candidate_group_count": len(groups), "evidence_sha256": digest(source),
               "review_sha256": digest(out), "script_sha256": digest(Path(__file__)),
               "limitations": ["These are previously detected input-leaf text pairs >=50 characters, not all train/dev/test pairs.",
                   "High-frequency packets aggregate many locations; the individual sample cross-products and target answers have not been reviewed.",
                   "Same input or material is not by itself answer leakage. No independent test has been frozen.",
                   "No record has been deleted, moved or automatically approved; quarantine candidates are only proposed for sensitivity analysis."]}
    result.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Record direct AI review of the frozen UltraFeedback diagnostic pack.

Quotes are mechanically located in their declared objects; the review itself is
the assistant's judgment, not an automated or independent ground truth.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "outputs/data_audits/ultrafeedback_direct_ai_review_20261124_v2"
PACK = DIR / "review_pack.jsonl"
EXPECTED_PACK_SHA256 = "1629f229910752d350984afa0339a917f232e3f412a8a49e5664120e1b1ca454"


def e(obj, quote, present=True):
    return {"object": obj, "quote": quote, "present": present}


def j(verdict, observation, *evidence):
    return {"verdict": verdict, "observation": observation, "evidence": list(evidence)}


# Indices identify a group and its selected completion in the hash-frozen pack.
# These notes are authored after reading the task, response, system prompt, and
# upstream critique; upstream critiques and scores are not treated as truth.
REVIEWS = {
    (0, 0): [
        j("critique_overstates_citation", "评语说回答正确引用了来源；回答未出现材料列出的两个作者/来源名，直接阅读也未见引用。原题要求的是摘要，不必把引用外部文献当作必需条件。",
          e("critique", "you correctly cited the sources"), e("task", "J.G. Webster (ed.)"),
          e("task", "WriteWork contributors"), e("response", "Webster", False), e("response", "WriteWork", False)),
    ],
    (0, 1): [
        j("critique_contradicted", "评语说没有提及人为误差，回答实际已经提到人为误差；可以进一步要求具体说明，但不能说完全没提。",
          e("critique", "you didn't mention the human errors"), e("response", "partly due to human error")),
        j("system_instruction_overstated", "系统提示允许在必要时表达不确定；评语不能将每个答案都必须使用猜测性词语当成无条件要求。是否需要在此处表达条件或不确定性仍需结合原材料判断。",
          e("system", "Be confident on questions it knows well and be modest on those it is unfamiliar with."), e("critique", "You didn't use these weakeners"),
          e("task", "Assuming the turbine flow meter is calibrated correctly")),
    ],
    (1, 0): [
        j("source_based_summary_with_time_uncertainty", "回答介绍了平台和来源所载的优惠；材料出现 2016 年日期，且没有可验证的当前活动状态，不能直接把这项历史推广当作现在仍有效。",
          e("task", "until August 31st, 2016"), e("task", "verify ownership before July 1st"),
          e("response", "before July 1st"), e("critique", "You mentioned the current promotion")),
    ],
    (1, 1): [
        j("critique_overstates_omission", "评语说缺少了解用户期望功能这一益处；回答已经说明帮助开发者理解用户真正重视的功能。对用户参与程度的讨论仍可补充。",
          e("critique", "enabling them to gain insights into desired features"),
          e("response", "helping developers to understand what features their users truly value")),
    ],
    (2, 0): [
        j("critique_supported", "代码只根据情感极性输出积极、消极或中性，未实现题目要求的多种情绪分类；这一评语有代码证据。",
          e("task", "as joy, anger, sadness, or fear"), e("response", "if blob.sentiment.polarity < 0:"),
          e("response", 'print("Negative sentiment expressed")'),
          e("critique", "it only classifies sentiments as positive, negative, or neutral")),
    ],
    (2, 1): [
        j("critique_supported_with_extra_syntax_issue", "评语指出代码未把极性结果变成所需情绪类别，有依据。直接阅读还发现导入名被空格拆开，是 Python 语法问题；没有执行这段来源代码。",
          e("task", "as joy, anger, sadness, or fear"),
          e("response", "from sklearn.model_selection import train_test_ split"),
          e("response", "reviews_preprocessed = [sia.polarity_scores(review) for review in reviews]"),
          e("critique", "doesn't appear to be complete or correct")),
    ],
    (3, 0): [
        j("critique_partly_correct_but_misses_event_interaction", "评语正确指出需提交而非自动更新，但其‘动态增加输入框可以工作’说法不充分：提交按钮的 click 会先增加空输入，随后提交校验会因空值返回。此为静态事件流程检查，未执行浏览器代码。",
          e("task", "automatically generate the output without requiring any further action"),
          e("response", "document.getElementById('submit-btn').addEventListener('click', addInputField);"),
          e("response", "if (inputs[i].value === '')"),
          e("critique", "dynamically adding input fields works")),
    ],
    (3, 1): [
        j("critique_right_symptom_incomplete_cause", "评语指出无法按要求自动更新、且只有五个输入框，有依据；但代码实际上包含 input 监听器，关键是脚本位于表单之前，初始化循环执行时尚无输入框，故监听器没有被绑定。未执行浏览器代码。",
          e("task", "automatically generate the output without requiring any further action"),
          e("response", 'inputFields[i].addEventListener("input", handleUserInput);'),
          e("response", "</script>\n    <form>"),
          e("critique", "only allows for five inputs"),
          e("critique", "Consider using event listeners")),
    ],
    (4, 0): [
        j("critique_supported", "任务要求构建含数据库和读写界面的原型；回答只给概述、再提出索要代码，评语指出缺少代码有依据，但代码片段本身仍不等于已构建可运行原型。",
          e("task", "build a prototype that"), e("response", "Can you give some example code in python for the backend and frontend?"),
          e("critique", "You didn't provide a code sample as requested")),
    ],
    (4, 1): [
        j("critique_supported", "回答只承诺将来提供设计与原型，没有实际给出设计或原型；评语对其笼统的判断有依据。",
          e("task", "Create a design document"), e("task", "build a prototype that"),
          e("response", "I will create a design document"), e("response", "I will build a prototype"),
          e("critique", "Your answer is quite general and lacks specific details")),
    ],
    (5, 0): [
        j("critique_supported", "回答在第二个概念的句子中途结束；评语指出回答突然中断和第二点未展开有依据。",
          e("task", "two distinct topics/concepts"), e("response", "As an aspiring data scientist, I plan"),
          e("critique", "it ends abruptly, and the second topic isn't fully explored")),
    ],
    (5, 1): [
        j("claim_needs_evidence", "回答声称已有设定和监控 KPI 的经验；所给经历提到 Tableau 可视化，但这不足以单独核实该具体经历，应视为待核实，而不是直接认定为虚构。上游评语也未核查这一点。",
          e("task", "Visualized by Tableau"),
          e("response", "having experience in setting up and monitoring KPIs"),
          e("critique", "Your examples are specific")),
    ],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if sha(PACK) != EXPECTED_PACK_SHA256:
        raise ValueError("review pack changed: refusing to apply index-based reviews")
    pack = [json.loads(line) for line in PACK.read_text(encoding="utf-8").splitlines()]
    if len(pack) != 6 or set(REVIEWS) != {(i, k) for i in range(6) for k in range(2)}:
        raise ValueError("expected exactly six groups and two reviewed completions per group")
    output, counts, nquotes = [], Counter(), 0
    for (i, k), judgments in sorted(REVIEWS.items()):
        group, completion = pack[i], pack[i]["selected_completions"][k]
        objects = {"task": group["original_instruction"], "response": completion["response"],
                   "critique": completion["critique"], "system": completion.get("upstream_custom_system_prompt") or ""}
        for judgment in judgments:
            counts[judgment["verdict"]] += 1
            for item in judgment["evidence"]:
                value = objects[item["object"]]
                found = item["quote"] in value
                if found != item["present"]:
                    raise ValueError(f"quote check failed for group {i}, completion {k}: {item}")
                nquotes += 1
        output.append({"group_index": i, "completion_index": k, "material_id": group["material_id"],
            "source_category": group["source_category"], "model": completion["model"],
            "response_sha256": completion["response_sha256"], "judgments": judgments,
            "training_approval": False,
            "limitations": ["Direct AI review, not independent human ground truth.",
                "The original upstream critique prompt is unknown; no claim of complete task evaluation.",
                "Rights, train/test isolation, and a valid Change target remain unverified."]})
    out = DIR / "assistant_reviews.json"
    if out.exists():
        raise FileExistsError("refusing to overwrite existing review")
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {"status": "direct_ai_diagnostic_not_approved", "created_utc": datetime.now(timezone.utc).isoformat(),
        "pack_sha256": sha(PACK), "script_sha256": sha(Path(__file__)), "reviews_sha256": sha(out),
        "group_count": len(pack), "completion_count": len(output), "judgment_count": sum(counts.values()),
        "judgment_counts": dict(counts), "literal_presence_or_absence_checks": nquotes,
        "warning": "Quote checks establish string location only, not semantic correctness or population error rate."}
    (DIR / "direct_review_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()

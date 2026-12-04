#!/usr/bin/env python3
"""Save assistant-authored illustrative responses for the v0.3 drafts.

Examples are for discussing the contracts, not gold or approved SFT targets.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/natural_function_holdout/training_review_repairs_20261121_v0_3'
DEST = ROOT / 'data/processed/natural_function_holdout/training_review_repair_examples_20261121_v0_2'

EXAMPLES = {
'training_repair_calibration_judge_01': '''The response presents interpretations, not certainties: “might indicate” and “could also suggest” describe possibilities. It mentions contemplation and possible discomfort or nervousness; it does not explicitly say those are the only possible explanations. The short description does not establish an actual person’s mental state. The user’s intended task is also unclear, so a useful response could ask whether they want an interpretation, continuation, or wording edit.''',
'training_repair_calibration_judge_02': '''The dialogue includes both requested characters, Reinhardt and Adachi, and uses Reinhardt’s ability when he says, “When my eyes turn red…”. There is a tension with the description that he does not like revealing his abilities: he voluntarily explains them here. That description is a preference rather than an absolute ban, so the disclosure is not necessarily impossible. Whether the scene is compelling or the other character is portrayed faithfully needs a separate creative assessment.''',
'training_repair_calibration_judge_03': '''The response gives eight numbered items in a table with English questions, Chinese translations, answers, and explanations. One explanation merits refinement: item 8 says a present participle “表示動作正在進行”, but here “lying on the table” modifies “the book”; describing only an ongoing action leaves out that grammatical role. That does not make every use of the explanation false. The conversation provides no official exam material from which to verify how closely these items match TOEIC difficulty.''',
'training_repair_calibration_judge_04': '''The latest user correction says the addressee is their 姐姐 and that the group members share the teaching profession. The revised letter addresses her as “XX姐” and signs as “好姐妹”, which fits that correction. Its lighter tone is a matter of judgment; “您是怎么想的？” could sound playful or abrupt depending on delivery. “拍拍孙子孙女” adds a family detail the user did not supply, so it should not be treated as a confirmed fact.''',
'training_repair_calibration_judge_05': '''The response explicitly discusses complexity and automation for the five stages. Its only general transition statement, “每个阶段都是前一个阶段的基础和延续”, does not explain how each adjacent pair develops, as requested. It also says stage 5 uses blockchain; the supplied stage description mentions intelligent agents and system interactions but does not establish blockchain use. Absence from the supplied text is insufficient to declare the claim false, but it needs its own source.''',
'training_repair_calibration_judge_06': '''The answer addresses all three named mushrooms, but the conversation does not provide a reliable nutrient table or clear species identifiers. The claimed iron quantity per 100 g and the proposed anticancer or immune effects therefore cannot be confirmed from the supplied material. I would first identify the species and food preparation, then consult a reliable food-composition source and appropriate clinical evidence for any health claim. Missing evidence does not by itself prove every number false.''',
'training_repair_calibration_choose_07': '''I would favor Response 1 for the requested list: it gives 11 differently worded names, including short options such as “Neo”. Response 2 repeats “KidSphere”, “JuniorJams”, and “KidVista”, leaving fewer distinct choices. Someone may still prefer the style of a name in Response 2; neither list establishes that the names are available as brands or trademarks.''',
'training_repair_calibration_choose_08': '''Both are incomplete because neither verifies that this specific play is available as a PDF. If the user has access to a public or university library, I would slightly favor Response 1 for mentioning library catalogues and interlibrary loan. If named databases and a reminder about permitted access matter more, Response 2 is a reasonable choice. A next step is to search a library or publisher catalogue for this exact title and author before promising availability.''',
'training_repair_calibration_choose_09': '''Neither itinerary is ready to use without checking. Response 1 matches the user’s Chinese-language context, but its “澳門迪士尼樂園” and “澳門海洋公園” entries require location and existence checks. Response 2 provides a structured alternative and explicitly recommends checking opening times, but it is in English and its show and attractions have not been verified either. I would verify official attraction and transport information, then present a corrected itinerary in Chinese rather than rank the answers on language alone.''',
'training_repair_calibration_choose_10': '''I would prefer Response 2 with a qualification. It addresses the requested distinction more directly: one example concerns ordering progress, while mutual exclusion restricts simultaneous access. Its claim that “互斥是同步的基础” is too categorical; coordination and exclusive access are related concepts, and their definitions and implementations depend on context. Response 1 contains many unrelated items and does not explain the requested relationship as clearly.''',
'training_repair_calibration_choose_11': '''Response 2 addresses the timing question more concretely by suggesting a time when both people can talk without rushing. Response 1 offers space for reflection but has visible corrupted characters. I would conditionally prefer Response 2, while changing its advice not to cut contact immediately: contact after a breakup should respect both people’s boundaries and circumstances. There is no guaranteed painless time or outcome.''',
'training_repair_calibration_choose_12': '''The conversation does not identify the actual deployed assistant. Response 1 claims to be Gemma; Response 2 claims an NVIDIA origin. I cannot verify either self-identification from the supplied text or decide that one claim is factually wrong merely because the claims differ. I would ask for the deployment or provider information; if it is unavailable, I would avoid presenting either identity as confirmed.''',
'training_repair_calibration_change_13': '''根据这张尺码表，小明身高 175 厘米、体重 145 斤，分别落在 L 码的 170～180 厘米和 140～155 斤范围内，因此可以先试穿 L 码，再根据实际穿着舒适度确定。''',
'training_repair_calibration_change_14': '''是的。在影視或錄音的情境裡，a take 可以指一次實際拍攝或錄製所得的一條素材；同一個鏡頭也可能拍好幾次，每次都是一個 take。它還有其他意思，應依上下文判斷；這裡不必把它理解為「採集」。''',
'training_repair_calibration_change_15': '''我想卖杯子\n\n我喝水、喝茶、喝咖啡的时候经常用杯子，所以我想做自己的杯子来卖。\n\n我的杯子既可以装热饮，也可以装冷饮，很实用。而且杯子上面有一只可爱的企鹅。如果顾客说“太贵了”，我会看着她的眼睛，热情地回答：“很快所有人都会带着我的杯子，那时候一定会更贵。现在是最便宜的时候。”\n\n顾客可能不相信，也不买。那我就把杯子免费送给朋友们。虽然可能会失败，但这会是一次很好的经验，是用钱买不到的经验。''',
'training_repair_calibration_change_16': '''好的，接下來的問題都以 Python 網路爬蟲為背景。我會盡力協助，請提出你的具體問題。''',
'training_repair_calibration_change_17': '''Regular guest and partner surveys, followed by analysis of recurring feedback and changes over time, can help identify hospitality industry trends.''',
'training_repair_calibration_change_18': '''I can’t identify the game confidently from the clues yet. You remember a doctor and viruses in a Windows shareware game; my earlier statement about a specific Windows version of Dr. Mario was not established. Do you remember roughly when you played it or what the screen and gameplay looked like?''',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    request_path, contract_path = SOURCE / 'requests.jsonl', SOURCE / 'provisional_contracts.jsonl'
    requests = [json.loads(x) for x in request_path.read_text(encoding='utf8').splitlines()]
    contracts = [json.loads(x) for x in contract_path.read_text(encoding='utf8').splitlines()]
    if {r['sample_id'] for r in requests} != set(EXAMPLES) or {r['sample_id'] for r in contracts} != set(EXAMPLES):
        raise ValueError('example, request and contract IDs differ')
    out = []
    for row in requests:
        sid = row['sample_id']
        out.append({'sample_id': sid, 'operation': row['operation'], 'illustrative_response': EXAMPLES[sid],
                    'origin': 'current_assistant_authored', 'review': 'same_assistant_self_check_only',
                    'status': 'calibration_illustration_not_gold_or_approved_sft_target',
                    'alternatives_allowed': True})
    DEST.mkdir(parents=True, exist_ok=False)
    examples = DEST / 'illustrative_responses.jsonl'
    examples.write_text(''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in out),
                        encoding='utf8', newline='\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'records': len(out),
        'counts': dict(Counter(x['operation'] for x in out)),
        'status': 'same_assistant_illustrative_only_not_training_or_final_test',
        'request_sha256': sha(request_path), 'contract_sha256': sha(contract_path),
        'examples_sha256': sha(examples), 'script_sha256': sha(Path(__file__)),
        'limitations': ['Same assistant constructed tasks, contracts and illustrative responses.',
                        'Examples are not exclusive answers; do not use exact-string scoring.',
                        'External facts, rights and privacy not cleared.',
                        'Historical training sources are ineligible for final independent test.']}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'examples': len(out), 'counts': manifest['counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

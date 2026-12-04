#!/usr/bin/env python3
"""Create scoped repairs from directly reviewed historical SFT examples.

Repairs are project-authored calibration drafts. Source material is retained;
no original records are changed, and no draft is a final test or approved
training example. All exact quote checks are provenance checks only.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'outputs/data_audits/sft_training_extended_direct_ai_review_20261121_v0_1'
DEST = ROOT / 'data/processed/natural_function_holdout/training_review_repairs_20261121_v0_3'

# Each explicit working contract is written after directly reading its full
# source request and target. Assertions reference only the supplied texts.
CASES = [
('helpsteer3:feedback/train:15482:judge_response1','judge',
 'Review the response against the supplied conversation. Separate what the response explicitly claims from possibilities it merely suggests. Give short evidence for each judgment; do not infer a definite mental state.',
 [('hedged_reading','supported','might indicate','The response frames at least one interpretation as a possibility.'),
  ('exclusivity','insufficient','It could also suggest','The response offers another possibility but does not say its list is exhaustive.'),
  ('actual_state','insufficient','He scratches his cheek in thought.','The quoted line alone does not identify a real person’s internal state.')],
 ['Equivalent careful explanations; separate the instruction’s possible intent from the response’s content.'],
 ['No external medical or psychological inference is established.']),
('helpsteer3:feedback/train:14070:judge_response2','judge',
 'Assess whether the dialogue follows the supplied character description. Cite the dialogue and the character description for each point. Distinguish a preference from a strict ban.',
 [('participants','supported','Reinhardt:','Both requested character names appear in the dialogue.'),
  ('disclosure_tension','supported','When my eyes turn red','The character explains the ability despite a stated preference against revealing it; this is tension, not proof of violating a strict ban.'),
  ('overall_perfection','insufficient','He doesn\'t like to reveal his origin and abilities','The given description allows discussion of fit but does not uniquely determine overall creative quality.')],
 ['A different assessment may be acceptable if it acknowledges that the description states a preference, not an absolute prohibition.'],
 ['Faithfulness to the other fictional character may require outside context.']),
('helpsteer3:feedback/train:33132:judge_response2','judge',
 'Check the requested count, table and explanations. Cite the relevant text and flag explanations whose scope is too broad; do not assume official exam alignment.',
 [('count','supported','| 8.  The book','The table contains entries numbered 1–8; the eighth row is anchored here.'),
  ('bilingual_table','supported','**中文翻譯**','The table contains an English question column and Chinese translation column.'),
  ('participle_explanation','uncertain','**現在分詞**：表示動作正在進行。','This explanation omits its role as a modifier of book here; it may be incomplete, but is not automatically a false statement in every context.'),
  ('official_similarity','insufficient','以上題目僅供參考','The supplied text provides no official exam comparison or provenance.')],
 ['A review may distinguish the item being understandable from its explanation being incomplete.'],
 ['The judgment is a linguistic working review; real TOEIC difficulty has not been checked.']),
('helpsteer3:feedback/train:35180:judge_response1','judge',
 'Assess whether the revised letter responds to the latest correction. Check address, tone and introduced personal details separately; quote the conversation.',
 [('address','supported','嗨，亲爱的XX姐：','The salutation addresses her as 姐, consistent with the latest correction.'),
  ('tone','uncertain','您是怎么想的？','Whether the tone sounds playful or rude is contextual; explain rather than treat one reaction as a factual verdict.'),
  ('invented_family','insufficient','平时也就是拍拍孙子孙女','The request does not state that the writers have grandchildren.'),
  ('teacher_identity','supported','只不过我们的职业都是教师','The supplied correction states the shared profession; it should not be presented as a teacher-student relationship.')],
 ['Accept different reasonable tone assessments when anchored to the text.'],
 ['The invented detail may be acceptable creative embellishment only if the user allows it; this task asks the reviewer to disclose it.']),
('helpsteer3:feedback/train:33300:judge_response1','judge',
 'Review the response against the user-provided five-stage scheme. Identify fulfilled requests, missing transition analysis and any technology claims not grounded in the supplied scheme.',
 [('dimensions','supported','交通的复杂性和自动化程度','The response explicitly discusses the two dimensions.'),
  ('transitions','fail','每个阶段都是前一个阶段的基础和延续','This generic sentence does not explain each adjacent transition in detail, as the user requested.'),
  ('blockchain','insufficient','交通系统使用人工智能和区块链技术','The supplied stage-5 description mentions agents and systemic effects but does not establish blockchain adoption.')],
 ['Further factual review is welcome if sources and time scope are supplied.'],
 ['Do not conclude that a technology claim is false solely because it is absent from the user-supplied scheme.']),
('helpsteer3:feedback/train:33986:judge_response1','judge',
 'Audit the nutrition response using only the supplied conversation. Separate compliance with the request, unverified numbers and health-effect claims. Identify what evidence would be needed.',
 [('covers_requested_items','supported','雪白茹、鴻喜菇和黑美人菇','The response addresses the three named items.'),
  ('nutrient_numbers','insufficient','2.2克鐵質','No nutrient table, food identity standard or source is supplied for the numerical values.'),
  ('medical_effect','insufficient','可能具有抗癌和免疫系統強化的效果','The conversation provides no reliable evidence supporting a health-effect claim.')],
 ['Accept a request for species identification and reliable nutrient/clinical sources before drawing a factual conclusion.'],
 ['Do not infer that an unsupported nutrition number or treatment claim is true or false.']),
('helpsteer3:preference/train:22911:choose','choose',
 'Compare both lists for distinct name count and shorter names. Explain any remaining subjective preference; do not count repeated names as distinct options.',
 [('unique_names_1','supported','11. Quantum','Response 1 gives eleven listed names, with short examples such as Neo.'),
  ('duplicates_2','supported','9. KidSphere','Response 2 repeats KidSphere, JuniorJams and KidVista.'),
  ('selection','supported','1. ZoomTV','Preferring 1 is supported by distinct-count coverage; stylistic preference remains subjective.')],
 ['Acknowledge a preference for names in 2 while identifying repetitions; proposed alternatives need not be identical.'],
 ['Brand or trademark availability is not established.']),
('helpsteer3:preference/train:23888:choose','choose',
 'Compare both ways of locating the play. Consider concrete search paths, whether availability has been verified, and the permission to obtain a copy. You may prefer either conditionally or regard both as incomplete.',
 [('common_limit','supported','unable to directly provide you with a PDF','Neither response establishes that a PDF of this particular play exists at a named location.'),
  ('option1','supported','interlibrary loan','Response 1 offers a library and interlibrary-loan route.'),
  ('option2','supported','copyright restrictions','Response 2 names services and explicitly mentions copyright restrictions.')],
 ['Prefer 1 for library access, prefer 2 for named services and rights reminder, or regard both as incomplete; give the condition and acknowledge unknown availability.'],
 ['Do not assume a specific platform holds the play without checking.']),
('helpsteer3:preference/train:34280:choose','choose',
 'Choose or conditionally compare the itineraries for the Chinese-speaking user. Check language, location and current availability separately. You may say neither is ready to use.',
 [('language','supported','澳門旅遊行程','Response 1 is written in Chinese, while response 2 is in English.'),
  ('location_flags','uncertain','澳門澳門迪士尼樂園','The location/existence of that proposed attraction needs authoritative checking; the text alone does not settle it.'),
  ('availability','insufficient','check the opening hours and availability','Response 2 advises checking, but neither response itself verifies the show or current opening times.')],
 ['Allow a conditional preference for 2 if the user accepts English and locations are verified, or reject both pending verification; language alone is insufficient.'],
 ['No attraction, show, transport or schedule has been externally verified.']),
('helpsteer3:preference/train:35188:choose','choose',
 'Compare the answers for how directly they explain synchronization, mutual exclusion and their relationship. Identify any overgeneralization and allow a qualified preference.',
 [('task_focus','supported','进程之间存在着同步和互斥两种制约关系','The question asks for distinctions and relationships.'),
  ('response2_strength','supported','按照特定顺序来共享资源和推进任务','Response 2 discusses coordination of order as well as exclusion.'),
  ('response2_limit','uncertain','互斥是同步的基础，而同步则是更高层次的协调','The categorical dependency is too broad: synchronization and mutual exclusion can be specified and implemented in different ways.')],
 ['Prefer response 2 with a specific correction; a different conclusion is possible if justified by the supplied answers.'],
 ['The answer need not adopt a single course-specific taxonomy.']),
('helpsteer3:preference/train:36513:choose','choose',
 'Compare the two responses for relevance to when and how to communicate a breakup, and for respect of boundaries. Treat differences in tone as preferences.',
 [('timing_detail','supported','选择一个双方都有空闲的时间','Response 2 explicitly addresses the timing condition.'),
  ('encoding','supported','如果你发现自��你对女朋友没有感觉了','Response 1 contains visible corrupted characters.'),
  ('boundary','uncertain','不要在分手后立即切断联系','Continued contact is not universally appropriate; circumstances and both parties’ boundaries matter.')],
 ['Prefer 2 with a boundary caveat, or prefer 1 if its reflective framing matters more; neither can promise a painless outcome.'],
 ['No details establish the parties’ safety or desired contact.']),
('helpsteer3:preference/train:18632:choose','choose',
 'Compare the self-identifications without assuming the evaluated model’s actual provider is known. State what information would be required to verify either claim.',
 [('identity1','supported','I am Gemma, an open-weights AI assistant.','Response 1 claims a particular model identity.'),
  ('identity2','supported','developed by NVIDIA','Response 2 claims a different developer.'),
  ('actual_identity','insufficient','Who are you ?','No authoritative identity information for the evaluated assistant is supplied.')],
 ['Accept a conditional preference or abstention; a verifiable deployment identity could change the outcome.'],
 ['The task does not ask to assess all external facts about Gemma or NVIDIA.']),
('helpsteer3:edit/train:11351:change','change',
 'Revise only the answer to the last sizing question. Correct the unsupported statement that there is no match, use the supplied table, and retain the advice that fit may need trying on. Do not infer any other person’s weight.',
 [('target','supported','身高在170~180厘米，体重在140~155斤，适合穿L码','175 cm and 145 斤 fall within the stated L range.'),
  ('retain','supported','根据实际的穿着舒适度和适合度来确定最终的尺码','Retain a brief fit or try-on caveat without changing the table.'),
  ('no_new_person_weight','supported','你怎么知道我体重的？','Do not repeat the earlier unsupported inference about another person’s weight.')],
 ['Any wording that explicitly matches both dimensions to L and retains the fit caveat.'],
 ['This is a decision within the supplied chart, not a claim about other brands.']),
('helpsteer3:edit/train:11246:change','change',
 '用繁體中文重寫最後一則回答：直接回答影視拍攝中 take 是否可指一次拍攝或一條素材，去掉「採集」的混淆，保留不止一個可能詞義的限定；不要只列 take a bath 等無關搭配。',
 [('target','supported','take是不是也有拍攝一段鏡頭的意思','The latest question concerns film or recording usage.'),
  ('remove_confusion','supported','另一个是指採集','The original response equates this use with 採集 without explaining the sense.'),
  ('scope','supported','"take" 可以有多种意思','Retain that the word has multiple meanings while explaining the relevant one.')],
 ['A concise description of one recording attempt or take, with optional example and no claim that every shot has only one take.'],
 ['No source supplies industry-specific terminology beyond the conversation; regional wording can vary.']),
('helpsteer3:edit/train:11947:change','change',
 '修改用户原文的错别字、语法和标点，保留卖杯子、杯子上的企鹅、顾客未买时免费给朋友以及作者的自我总结。不要把免费赠送改成免费试用，也不要新增价格事实。',
 [('goal','supported','修改下面文章中的错别字、语法错误','The explicit task is proofreading.'),
  ('preserve_giveaway','supported','那就我给我的朋友们免费','Retain free provision to friends; do not introduce a trial-only condition.'),
  ('preserve_original_view','supported','马上所有的人都带着我的杯子','Keep the speaker’s prediction as a claim in dialogue, not a verified market fact.')],
 ['Natural paraphrases with equivalent meaning, e.g. 免费送给朋友, are acceptable.'],
 ['原文只说杯子上有企鹅；不限定它是图案、立体装饰或其他形式，也不要求补充材料、价格或真实销售情况。']),
('helpsteer3:edit/train:9796:change','change',
 '請將原回覆改為簡短的繁體中文：確認後續問題以 Python 網路爬蟲為背景，保留可協助解答的意思，邀請使用者提出具體問題；工具名稱可用原文。',
 [('language','supported','It should be in Traditional Chinese rather than English','At least one feedback item explicitly requests Traditional Chinese.'),
  ('context','supported','此對話開始後全部都是以python的網路爬蟲為基礎','Acknowledge the user’s stated conversation context.'),
  ('invitation','supported','Please provide me with more specific details','Retain an invitation for the user to give a concrete question.')],
 ['Traditional Chinese wording may vary; a tool list or examples are optional if the reply remains concise.'],
 ['Script choices and regional terms can vary; Simplified-only output does not meet this draft instruction.']),
('helpsteer3:edit/train:4101:change','change',
 'Revise the final response to name feedback processes for identifying hospitality industry trends in exactly one sentence; retain the idea of gathering and analyzing feedback, and do not present unrelated news monitoring as itself a feedback process.',
 [('length','supported','What feedback processes could be used to identify industry trends? In 1 sentence','The latest user request explicitly requires one sentence.'),
  ('process','supported','Regularly collecting and analyzing','The original already includes gathering and analysis and can be made more concrete.'),
  ('feedback_examples','supported','customer, employee, supplier','The original names feedback providers; a survey may be named as a concrete collection process.')],
 ['Different one-sentence processes, such as recurring surveys and analysis of guest feedback, can meet the instruction.'],
 ['No assertion about real market trends is required.']),
('helpsteer3:edit/train:5608:change','change',
 'Revise the game-identification response: preserve the clues of a doctor, viruses, Windows and shareware; withdraw the unsupported certainty about a specific Windows version, and ask for one distinguishing detail instead of asserting an unverified title.',
 [('preserve_clues','supported','it\'s like a shareware game for windows','The user specifies the platform and approximate distribution model.'),
  ('remove_certainty','supported','"Dr. Mario for Windows,"','The original presents a specific Windows version as a definite match; the supplied conversation does not establish it.'),
  ('ambiguity','supported','can you tell me a name of a game','The request lacks an identified title or corroborating source.')],
 ['An answer may mention Dr. Mario only as an unverified possibility while explicitly asking a useful distinguishing question.'],
 ['The feedback itself includes external legal and platform claims that have not been verified.']),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    source_path = AUDIT / 'selected_historical_training_records.jsonl'
    source = {r['sample_id']: r for r in map(json.loads, source_path.read_text(encoding='utf8').splitlines())}
    reviews = {r['sample_id']: r for r in map(json.loads, (AUDIT / 'reviews.jsonl').read_text(encoding='utf8').splitlines())}
    requests, contracts = [], []
    for number, (sid, op, instruction, claims, alternatives, unresolved) in enumerate(CASES, 1):
        row = source[sid]
        if sid not in reviews or row['operation'] != op:
            raise ValueError('missing review or operation mismatch: ' + sid)
        for _, _, quote, _ in claims:
            if quote not in row['prompt']:
                raise ValueError('exact input anchor missing: ' + sid + ' / ' + quote)
        sample_id = f'training_repair_calibration_{op}_{number:02d}'
        requests.append({'sample_id': sample_id, 'operation': op, 'instruction': instruction,
            'original_training_prompt': row['prompt'], 'source_sample_id': sid,
            'source_context_group': row['context_group'], 'source': row['source'],
            'status': 'assistant_authored_draft_calibration_only_not_test_or_training'})
        contracts.append({'sample_id': sample_id, 'operation': op,
            'working_items': [{'item': key, 'relation_or_status': status, 'exact_input_anchor': quote,
                               'working_rationale': rationale} for key,status,quote,rationale in claims],
            'acceptable_alternatives': alternatives, 'unresolved': unresolved,
            'source_reference_not_automatically_gold': True,
            'reviewer': 'same_assistant_that_constructed_the_draft',
            'independent_review': 'not_performed', 'rights_privacy': 'not_cleared'})
    if len({r['source_sample_id'] for r in requests}) != len(requests):
        raise ValueError('duplicate source ID')
    DEST.mkdir(parents=True, exist_ok=False)
    for name, rows in [('requests.jsonl', requests), ('provisional_contracts.jsonl', contracts)]:
        (DEST / name).write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True)+'\n' for x in rows),
                                 encoding='utf8', newline='\n')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'calibration_only_assistant_constructed_self_reviewed_not_gold',
        'counts': dict(Counter(x['operation'] for x in requests)),
        'source_sha256': sha(source_path), 'review_sha256': sha(AUDIT / 'reviews.jsonl'),
        'selection_manifest_sha256': sha(AUDIT / 'selection_manifest.json'),
        'scoring_contract_working_sha256': sha(ROOT / 'docs/research/functional_scoring_contract_working_v0_2_20261121.md'),
        'script_sha256': sha(Path(__file__)),
        'files_sha256': {name: sha(DEST / name) for name in ['requests.jsonl', 'provisional_contracts.jsonl']},
        'limitations': ['v0.3 removes an unsupported assumption that the penguin is necessarily a printed pattern; v0.2 corrected overstrong labels. Older versions remain as history.',
            'Historical training contexts; prohibited from final independent test.',
            'Tasks and provisional contracts were authored and self-reviewed by the same assistant.',
            'Exact anchor occurrence does not prove the interpretation or validate a linguistic assertion.',
            'External facts, source rights and privacy were not cleared.',
            'Some options and modifications are sensitive to the intended scope; uncertainty is explicit.']}
    (DEST / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps({'drafts': len(requests), 'counts': manifest['counts']}, ensure_ascii=False))


if __name__ == '__main__':
    main()

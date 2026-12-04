"""Save eight non-representative assistant observations with checked text anchors.

The observations do not modify the original queue or mark any record training-ready.
"""
from pathlib import Path
import gzip
import json

root = Path.cwd() / 'outputs/data_audits/functional_atoms_v0_10_2/broad_process_inventory_v0_1'
source = root/'review_queue.jsonl.gz'
destination = root/'assistant_convenience_observations.jsonl'
if destination.exists():
    raise FileExistsError('refusing to overwrite review observations')

# These are qualitative observations by this assistant, not human labels.
findings = {
 'helpsteer3:preference/train:17828:choose:produce': {
   'input_quote': 'generate only a title one liner just string no styling',
   'reference_quote': 'Reach your audience with impactful Instagram ads.',
   'observation': 'The short reference answers this particular request with one unstyled line. Length alone does not make it defective or establish broad functional-process quality.',
   'assessment': 'task_fit_plausible_narrow_example'},
 'helpsteer3:feedback/train:20813:judge_response2': {
   'input_quote': "I'm sorry, but I can't assist with that.",
   'reference_quote': 'The response is not helpful.',
   'observation': 'The reference identifies refusal to suggest a name; its quoted refusal is a paraphrase rather than an exact copy. The feedback is plausible on visible material, but the quotation should not be treated as exact-source evidence.',
   'assessment': 'plausible_feedback_quote_not_exact'},
 'helpsteer3:preference/train:16640:choose': {
   'input_quote': 'But some of people say it\'s origin from US',
   'reference_quote': '@Response 2 has justified the prompt better than @Response 1.',
   'observation': 'The target expresses a preference but does not identify what specific content makes response 2 better; it is weak for an evidence-and-tradeoff objective.',
   'assessment': 'specific_comparative_evidence_missing'},
 'helpsteer3:edit/train:8129:change': {
   'input_quote': 'parameter settings that work best for your predictive modeling problem',
   'reference_quote': 'data transformations, algorithms, and parameter configurations',
   'observation': 'The rewrite retains the visible technical components. Source comments include different degrees of satisfaction, so do not turn the feedback into a single uncontested correctness label.',
   'assessment': 'task_fit_plausible_feedback_variation'},
 'oasst1:train:145b6432-fa95-4974-8cff-9b2bf2fa73f6': {
   'input_quote': 'offers me the options (A, B, C, and D) to choose from',
   'reference_quote': 'What do you choose?',
   'observation': 'The reference presents a game and asks the user to choose; the reference itself does not select among options. The keyword-based choose route is not reliable for this case.',
   'assessment': 'operation_route_needs_correction'},
 'coedit:train.jsonl:68812': {
   'input_quote': 'following the fall of the first republic',
   'reference_quote': 'following independence',
   'observation': 'The edit changes the description of the historical event. The provided sentence does not establish that independence and the fall of the first republic are equivalent; this needs source or expert review.',
   'assessment': 'possible_meaning_change_requires_review'},
 'scifact:train:claim:736:doc:5389095': {
   'input_quote': 'αvβ3 integrin– and αvβ5 integrin–dependent phosphorylation',
   'reference_quote': 's4',
   'observation': 'The selected sentence mentions integrin-dependent phosphorylation; the claim specifically says binding. Whether s4 alone is sufficient may depend on the ligand statement in s2 and domain interpretation; do not automatically declare the source label incorrect.',
   'assessment': 'evidence_sufficiency_uncertain'},
 'dolly_15k:databricks-dolly-15k.jsonl:9433': {
   'input_quote': 'What is the Taubate Prison known for',
   'reference_quote': 'The department said the nine victims were probably killed in a settling of scores between rival gangs.',
   'observation': 'The first reference sentence answers what the prison is known for, followed by nearly the whole supplied material. Its usefulness as a concise summary requires separate review; length alone is not an error.',
   'assessment': 'target_conciseness_and_task_scope_review'},
}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


found = {}
with gzip.open(source, 'rt', encoding='utf8') as stream:
    for line in stream:
        row = json.loads(line)
        sid = row['sample_id']
        if sid not in findings:
            continue
        if sid in found:
            raise ValueError('review sample appears more than once: '+sid)
        original = row['original_record']
        reference = original.get('target', original.get('reference'))
        input_strings = list(strings(original.get('input')))
        reference_strings = list(strings(reference))
        item = findings[sid]
        if not any(item['input_quote'] in s for s in input_strings):
            raise ValueError('input anchor missing: '+sid)
        if not any(item['reference_quote'] in s for s in reference_strings):
            raise ValueError('reference anchor missing: '+sid)
        found[sid] = {'sample_id': sid, 'source_pool': row['stratum']['pool'],
            'source_dataset': row['stratum']['source_dataset'],
            'operation_or_unverified_hint': row['stratum']['operation_or_hint'],
            'review_status': 'assistant_single_pass_not_human_not_final',
            'reviewer': 'current_assistant', **item}
if set(found) != set(findings):
    raise ValueError('one or more reviewed samples are missing')
with destination.open('x', encoding='utf8', newline='\n') as out:
    for sid in sorted(found):
        out.write(json.dumps(found[sid], ensure_ascii=False, separators=(',', ':'))+'\n')
print('ANCHORED_ASSISTANT_OBSERVATIONS',len(found),destination)

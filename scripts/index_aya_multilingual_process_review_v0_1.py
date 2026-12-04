#!/usr/bin/env python3
"""Index multilingual Judge/Choose cues without exporting source text.

The resulting IDs are retrieval leads only, not operation labels, training
examples, verified languages, approved references, or privacy clearance.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/functional_atoms_scale/v0.6'
SOURCE_REL = 'auxiliary/aya_multilingual_unclassified.jsonl'
DEST = ROOT / 'data/processed/gradient_process_candidates/v0.11_aya_multilingual_review_index'
STAGE = DEST.with_name(DEST.name + '.partial')

# Terms are explicitly limited to supported languages and are not classifiers.
TERMS = {
    'eng': {'judge': r'\b(?:judge|assess|evaluate|review|audit|check|verify|critique)\b',
            'choose': r'\b(?:choose|decide|select|compare|weigh|recommend|trade[ -]?offs?)\b'},
    'zho': {'judge': r'核对|审核|审查|判断|评估|检查|验证|批判',
            'choose': r'选择|取舍|比较|对比|权衡|挑选|推荐'},
    'spa': {'judge': r'\b(?:evaluar|evalúa|evalúe|revisar|revisa|verificar|verifica|juzgar|juzga)\b',
            'choose': r'\b(?:elegir|elige|seleccionar|selecciona|comparar|compara|decidir|decide)\b'},
    'por': {'judge': r'\b(?:avaliar|avalie|avalia|revisar|revise|verificar|verifique|julgar|julgue)\b',
            'choose': r'\b(?:escolher|escolha|selecionar|selecione|comparar|compare|decidir|decida)\b'},
    'fra': {'judge': r'\b(?:évaluer|évaluez|vérifier|vérifiez|examiner|examinez|juger|jugez)\b',
            'choose': r'\b(?:choisir|choisissez|sélectionner|sélectionnez|comparer|comparez|décider|décidez)\b'},
    'deu': {'judge': r'\b(?:beurteilen|beurteile|bewerten|bewerte|überprüfen|überprüfe|prüfen|prüfe)\b',
            'choose': r'\b(?:wählen|wähle|auswählen|vergleichen|vergleiche|entscheiden|entscheide)\b'},
    'rus': {'judge': r'\b(?:оцените|оценить|проверьте|проверить|проанализируйте)\b',
            'choose': r'\b(?:выберите|выбрать|сравните|сравнить|решите)\b'},
    'jpn': {'judge': r'評価|検証|確認|審査|判断', 'choose': r'選択|選ん|比較|決定'},
    'kor': {'judge': r'평가|검토|검증|판단|확인', 'choose': r'선택|비교|고르|결정'},
    'arb': {'judge': r'تقييم|قيّم|تحقق|راجع|حكم', 'choose': r'اختر|اختيار|قارن|مقارنة|قرر'},
}
PATTERNS = {lang: {op: re.compile(pattern, re.IGNORECASE) for op, pattern in values.items()}
            for lang, values in TERMS.items()}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    if DEST.exists() or STAGE.exists():
        raise FileExistsError('destination or staging already exists')
    manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf8'))
    source = SOURCE / SOURCE_REL
    if sha(source) != manifest['artifacts_sha256'][SOURCE_REL]:
        raise ValueError('source hash mismatch')
    counts, by_language, by_route, annotation = Counter(), Counter(), Counter(), Counter()
    rows = []
    with source.open(encoding='utf8') as f:
        for line in f:
            item = json.loads(line)
            counts['all_source_rows'] += 1
            if item.get('candidate_split') != 'candidate_train':
                continue
            counts['candidate_train_rows'] += 1
            lang = item.get('language_code')
            by_language[str(lang)] += 1
            text = item.get('input')
            if lang not in PATTERNS or not isinstance(text, str):
                continue
            counts['train_rows_with_supported_language_rules'] += 1
            cues = [op for op, regex in PATTERNS[lang].items() if regex.search(text)]
            if not cues:
                continue
            counts['candidate_lead_rows'] += 1
            for op in cues:
                by_route[lang + '/' + op] += 1
            annotation[str(item.get('annotation_type'))] += 1
            rows.append({'sample_id': item['sample_id'], 'source_group': item['group_key'],
                         'declared_language_code': lang, 'annotation_type': item.get('annotation_type'),
                         'route_cues_not_labels': cues,
                         'status': 'unreviewed_not_trainable_project_overlap_unresolved'})
    expected = sum(int(v) for k, v in manifest['counts']['auxiliary_aya']['by_split_language'].items()
                   if k.startswith('candidate_train/'))
    if counts['candidate_train_rows'] != expected:
        raise ValueError('candidate train inventory mismatch')
    STAGE.mkdir(parents=True)
    file = STAGE / 'review_lead_ids.jsonl.gz'
    with file.open('wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding='utf8', newline='\n') as out:
                for item in rows:
                    out.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
    result = {
        'status': 'multilingual_keyword_retrieval_index_only_not_a_training_dataset',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'script_sha256': sha(Path(__file__)),
        'source_manifest_sha256': sha(SOURCE / 'manifest.json'),
        'source_file_sha256': sha(source),
        'counts': dict(sorted(counts.items())),
        'source_train_rows_by_declared_language': dict(sorted(by_language.items())),
        'retrieval_cues_by_declared_language_and_operation_overlapping': dict(sorted(by_route.items())),
        'retrieval_leads_by_original_annotation_type': dict(sorted(annotation.items())),
        'index': {'file': file.name, 'rows': len(rows), 'sha256': sha(file)},
        'limitations': [
            'Only ten manually specified language-code rule sets were searched; all others remain unindexed, not irrelevant.',
            'Keywords have false positives and false negatives; no source prompt or answer has been semantically assessed.',
            'Language and annotation fields are original source metadata, not independently verified.',
            'Only source candidate_train rows were indexed; project validation/test overlap remains unresolved.',
            'Index contains IDs and source groups, not prompt, answer, matched string or sensitivity clearance.',
            'Source license and component rights, original references, privacy and grouping all need review before use.',
        ],
    }
    (STAGE / 'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    STAGE.rename(DEST)
    print('AYA_INDEX_COMPLETE', json.dumps({'counts': result['counts'], 'routes': result['retrieval_cues_by_declared_language_and_operation_overlapping']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

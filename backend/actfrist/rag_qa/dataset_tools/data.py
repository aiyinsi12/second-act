"""Validated classification records, atomic JSON and leakage-aware partitions."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import unicodedata

LABELS = ('通用知识', '专业咨询')


def query_key(text):
    normalized = unicodedata.normalize('NFKC', text).casefold()
    return ''.join(character for character in normalized if character.isalnum())


def record(query, label_id, source, group_id):
    query = ' '.join(query.split())
    if not 6 <= len(query) <= 256 or len(query_key(query)) < 4:
        raise ValueError('查询长度必须为6至256字符。')
    return {'id': hashlib.sha256(query_key(query).encode()).hexdigest()[:24],
            'query': query, 'label': LABELS[label_id], 'label_id': label_id,
            'source': source, 'group_id': group_id, 'reviewed': False}


def validate_records(rows, allow_empty=False):
    if not isinstance(rows, list) or (not rows and not allow_empty):
        raise ValueError('数据集必须是非空记录列表。')
    seen, groups = set(), {}
    for row in rows:
        if not isinstance(row, dict) or type(row.get('label_id')) is not int or row['label_id'] not in (0, 1):
            raise ValueError('数据集label_id必须为0或1。')
        if row.get('label') != LABELS[row['label_id']]:
            raise ValueError('数据集label与label_id不一致。')
        query, group = row.get('query'), row.get('group_id')
        if (not isinstance(query, str) or not 6 <= len(query) <= 256 or len(query_key(query)) < 4
                or not isinstance(group, str) or not group.strip()
                or row.get('source') not in ('rule', 'model') or type(row.get('reviewed')) is not bool):
            raise ValueError('数据集记录字段不合法。')
        key = query_key(query)
        if key in seen:
            raise ValueError('数据集存在归一化重复问题。')
        if group in groups and groups[group] != row['label_id']:
            raise ValueError('同一问题族包含冲突标签。')
        seen.add(key)
        groups[group] = row['label_id']
    return rows


def split_records(rows, seed=42):
    validate_records(rows)
    result = {'train': [], 'validation': [], 'test': []}
    rng = random.Random(seed)
    for label_id in (0, 1):
        groups = defaultdict(list)
        for row in rows:
            if row['label_id'] == label_id:
                groups[row['group_id']].append(row)
        names = sorted(groups)
        if len(names) < 3:
            raise ValueError('每类至少需要三个独立问题族以划分训练、验证和测试集。')
        rng.shuffle(names)
        holdout = max(1, len(names) // 10)
        partitions = (names[:-2 * holdout], names[-2 * holdout:-holdout], names[-holdout:])
        for part, chosen in zip(result, partitions):
            for name in chosen:
                result[part].extend(groups[name])
    for values in result.values():
        rng.shuffle(values)
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def export_dataset(directory, rows, seed):
    parts = split_records(rows, seed)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    files = {'dataset': shuffled, **parts}
    for name, values in files.items():
        atomic_json(directory / (name + '.json'), values)
    manifest = {'total': len(rows), 'labels': dict(Counter(row['label'] for row in rows)),
                'sources': dict(Counter(row['source'] for row in rows)), 'seed': seed,
                'reviewed': sum(row['reviewed'] for row in rows),
                'split_policy': 'stratified label; topic-family groups; target group ratio 80/10/10',
                'splits': {name: {'rows': len(values), 'labels': dict(Counter(row['label'] for row in values)),
                                 'groups': len({row['group_id'] for row in values})}
                           for name, values in parts.items()},
                'sha256': {name + '.json': hashlib.sha256((directory / (name + '.json')).read_bytes()).hexdigest()
                           for name in files}}
    atomic_json(directory / 'manifest.json', manifest)
    return manifest

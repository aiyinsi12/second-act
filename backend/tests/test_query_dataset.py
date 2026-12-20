"""Offline dataset contracts: count, leakage, bounded failures and resumable output."""
import asyncio
import importlib
import json
from pathlib import Path

import pytest


def modules():
    data = importlib.import_module('actfrist.rag_qa.dataset_tools.data')
    generate = importlib.import_module('actfrist.rag_qa.dataset_tools.generate')
    return data, generate


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def test_rule_dataset_has_exact_balanced_6000_unique_rows_and_reproducible_splits(tmp_path):
    data, generate = modules()
    for name in ('a', 'b'):
        config = generate.GenerationConfig(total=6000, mode='rule', seed=17)
        asyncio.run(generate.generate_dataset(tmp_path / name, config))
    rows = read(tmp_path / 'a/dataset.json')
    assert len(rows) == 6000
    assert sum(row['label'] == '通用知识' and row['label_id'] == 0 for row in rows) == 3000
    assert sum(row['label'] == '专业咨询' and row['label_id'] == 1 for row in rows) == 3000
    assert len({data.query_key(row['query']) for row in rows}) == 6000
    assert all(row['source'] == 'rule' and row['reviewed'] is False for row in rows)
    for filename in ('dataset.json', 'train.json', 'validation.json', 'test.json'):
        assert read(tmp_path / 'a' / filename) == read(tmp_path / 'b' / filename)
    parts = [read(tmp_path / 'a' / f'{name}.json') for name in ('train', 'validation', 'test')]
    assert sum(map(len, parts)) == 6000
    for i, left in enumerate(parts):
        assert {row['label_id'] for row in left} == {0, 1}
        for right in parts[i + 1:]:
            assert not ({row['group_id'] for row in left} & {row['group_id'] for row in right})


def test_chinese_duplicate_key_ignores_spacing_punctuation_width_and_case():
    data, _ = modules()
    assert data.query_key(' 请解释 Ｐｙｔｈｏｎ 的列表？ ') == data.query_key('请解释python的列表。')
    assert data.query_key('资料第1页') != data.query_key('资料第2页')


def test_model_json_lines_are_accepted_but_prose_is_not_treated_as_queries():
    _, generate = modules()
    raw = '["能否根据我上传的讲义整理Git复习大纲？"]\n["请根据这份讲义梳理Git知识点。"]'
    assert generate.parse_queries(raw) == ['能否根据我上传的讲义整理Git复习大纲？', '请根据这份讲义梳理Git知识点。']
    with pytest.raises(ValueError):
        generate.parse_queries('["什么是计算机网络？"]\n以上就是生成结果。')


@pytest.mark.parametrize('total,mode', [(0, 'rule'), (25, 'rule'), (26, 'hybrid'), (20, 'rule')])
def test_invalid_sample_counts_are_rejected_without_truncating(total, mode, tmp_path):
    _, generate = modules()
    with pytest.raises(ValueError):
        asyncio.run(generate.generate_dataset(tmp_path / 'out', generate.GenerationConfig(total=total, mode=mode)))


def test_request_larger_than_finite_rule_pool_fails_instead_of_looping():
    rules = importlib.import_module('actfrist.rag_qa.dataset_tools.rules')
    with pytest.raises(ValueError, match='候选'):
        rules.rule_samples(1, 1_000_000, seed=1)


def test_model_failure_keeps_rules_and_resume_completes_exact_source_quotas(tmp_path):
    data, generate = modules()
    config = generate.GenerationConfig(total=40, mode='hybrid', seed=9, model='test-model')

    async def broken(prompt):
        raise TimeoutError('do-not-persist-provider-secret')

    with pytest.raises(generate.GenerationIncomplete):
        asyncio.run(generate.generate_dataset(tmp_path, config, invoke=broken, max_attempts=1, delay=0))
    checkpoint = read(tmp_path / 'checkpoint.json')
    assert len(checkpoint['records']) == 20
    assert not (tmp_path / 'dataset.json').exists()
    assert 'do-not-persist-provider-secret' not in (tmp_path / 'checkpoint.json').read_text(encoding='utf-8')

    async def completing(prompt):
        prefix = '依据学习资料解释概念' if '类别：专业咨询' in prompt else '解释一个通用科学概念'
        return json.dumps([f'{prefix}的不同提问方式{i}是什么？' for i in range(30)], ensure_ascii=False)

    asyncio.run(generate.generate_dataset(tmp_path, config, invoke=completing, resume=True, delay=0))
    rows = read(tmp_path / 'dataset.json')
    assert len(rows) == 40 and len({data.query_key(row['query']) for row in rows}) == 40
    assert {(label, source): sum(r['label_id'] == label and r['source'] == source for r in rows)
            for label in (0, 1) for source in ('rule', 'model')} == {
                (0, 'rule'): 10, (1, 'rule'): 10, (0, 'model'): 10, (1, 'model'): 10}
    old_bytes = (tmp_path / 'dataset.json').read_bytes()
    asyncio.run(generate.generate_dataset(tmp_path, config, resume=True))
    assert (tmp_path / 'dataset.json').read_bytes() == old_bytes


@pytest.mark.parametrize('response', ['not json', '[]', '[1,2]', '["只有一个重复的问题？"]'])
def test_invalid_or_repeated_model_output_stops_at_attempt_budget(tmp_path, response):
    _, generate = modules()
    calls = []

    async def invoke(prompt):
        calls.append(prompt)
        return response

    with pytest.raises(generate.GenerationIncomplete):
        asyncio.run(generate.generate_dataset(tmp_path, generate.GenerationConfig(total=24, mode='hybrid'),
                                              invoke=invoke, max_attempts=2, delay=0))
    assert len(calls) == 2
    assert (tmp_path / 'checkpoint.json').exists()
    assert not (tmp_path / 'dataset.json').exists()


def test_model_timeout_is_enforced_and_checkpoint_survives(tmp_path):
    _, generate = modules()

    async def slow(prompt):
        await asyncio.sleep(10)

    with pytest.raises(generate.GenerationIncomplete):
        asyncio.run(generate.generate_dataset(tmp_path, generate.GenerationConfig(total=24, mode='hybrid'),
                                              invoke=slow, timeout=0.001, max_attempts=1, delay=0))
    assert len(read(tmp_path / 'checkpoint.json')['records']) == 12


def test_oversized_model_batches_do_not_consume_all_quota_or_collapse_topic_diversity(tmp_path):
    _, generate = modules()
    calls = []

    async def oversized(prompt):
        calls.append(prompt)
        return json.dumps([f'这是第{len(calls)}批生成的第{i}个完整学习问题？' for i in range(30)], ensure_ascii=False)

    asyncio.run(generate.generate_dataset(tmp_path, generate.GenerationConfig(total=32, mode='hybrid'),
                                          invoke=oversized, batch_size=4, delay=0))
    assert len(calls) == 4
    rows = read(tmp_path / 'dataset.json')
    for label in (0, 1):
        assert len({row['group_id'] for row in rows if row['label_id'] == label and row['source'] == 'model'}) == 2


def test_resume_rejects_changed_configuration_and_corrupt_label_mapping(tmp_path):
    _, generate = modules()
    config = generate.GenerationConfig(total=24)
    asyncio.run(generate.generate_dataset(tmp_path, config))
    with pytest.raises(ValueError):
        asyncio.run(generate.generate_dataset(tmp_path, generate.GenerationConfig(total=28), resume=True))
    checkpoint = read(tmp_path / 'checkpoint.json')
    checkpoint['records'][0]['label_id'] = 7
    (tmp_path / 'checkpoint.json').write_text(json.dumps(checkpoint, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError):
        asyncio.run(generate.generate_dataset(tmp_path, config, resume=True))


def test_existing_output_is_never_silently_overwritten(tmp_path):
    _, generate = modules()
    marker = tmp_path / 'dataset.json'
    marker.write_text('original', encoding='utf-8')
    with pytest.raises(FileExistsError):
        asyncio.run(generate.generate_dataset(tmp_path, generate.GenerationConfig(total=24)))
    assert marker.read_text(encoding='utf-8') == 'original'


def test_baseline_trains_with_chinese_char_features_and_reports_held_out_results(tmp_path):
    baseline = importlib.import_module('actfrist.rag_qa.dataset_tools.baseline')
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    for part, suffixes in [('train', range(8)), ('validation', range(8, 10)), ('test', range(10, 12))]:
        rows = []
        for label in (0, 1):
            for number in suffixes:
                query = f'什么是计算机科学的基础概念{number}？' if label == 0 else f'根据我上传的复习资料讲解知识点{number}。'
                rows.append({'query': query, 'label': ('通用知识', '专业咨询')[label], 'label_id': label,
                             'source': 'rule', 'group_id': f'{label}:{number}', 'reviewed': False})
        (dataset / f'{part}.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    output = tmp_path / 'baseline'
    report = baseline.train_baseline(dataset, output)
    assert report['train_rows'] == 16 and report['validation_rows'] == report['test_rows'] == 4
    assert report['test']['confusion_matrix'] == [[2, 0], [0, 2]]
    assert report['test']['macro_f1'] == 1.0
    import joblib
    model = joblib.load(output / 'classifier.joblib')
    assert list(model.predict(['什么是计算机科学基础？', '根据我上传的复习资料讲解重点。'])) == [0, 1]
    with pytest.raises(FileExistsError):
        baseline.train_baseline(dataset, output)


def test_baseline_rejects_group_leakage_before_training(tmp_path):
    baseline = importlib.import_module('actfrist.rag_qa.dataset_tools.baseline')
    rows = [{'query': '请解释这个学习问题？', 'label': '通用知识', 'label_id': 0,
             'source': 'rule', 'group_id': 'same-family', 'reviewed': False}]
    for part in ('train', 'validation', 'test'):
        (tmp_path / f'{part}.json').write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
    with pytest.raises(ValueError, match='泄漏|重复'):
        baseline.train_baseline(tmp_path, tmp_path / 'output')

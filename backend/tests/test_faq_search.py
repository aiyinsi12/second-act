"""FAQ matching and cache lifecycle, using real SQL and BM25 scoring."""
import json

import pytest

from actfrist.retrieval import Retrieval
from test_reference_retrieval import Cache, Database


QUESTION = 'Python 列表如何使用 append 方法添加元素？'
QUERY = '怎么用 append 方法给 Python 列表添加元素？'
ANSWER = '使用列表的 append 方法添加单个元素。'


class VersionedCache(Cache):
    def generation(self):
        return self.version

    def set_if_current(self, kind, query, subject, ids, value, limit, generation):
        if generation == self.version:
            self.set(kind, query, subject, ids, json.loads(json.dumps(value)), limit)


def add_faq(db, number, question, answer, subject='python', material_id='notes'):
    db.execute('INSERT OR IGNORE INTO materials (id,name,subject) VALUES (?,?,?)',
               (material_id, material_id, subject))
    db.execute('INSERT INTO chunks (id,material_id,text,locator) VALUES (?,?,?,?)',
               (f'chunk-{number}', material_id, question + '\n' + answer, question))
    db.execute('INSERT INTO faq VALUES (?,?,?,?,?,?)',
               (f'faq-{number}', material_id, f'chunk-{number}', subject, question, answer))


def setup_faq(answer=ANSWER):
    db, cache = Database(), VersionedCache()
    add_faq(db, 'target', QUESTION, answer)
    for i in range(20):
        add_faq(db, i, f'topic{i} definition{i} example{i}', f'answer{i}')
    return db, cache, Retrieval(db, lambda: None, cache=cache)


def answer_cache(cache):
    return [value for key, value in cache.values.items() if key[1].startswith('faq_answer:')]


def test_paraphrased_faq_returns_standard_answer_with_softmax_confidence():
    db, cache, retrieval = setup_faq()
    hit = retrieval.search_faq(QUERY, 'python')
    assert hit['question'] == QUESTION and hit['answer'] == ANSWER
    assert hit['chunk_id'] == 'chunk-target'
    assert 0.85 < hit['confidence'] <= 1
    assert answer_cache(cache)[0]['answer'] == ANSWER


def test_binary_mysql_signature_is_not_serialized_into_answer_cache():
    db, cache, retrieval = setup_faq()
    db.execute('ALTER TABLE faq ADD COLUMN signature BLOB')
    db.execute('UPDATE faq SET signature=?', (b'\x00\xff' * 16,))
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER
    assert retrieval.search_faq(QUERY)['cache_hit'] is True


def test_no_token_overlap_cannot_pass_even_with_single_question():
    db, cache = Database(), VersionedCache()
    add_faq(db, 'target', QUESTION, ANSWER)
    retrieval = Retrieval(db, lambda: None, cache=cache)
    assert retrieval.search_faq('volcano eruption') is None
    assert not answer_cache(cache)


def test_empty_or_invalid_query_and_empty_corpus_return_no_faq():
    retrieval = Retrieval(Database(), lambda: None, cache=VersionedCache())
    for query in ('', '   ', '?!', None, 123, QUERY):
        assert retrieval.search_faq(query) is None


def test_two_ambiguous_questions_fall_back_without_caching_an_answer():
    db, cache, retrieval = setup_faq()
    add_faq(db, 'tie', QUESTION.replace('？', '呢？'), '另一条标准答案')
    assert retrieval.search_faq(QUERY) is None
    assert not answer_cache(cache)


@pytest.mark.parametrize('answer', ['', '   '])
def test_high_scoring_question_without_answer_is_not_cached(answer):
    db, cache, retrieval = setup_faq(answer)
    assert retrieval.search_faq(QUERY) is None
    assert not answer_cache(cache)


def test_duplicate_identical_questions_share_one_candidate_but_conflicts_fall_back():
    db, cache, retrieval = setup_faq()
    add_faq(db, 'duplicate', QUESTION, ANSWER)
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER
    db.execute("UPDATE faq SET answer='冲突答案' WHERE id='faq-duplicate'")
    # Even an existing answer cache must recheck conflicts in current SQL.
    assert retrieval.search_faq(QUERY) is None


def test_faq_scope_excludes_other_subjects_and_materials():
    db, cache, retrieval = setup_faq()
    add_faq(db, 'java', QUESTION, '不属于所选学科的答案', 'java', 'java-notes')
    hit = retrieval.search_faq(QUERY, 'python', ['notes'])
    assert hit['answer'] == ANSWER and hit['material_id'] == 'notes'
    assert retrieval.search_faq(QUERY, 'python', ['java-notes']) is None


def test_cached_answer_is_rehydrated_after_sql_update_or_delete():
    db, cache, retrieval = setup_faq()
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER
    db.execute("UPDATE faq SET answer='更新后的标准答案' WHERE id='faq-target'")
    assert retrieval.search_faq(QUERY)['answer'] == '更新后的标准答案'
    db.execute("DELETE FROM chunks WHERE id='chunk-target'")
    assert retrieval.search_faq(QUERY) is None


def test_corpus_cache_and_memory_index_are_invalidated_with_material_version():
    db, cache, retrieval = setup_faq()
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER
    corpora = [value for key, value in cache.values.items() if key[1].startswith('faq_corpus:')]
    assert corpora and QUESTION in corpora[0]['questions']
    assert len(corpora[0]['questions']) == len(corpora[0]['tokens'])
    db.execute("UPDATE faq SET question='galaxy stars planets',answer='天文答案' WHERE id='faq-target'")
    cache.invalidate()
    assert retrieval.search_faq(QUERY) is None
    assert retrieval.search_faq('galaxy stars planets')['answer'] == '天文答案'


def test_no_redis_still_queries_faq_from_sql():
    db, cache, _ = setup_faq()
    retrieval = Retrieval(db, lambda: None)
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER


def test_new_instance_can_load_questions_and_tokens_from_redis():
    db, cache, retrieval = setup_faq()
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER
    for key in list(cache.values):
        if key[1].startswith('faq_answer:'):
            del cache.values[key]
    # Standard answers still come from SQL; corpus loading is supplied by Redis.
    original_all = db.all
    def without_full_corpus(sql, args=()):
        if 'f.question=?' not in sql:
            raise AssertionError('The question corpus should already be cached')
        return original_all(sql, args)
    db.all = without_full_corpus
    restarted = Retrieval(db, lambda: None, cache=cache)
    assert restarted.search_faq(QUERY)['answer'] == ANSWER


def test_redis_outage_bypasses_cached_models_and_still_returns_sql_answer():
    from actfrist.mysql_qa.cache.redis_client import RetrievalCache
    class OfflineRedis:
        def get(self, *args, **kwargs):
            raise ConnectionError('controlled Redis outage')
    db, _, _ = setup_faq()
    retrieval = Retrieval(db, lambda: None, cache=RetrievalCache('', client=OfflineRedis()))
    assert retrieval.search_faq(QUERY)['answer'] == ANSWER


def test_exact_threshold_is_rejected_and_large_scores_have_stable_softmax(monkeypatch):
    import numpy as np
    db, cache, retrieval = setup_faq()
    probabilities = retrieval.faq_search._softmax(np.array([10000.0, 10000.0]))
    assert probabilities.tolist() == [0.5, 0.5]
    # Isolate the acceptance boundary from BM25's corpus-dependent scores.
    monkeypatch.setattr(retrieval.faq_search, '_softmax',
                        lambda scores: np.array([0.85] + [0.0075] * 20))
    assert retrieval.search_faq(QUERY) is None
    assert not answer_cache(cache)


def test_standalone_entry_uses_project_retrieval_and_prints_standard_answer(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace
    from actfrist.mysql_qa import main as cli
    db, cache, _ = setup_faq()
    cache.client = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(cli, 'runtime_config', lambda: SimpleNamespace(
        app_data_dir=tmp_path, mysql_database='faq_test', redis_url='unused'))
    monkeypatch.setattr(cli, 'Storage', lambda *args, **kwargs: db)
    monkeypatch.setattr(cli, 'RetrievalCache', lambda *args, **kwargs: cache)
    assert cli.main(['--question', QUERY, '--subject', 'python']) == 0
    output = capsys.readouterr().out
    assert ANSWER in output and 'Softmax:' in output and 'RAG' not in output


def test_old_inflight_search_cannot_cache_under_a_new_corpus_version():
    db, cache, retrieval = setup_faq()
    original_all = db.all
    def invalidate_after_read(sql, args=()):
        rows = original_all(sql, args)
        if 'f.question=?' in sql:
            cache.invalidate()
        return rows
    db.all = invalidate_after_read
    retrieval.search_faq(QUERY)
    assert not any(key[0] == cache.version and key[1].startswith('faq_answer:')
                   for key in cache.values)


def test_chat_uses_fuzzy_faq_without_calling_generation(tmp_path):
    from test_api import FakeProvider, client_for
    from actfrist.storage import uid
    provider = FakeProvider()
    with client_for(tmp_path, provider) as client:
        db = client.app.state.db
        material = client.app.state.materials.ingest('faq.md', 'python', b'controlled FAQ corpus',
            entries=[('FAQ', QUESTION + '\n' + ANSWER)])
        chunk = db.one('SELECT id FROM chunks WHERE material_id=?', (material['id'],))
        db.insert_faq([(uid(), material['id'], chunk['id'], 'python', QUESTION, ANSWER)] + [
            (uid(), material['id'], chunk['id'], 'python', f'topic{i} definition{i} example{i}', f'answer{i}')
            for i in range(20)])
        for _ in range(2):
            response = client.post('/api/v1/chat', json={'question': QUERY, 'subject': 'python'})
            assert response.status_code == 200
            messages = db.all("SELECT content FROM messages WHERE role='assistant'")
            assert messages and all(row['content'] == ANSWER + '\n\n[1]' for row in messages)
        assert not provider.seen_messages


def test_faq_source_deleted_after_matching_falls_back_without_stale_answer(tmp_path, monkeypatch):
    from test_api import FakeProvider, client_for, upload
    from actfrist.storage import uid
    with client_for(tmp_path, FakeProvider()) as client:
        material = upload(client, text=QUESTION + '\n' + ANSWER).json()
        db = client.app.state.db
        chunk = db.one('SELECT id FROM chunks WHERE material_id=?', (material['id'],))
        db.insert_faq([(uid(), material['id'], chunk['id'], 'python', QUESTION, ANSWER)] + [
            (uid(), material['id'], chunk['id'], 'python', f'topic{i} definition{i} example{i}', f'answer{i}')
            for i in range(20)])
        original_citation = db.citation
        def delete_before_citation(chunk_id):
            client.app.state.materials.delete(material['id'])
            return original_citation(chunk_id)
        monkeypatch.setattr(db, 'citation', delete_before_citation)
        response = client.post('/api/v1/chat', json={'question': QUERY, 'subject': 'python'})
        assert response.status_code == 200
        answer = db.one("SELECT content FROM messages WHERE role='assistant'")['content']
        assert answer.startswith('资料不足')


def test_chat_low_confidence_faq_continues_to_rag(tmp_path):
    from test_api import FakeProvider, client_for, upload
    from actfrist.storage import uid
    provider = FakeProvider()
    with client_for(tmp_path, provider) as client:
        material = upload(client).json()
        db = client.app.state.db
        chunk = db.one('SELECT id FROM chunks WHERE material_id=?', (material['id'],))
        db.insert_faq([(uid(), material['id'], chunk['id'], 'python', question, '不应直接返回的答案')
            for question in ('Python 缩进', 'Python 缩进呢')])
        response = client.post('/api/v1/chat', json={'question': 'Python 缩进', 'subject': 'python'})
        assert response.status_code == 200
        assert provider.seen_messages
        answer = db.one("SELECT content FROM messages WHERE role='assistant'")['content']
        assert answer.startswith('资料说明：') and '不应直接返回的答案' not in answer

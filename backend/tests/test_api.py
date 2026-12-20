import importlib.util
import io
import json
import uuid
from dataclasses import replace

from fastapi.testclient import TestClient
from api_test_support import controlled_app, dependencies_for


class FakeProvider:
    def __init__(self):
        self.quiz_calls = 0
        self.invalid_quiz = False
        self.fail_stream = False
        self.seen_messages = []

    async def embed(self, texts):
        raise AssertionError('Ingestion/retrieval must use local BGE, not the generation provider')

    async def stream_chat(self, messages):
        self.seen_messages = messages
        yield '资料说明：'
        if self.fail_stream:
            raise RuntimeError('upstream failed')
        yield 'Python 使用缩进组织代码。[1]'

    async def quiz(self, citations, difficulty, topic):
        self.quiz_calls += 1
        if self.invalid_quiz:
            return {'questions': []}
        return {'title': 'Python 基础练习', 'questions': [
            {'question': f'Python 知识检查 {i + 1}：哪个描述正确？',
             'options': ['使用缩进', '无需语法', '只有 Java', '没有函数'],
             'correct_index': 0, 'explanation': '资料说明 Python 使用缩进。',
             'citation_ids': [citations[0]['id']]}
            for i in range(5)
        ]}

    async def check(self):
        return {'chat_ok': True, 'embedding_ok': True, 'dimensions': 1024}


def client_for(tmp_path, provider=None, seed_dir=None):
    package = importlib.util.find_spec('actfrist')
    assert package is not None, 'ActFrist backend must exist'
    return TestClient(controlled_app(tmp_path, provider=provider, seed_dir=seed_dir))


def select_openai(client):
    response = client.put('/api/v1/settings/model', json={
        'provider': 'openai', 'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'chat_model': 'qwen3.8-max-0902', 'embedding_model': 'BAAI/bge-m3'})
    assert response.status_code == 200


def upload(client, text='Python 使用缩进组织代码。Python 函数通过 def 定义。', subject='python', name='notes.md'):
    return client.post('/api/v1/materials', data={'subject': subject},
                       files={'file': (name, text.encode('utf-8'), 'text/markdown')})


def quiz_and_submission(client):
    quiz = client.post('/api/v1/quizzes', json={'subject': 'python', 'difficulty': 'medium'}).json()
    answers = {q['id']: 1 for q in quiz['questions']}
    result = client.post(f"/api/v1/quizzes/{quiz['id']}/attempts",
                         json={'submission_id': str(uuid.uuid4()), 'answers': answers})
    assert result.status_code == 200
    return quiz, result.json()


def test_material_duplicate_filter_and_delete(tmp_path):
    with client_for(tmp_path) as client:
        first = upload(client).json()
        second = upload(client).json()
        assert second['duplicate'] is True
        assert first['id'] == second['id']
        assert first['status'] == 'pending_embedding'
        assert client.get('/api/v1/materials?subject=java').json()['items'] == []
        chunks = client.get(f"/api/v1/materials/{first['id']}/chunks").json()['items']
        assert chunks and chunks[0]['material_name'] == 'notes.md'
        assert client.delete(f"/api/v1/materials/{first['id']}").status_code == 200
        assert client.get(f"/api/v1/chunks/{chunks[0]['id']}").status_code == 404


def test_cloud_missing_is_actionable_and_does_not_store_fake_answer(tmp_path):
    with client_for(tmp_path) as client:
        select_openai(client)
        upload(client)
        response = client.post('/api/v1/chat', json={'question': 'Python 如何组织代码？', 'subject': 'python'})
        assert response.status_code == 409
        assert '配置' in response.json()['detail']
        assert client.get('/api/v1/stats').json()['attempts'] == 0


def test_secret_never_returned_and_cloud_settings_preserve_local_index(tmp_path):
    with client_for(tmp_path, FakeProvider()) as client:
        material = upload(client).json()
        indexed = client.get('/api/v1/materials').json()['items'][0]
        assert indexed['id'] == material['id'] and indexed['status'] == 'ready'
        secret = 'sk-test-secret-do-not-return'
        response = client.put('/api/v1/settings/model', json={
            'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'chat_model': 'qwen3.8-max-0902', 'embedding_model': 'BAAI/bge-m3', 'api_key': secret})
        assert response.status_code == 200
        settings = client.get('/api/v1/settings/model')
        assert secret not in settings.text
        assert settings.json()['has_api_key'] is True
        assert settings.json()['embedding_model'] == 'BAAI/bge-m3'
        assert client.put('/api/v1/settings/model', json={'provider': 'openai',
                     'base_url': 'https://other-cloud.invalid/v1',
                     'chat_model': 'other-chat-model', 'embedding_model': 'BAAI/bge-m3'}).status_code == 200
        assert client.put('/api/v1/settings/model', json={'base_url': 'https://other-cloud.invalid/v1',
                     'chat_model': 'other-chat-model', 'embedding_model': 'changed-embedding'}).status_code == 422
        item = client.get('/api/v1/materials').json()['items'][0]
        assert item['indexed_count'] == indexed['indexed_count'] > 0
        assert item['status'] == 'ready'


def test_chat_citations_persist_and_subject_filter_is_enforced(tmp_path):
    provider = FakeProvider()
    with client_for(tmp_path, provider) as client:
        upload(client)
        upload(client, text='Java 使用类和对象。', subject='java', name='java.md')
        response = client.post('/api/v1/chat', json={'question': 'Python 的缩进是什么？', 'subject': 'python'})
        assert response.status_code == 200
        assert 'event: sources' in response.text
        assert 'event: done' in response.text
        assert 'java.md' not in response.text
        start = json.loads(response.text.split('data: ')[1].split('\n')[0])
        messages = client.get(f"/api/v1/sessions/{start['session_id']}/messages").json()['items']
        assert messages[-1]['status'] == 'complete'
        assert messages[-1]['citations'][0]['subject'] == 'python'
        assert '[1]' in messages[-1]['content']


def test_stream_failure_is_not_recorded_as_complete(tmp_path):
    provider = FakeProvider()
    provider.fail_stream = True
    with client_for(tmp_path, provider) as client:
        upload(client)
        response = client.post('/api/v1/chat', json={'question': 'Python 缩进'})
        assert 'event: error' in response.text
        assert 'event: done' not in response.text
        start = json.loads(response.text.split('data: ')[1].split('\n')[0])
        messages = client.get(f"/api/v1/sessions/{start['session_id']}/messages").json()['items']
        assert messages[-1]['status'] == 'failed'


def test_quiz_hides_answers_grades_once_and_records_wrong_book(tmp_path):
    with client_for(tmp_path, FakeProvider()) as client:
        upload(client)
        quiz = client.post('/api/v1/quizzes', json={'subject': 'python', 'difficulty': 'medium'}).json()
        assert len(quiz['questions']) == 5
        assert all(len(q['options']) == 4 for q in quiz['questions'])
        assert 'correct_index' not in json.dumps(quiz)
        assert 'explanation' not in json.dumps(quiz)
        payload = {'submission_id': str(uuid.uuid4()), 'answers': {q['id']: 1 for q in quiz['questions']}}
        route = f"/api/v1/quizzes/{quiz['id']}/attempts"
        first = client.post(route, json=payload).json()
        second = client.post(route, json=payload).json()
        assert first == second
        assert first['correct'] == 0 and first['total'] == 5
        assert client.get('/api/v1/stats').json()['attempts'] == 1
        wrong = client.get('/api/v1/wrong-book').json()['items']
        assert len(wrong) == 5 and all(w['wrong_count'] == 1 for w in wrong)


def test_correct_redo_marks_mastered(tmp_path):
    with client_for(tmp_path, FakeProvider()) as client:
        upload(client)
        quiz_and_submission(client)
        wrong = client.get('/api/v1/wrong-book').json()['items'][0]
        practice = client.post(f"/api/v1/wrong-book/{wrong['id']}/practice").json()
        assert len(practice['questions']) == 1
        response = client.post(f"/api/v1/quizzes/{practice['id']}/attempts", json={
            'submission_id': str(uuid.uuid4()), 'answers': {practice['questions'][0]['id']: 0}})
        assert response.json()['correct'] == 1
        refreshed = client.get('/api/v1/wrong-book').json()['items']
        assert next(w for w in refreshed if w['id'] == wrong['id'])['mastered'] is True


def test_invalid_quiz_retries_once_and_creates_no_quiz(tmp_path):
    provider = FakeProvider()
    provider.invalid_quiz = True
    with client_for(tmp_path, provider) as client:
        upload(client)
        response = client.post('/api/v1/quizzes', json={'subject': 'python', 'difficulty': 'medium'})
        assert response.status_code == 502
        assert provider.quiz_calls == 2
        assert client.get('/api/v1/quizzes').json()['items'] == []


def test_storage_survives_restart(tmp_path):
    with client_for(tmp_path, FakeProvider()) as client:
        upload(client)
        quiz_and_submission(client)
        response = client.post('/api/v1/chat', json={'question': 'Python 缩进'})
        start = json.loads(response.text.split('data: ')[1].split('\n')[0])
        session_id = start['session_id']
        before = client.get(f'/api/v1/sessions/{session_id}/messages').json()['items']
        assert before[-1]['status'] == 'complete'
        client.app.state.db.add_message(session_id, 'assistant', 'abandoned partial', status='streaming')
    with client_for(tmp_path) as client:
        stats = client.get('/api/v1/stats').json()
        assert stats['materials'] == 1
        assert stats['attempts'] == 1 and stats['unmastered'] == 5
        after = client.get(f'/api/v1/sessions/{session_id}/messages').json()['items']
        assert after[:-1] == before
        assert after[-1]['status'] == 'interrupted'
        assert after[-1]['content'] == 'abandoned partial'


def test_local_indexing_and_embeddings_need_no_generation_key(tmp_path):
    with client_for(tmp_path) as client:
        assert client.get('/api/v1/settings/model').json()['has_api_key'] is False
        material = upload(client).json()
        current = client.get('/api/v1/materials').json()['items'][0]
        assert current['id'] == material['id']
        assert current['status'] == 'ready' and current['indexed_count'] > 0
        embedding = client.post('/api/v1/embeddings', json={'texts': ['Python 缩进']})
        assert embedding.status_code == 200
        assert embedding.json()['model'] == 'BAAI/bge-m3'
        assert embedding.json()['dimensions'] == 1024
        assert len(embedding.json()['vectors'][0]) == 1024


def test_runtime_ollama_defaults_and_saved_model_settings_survive_restart(tmp_path, monkeypatch):
    dependencies = dependencies_for(tmp_path)
    dependencies.config = replace(dependencies.config,
        ollama_base_url='http://runtime-default.invalid:11434', ollama_model='runtime-model')
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://conflicting-env.invalid:11434')
    monkeypatch.setenv('OLLAMA_MODEL', 'conflicting-env-model')
    with client_for(tmp_path, FakeProvider()) as client:
        defaults = client.get('/api/v1/settings/model').json()
        assert defaults['ollama_base_url'] == 'http://runtime-default.invalid:11434'
        assert defaults['ollama_model'] == 'runtime-model'
        saved = client.put('/api/v1/settings/model', json={
            'provider': 'ollama', 'base_url': defaults['base_url'], 'chat_model': defaults['chat_model'],
            'ollama_base_url': 'http://saved-config.invalid:11434', 'ollama_model': 'saved-model'})
        assert saved.status_code == 200
    dependencies.config = replace(dependencies.config,
        ollama_base_url='http://changed-runtime.invalid:11434', ollama_model='changed-runtime-model')
    with client_for(tmp_path, FakeProvider()) as client:
        restored = client.get('/api/v1/settings/model').json()
        assert restored['provider'] == 'ollama'
        assert restored['ollama_base_url'] == 'http://saved-config.invalid:11434'
        assert restored['ollama_model'] == 'saved-model'


def test_unsupported_and_empty_documents_are_rejected(tmp_path):
    with client_for(tmp_path) as client:
        assert upload(client, name='bad.exe').status_code == 415
        response = upload(client, text='')
        assert response.status_code == 422
        assert client.get('/api/v1/materials').json()['items'] == []


def test_no_sources_does_not_hallucinate(tmp_path):
    with client_for(tmp_path) as client:
        response = client.post('/api/v1/chat', json={'question': '不存在的资料内容'})
        assert response.status_code == 200
        assert '资料不足' in response.text
        assert 'event: done' in response.text

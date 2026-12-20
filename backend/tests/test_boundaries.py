import asyncio
import io
import json

import httpx
from docx import Document

from test_api import FakeProvider, client_for, select_openai, upload
from api_test_support import dependencies_for


def test_preparation_finishes_when_disconnect_poll_consumes_cancellation():
    from actfrist.main import prepare_while_connected

    async def check():
        class PollingRequest:
            def __init__(self):
                self.entered = asyncio.Event()
                self.cancellations = 0

            async def is_disconnected(self):
                self.entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    self.cancellations += 1
                    if self.cancellations > 1:
                        raise
                    return False

        request = PollingRequest()

        async def prepare():
            await request.entered.wait()
            return 'ready'

        assert await asyncio.wait_for(prepare_while_connected(prepare(), request), 0.5) == 'ready'

    asyncio.run(check())


def test_docx_tables_keep_their_original_heading(tmp_path):
    from actfrist.materials import extract
    document = Document()
    document.add_heading('第一章 Python', level=1)
    document.add_paragraph('第一章正文')
    document.add_table(rows=1, cols=1).cell(0, 0).text = '第一章表格'
    document.add_heading('第二章 Java', level=1)
    document.add_paragraph('第二章正文')
    output = io.BytesIO()
    document.save(output)
    sections = extract(output.getvalue(), '.docx')
    assert any(locator == '第一章 Python' and '第一章表格' in text for locator, text in sections)
    assert not any(locator == '第二章 Java' and '第一章表格' in text for locator, text in sections)


def test_session_is_reserved_before_slow_retrieval(tmp_path):
    provider = FakeProvider()
    with client_for(tmp_path, provider) as client:
        upload(client)
        session = client.post('/api/v1/sessions', json={}).json()
        app = client.app

        async def check():
            gate, entered = asyncio.Event(), asyncio.Event()
            retrieval = app.state.learning.retrieval
            original = retrieval.search
            async def slow_search(*args, **kwargs):
                entered.set()
                await gate.wait()
                return await original(*args, **kwargs)
            retrieval.search = slow_search
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as caller:
                payload = {'question': 'Python 缩进', 'session_id': session['id']}
                first = asyncio.create_task(caller.post('/api/v1/chat', json=payload))
                await asyncio.wait_for(entered.wait(), 2)
                try:
                    second = await asyncio.wait_for(caller.post('/api/v1/chat', json=payload), 0.5)
                    assert second.status_code == 409
                    deletion = await caller.delete(f"/api/v1/sessions/{session['id']}")
                    assert deletion.status_code == 409
                finally:
                    gate.set()
                    await first
                    retrieval.search = original
        asyncio.run(check())


def test_grade_rejects_unknown_question_and_invalid_option(tmp_path):
    with client_for(tmp_path, FakeProvider()) as client:
        upload(client)
        quiz = client.post('/api/v1/quizzes', json={'subject': 'python'}).json()
        route = f"/api/v1/quizzes/{quiz['id']}/attempts"
        assert client.post(route, json={'submission_id': 'unknown', 'answers': {'foreign': 0}}).status_code == 422
        question_id = quiz['questions'][0]['id']
        assert client.post(route, json={'submission_id': 'invalid', 'answers': {question_id: True}}).status_code == 422
        assert client.post(route, json={'submission_id': 'invalid', 'answers': {question_id: 4}}).status_code == 422
        assert client.get('/api/v1/stats').json()['attempts'] == 0


def test_disconnect_closes_provider_iterator(tmp_path):
    from actfrist.main import ChatRequest
    from starlette.requests import Request

    class TrackedProvider(FakeProvider):
        started = False
        closed = False

        async def stream_chat(self, messages):
            self.started = True
            try:
                yield '开始回答'
                yield '后续回答'
            finally:
                self.closed = True

    provider = TrackedProvider()
    with client_for(tmp_path, provider) as client:
        upload(client)
        endpoint = next(route.endpoint for route in client.app.routes if route.path == '/api/v1/chat')

        async def check():
            async def disconnected():
                if provider.started:
                    return {'type': 'http.disconnect'}
                return {'type': 'http.request', 'body': b'', 'more_body': False}
            request = Request({'type': 'http', 'method': 'POST', 'path': '/api/v1/chat', 'headers': []}, disconnected)
            response = await endpoint(ChatRequest(question='Python 缩进'), request)
            async for item in response.body_iterator:
                pass
            assert provider.started, 'This case must disconnect after the generation iterator starts'
            assert provider.closed, 'Client disconnect must close upstream immediately'
            session = client.app.state.db.one('SELECT id FROM sessions')
            messages = client.app.state.db.messages(session['id'])
            assert messages[-1]['status'] == 'interrupted'
        asyncio.run(check())


def test_disconnect_during_planning_cancels_preparation_and_releases_session(tmp_path, monkeypatch):
    class SlowPlanner(FakeProvider):
        stream_started = False

        async def invoke_text(self, prompt):
            self.planning_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.planning_cancelled.set()
                raise
            finally:
                await asyncio.sleep(0)
                self.cleanup_completed.set()

        async def stream_chat(self, messages):
            self.stream_started = True
            async for token in super().stream_chat(messages):
                yield token

    provider = SlowPlanner()
    with client_for(tmp_path, provider) as client:
        upload(client)
        session = client.post('/api/v1/sessions', json={}).json()
        app = client.app
        original_classify = app.state.models.classify
        monkeypatch.setattr(app.state.models, 'classify',
                            lambda _: {'category': '专业咨询', 'confidence': 0.99})

        async def check():
            provider.planning_started = asyncio.Event()
            provider.planning_cancelled = asyncio.Event()
            provider.cleanup_completed = asyncio.Event()
            sent, reads = [], 0

            async def receive():
                nonlocal reads
                reads += 1
                if reads == 1:
                    return {'type': 'http.request', 'more_body': False, 'body': json.dumps({
                        'question': 'Python 需要专业分析', 'session_id': session['id']}).encode()}
                if provider.planning_started.is_set():
                    return {'type': 'http.disconnect'}
                return {'type': 'http.request', 'body': b'', 'more_body': False}

            async def send(message):
                sent.append(message)

            scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.3'},
                     'http_version': '1.1', 'method': 'POST', 'scheme': 'http', 'path': '/api/v1/chat',
                     'raw_path': b'/api/v1/chat', 'query_string': b'', 'root_path': '',
                     'headers': [(b'content-type', b'application/json')],
                     'client': ('127.0.0.1', 1234), 'server': ('test', 80)}
            request_task = asyncio.create_task(app(scope, receive, send))
            try:
                await asyncio.wait_for(provider.planning_started.wait(), 2)
                await asyncio.wait_for(request_task, 2)
            finally:
                if not request_task.done():
                    request_task.cancel()
                await asyncio.gather(request_task, return_exceptions=True)
            assert provider.planning_cancelled.is_set(), 'Disconnect must cancel the async planner wait'
            assert provider.cleanup_completed.is_set(), 'Cancelled preparation must finish async cleanup'
            assert provider.stream_started is False
            assert next(message['status'] for message in sent if message['type'] == 'http.response.start') == 499
            assert all(b'event: done' not in message.get('body', b'') for message in sent)
            assert app.state.db.messages(session['id']) == []

        asyncio.run(check())
        monkeypatch.setattr(app.state.models, 'classify', original_classify)
        resumed = client.post('/api/v1/chat', json={'question': 'Python 恢复请求', 'session_id': session['id']})
        assert resumed.status_code == 200 and 'event: done' in resumed.text
        assert provider.stream_started is True
        assert len(app.state.db.messages(session['id'])) == 2
        assert app.state.db.messages(session['id'])[-1]['status'] == 'complete'


def test_connection_failure_is_sanitized(tmp_path):
    from openai import AuthenticationError
    class DeniedProvider(FakeProvider):
        async def check(self):
            request = httpx.Request('POST', 'https://example.test/chat/completions')
            raise AuthenticationError('secret-key-in-upstream-error', response=httpx.Response(401, request=request), body=None)

    with client_for(tmp_path, DeniedProvider()) as client:
        response = client.post('/api/v1/settings/model/test')
        assert response.status_code == 502
        assert 'secret-key-in-upstream-error' not in response.text
        assert 'API Key' in response.json()['detail']
        assert 'secret-key-in-upstream-error' not in client.get('/api/v1/settings/model').text


def test_indexed_material_without_key_still_returns_configuration_error(tmp_path):
    with client_for(tmp_path, FakeProvider()) as client:
        upload(client)
    with client_for(tmp_path) as client:
        select_openai(client)
        response = client.post('/api/v1/chat', json={'question': 'Python 缩进'})
        assert response.status_code == 409
        assert '配置' in response.json()['detail']


def test_shipped_seed_parses_display_names_and_is_idempotent(tmp_path):
    from pathlib import Path
    samples = Path(__file__).resolve().parents[2] / 'samples'
    with client_for(tmp_path, seed_dir=samples) as client:
        stats = client.get('/api/v1/stats').json()
        assert stats['materials'] == 5
        assert stats['faq_count'] == 563
        assert stats['chunks'] > 563
        ai_materials = client.get('/api/v1/materials?subject=ai').json()['items']
        assert {item['name'] for item in ai_materials} == {
            'ActFrist AI应用学习路线', 'ActFrist AI基础与RAG入门', '人工智能 常见问题库.md'}
        assert len(client.app.state.db.all('SELECT id FROM faq WHERE subject=?', ('ai',))) == 100
        assert len(client.get('/api/v1/materials?subject=python').json()['items']) == 1
        assert len(client.get('/api/v1/materials?subject=java').json()['items']) == 1
    with client_for(tmp_path, seed_dir=samples) as client:
        assert client.get('/api/v1/stats').json()['faq_count'] == 563
        assert client.get('/api/v1/stats').json()['materials'] == 5


def test_transport_send_failure_closes_stream_and_releases_session(tmp_path):
    from actfrist.main import ChatRequest
    from starlette.requests import ClientDisconnect

    class TrackedProvider(FakeProvider):
        closed = False

        async def stream_chat(self, messages):
            try:
                yield '第一段'
                yield '第二段'
            finally:
                self.closed = True

    class ConnectedRequest:
        async def is_disconnected(self):
            return False

    provider = TrackedProvider()
    with client_for(tmp_path, provider) as client:
        upload(client)
        endpoint = next(route.endpoint for route in client.app.routes if route.path == '/api/v1/chat')
        session = client.post('/api/v1/sessions', json={}).json()

        async def check():
            response = await endpoint(ChatRequest(question='Python 缩进', session_id=session['id']), ConnectedRequest())
            async def receive():
                return {'type': 'http.request', 'body': b'', 'more_body': False}
            async def send(message):
                if message['type'] == 'http.response.body' and b'event: delta' in message.get('body', b''):
                    raise OSError('Client socket closed')
            try:
                await response({'type': 'http', 'asgi': {'spec_version': '2.4'}}, receive, send)
            except ClientDisconnect:
                pass
            assert provider.closed
            assert client.app.state.db.messages(session['id'])[-1]['status'] == 'interrupted'
            next_response = await endpoint(ChatRequest(question='Python 缩进', session_id=session['id']), ConnectedRequest())
            async for item in next_response.body_iterator:
                pass
        asyncio.run(check())


def test_failed_turn_is_not_used_as_successful_model_history(tmp_path):
    provider = FakeProvider()
    with client_for(tmp_path, provider) as client:
        upload(client)
        session = client.post('/api/v1/sessions', json={}).json()
        provider.fail_stream = True
        client.post('/api/v1/chat', json={'question': 'Python 失败轮次', 'session_id': session['id']})
        provider.fail_stream = False
        response = client.post('/api/v1/chat', json={'question': 'Python 成功轮次', 'session_id': session['id']})
        assert 'event: done' in response.text
        assert not any('失败轮次' in item['content'] for item in provider.seen_messages)


def test_concurrent_duplicate_submissions_count_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    with client_for(tmp_path, FakeProvider()) as client:
        upload(client)
        quiz = client.post('/api/v1/quizzes', json={'subject': 'python'}).json()
        answers = {question['id']: 1 for question in quiz['questions']}
        learning = client.app.state.learning
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: learning.submit(quiz['id'], 'same-concurrent-submission', answers), range(16)))
        assert all(result == results[0] for result in results)
        assert learning.stats()['attempts'] == 1
        assert all(row['wrong_count'] == 1 for row in learning.wrong_book())


def test_opening_storage_does_not_interrupt_a_running_server(tmp_path):
    from actfrist.storage import Storage
    config = dependencies_for(tmp_path).config
    first = Storage(tmp_path, config=config)
    first.initialize()
    session = first.create_session()
    message_id = first.add_message(session['id'], 'assistant', status='streaming')
    Storage(tmp_path, config=config)
    assert first.one('SELECT status FROM messages WHERE id=?', (message_id,))['status'] == 'streaming'

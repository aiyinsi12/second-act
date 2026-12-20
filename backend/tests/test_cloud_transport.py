"""Exercise the actual provider/SDK without credentials or network access."""
import asyncio
import json

import httpx
from actfrist.cloud import CloudProvider, DEFAULTS, QUIZ_SCHEMA
from actfrist.main import ChatRequest
from api_test_support import ControlledLocalModels, controlled_app


def mock_provider(handler, monkeypatch):
    # Keep the production LangChainDriver, ChatOpenAI and SDK. Only the HTTP
    # transport is controlled, and both client classes retain isinstance checks.
    original_async, original_sync = httpx.AsyncClient, httpx.Client
    class OfflineAsyncClient(original_async):
        def __init__(self, *args, **kwargs):
            kwargs['transport'] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)
    class OfflineSyncClient(original_sync):
        def __init__(self, *args, **kwargs):
            kwargs['transport'] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(httpx, 'AsyncClient', OfflineAsyncClient)
    monkeypatch.setattr(httpx, 'Client', OfflineSyncClient)
    return CloudProvider({**DEFAULTS, 'provider': 'openai', 'api_key': 'offline-placeholder',
                          'base_url': 'https://offline.invalid/v1'}, models=ControlledLocalModels())


def stream_chunk():
    return {'id': 'offline-test', 'object': 'chat.completion.chunk', 'created': 0,
            'model': DEFAULTS['chat_model'],
            'choices': [{'index': 0, 'delta': {'content': 'partial answer'},
                         'finish_reason': None}]}


def test_anyio_disconnect_completes_actual_provider_async_cleanup(tmp_path, monkeypatch):
    class TrackedHTTPStream(httpx.AsyncByteStream):
        def __init__(self):
            self.waiting = asyncio.Event()
            self.close_started = False
            self.close_completed = False

        async def __aiter__(self):
            yield ('data: ' + json.dumps(stream_chunk()) + '\n\n').encode()
            self.waiting.set()
            await asyncio.Event().wait()

        async def aclose(self):
            self.close_started = True
            # Real resource cleanup can suspend; a synchronous flag misses cancellation.
            await asyncio.sleep(0)
            self.close_completed = True

    class ConnectedRequest:
        async def is_disconnected(self):
            return False

    async def check():
        upstream = TrackedHTTPStream()
        provider = mock_provider(lambda request: httpx.Response(
            200, headers={'content-type': 'text/event-stream'}, stream=upstream), monkeypatch)
        app = controlled_app(tmp_path, provider=provider)
        async with app.router.lifespan_context(app):
            app.state.materials.ingest('notes.txt', 'python', b'Python indentation')
            endpoint = next(route.endpoint for route in app.routes if route.path == '/api/v1/chat')
            response = await endpoint(ChatRequest(question='Python'), ConnectedRequest())

            async def receive():
                await upstream.waiting.wait()
                return {'type': 'http.disconnect'}

            async def send(message):
                pass

            await asyncio.wait_for(response(
                {'type': 'http', 'asgi': {'spec_version': '2.3'}}, receive, send), 5)
            assert upstream.close_started
            assert upstream.close_completed, 'AnyIO cancellation must not interrupt upstream cleanup'
            message = app.state.db.one("SELECT content,status FROM messages WHERE role='assistant'")
            assert message == {'content': 'partial answer', 'status': 'interrupted'}

    asyncio.run(check())


def test_actual_langchain_serializes_cloud_schema_and_uses_local_embedding_dimensions(monkeypatch):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        assert request.url.path.endswith('/chat/completions'), 'Cloud embedding calls are forbidden'
        if body.get('stream'):
            payload = 'data: ' + json.dumps(stream_chunk()) + '\n\ndata: [DONE]\n\n'
            return httpx.Response(200, headers={'content-type': 'text/event-stream'},
                                  content=payload.encode())
        quiz = {'title': 'offline quiz', 'questions': [
            {'question': f'question {index}', 'options': ['A', 'B', 'C', 'D'], 'correct_index': 0,
             'explanation': 'source explanation', 'citation_ids': ['source']} for index in range(5)]}
        return httpx.Response(200, json={
            'id': 'offline-test', 'object': 'chat.completion', 'created': 0,
            'model': body['model'], 'choices': [{'index': 0, 'finish_reason': 'stop',
                'message': {'role': 'assistant', 'content': json.dumps(quiz)}}]})

    async def check():
        provider = mock_provider(handler, monkeypatch)
        assert ''.join([part async for part in provider.stream_chat(
            [{'role': 'user', 'content': 'Python'}])]) == 'partial answer'
        result = await provider.quiz([{'id': 'source', 'material_name': 'notes.txt',
                              'locator': 'page 1', 'text': 'Python indentation'}], 'medium', '')
        assert len(result['questions']) == 5
        vectors = await provider.embed(['Python'])
        assert len(vectors) == 1 and len(vectors[0]) == 1024
        assert provider.models.encode_calls == [['Python']]

    asyncio.run(check())
    chat_requests = [body for path, body in requests if path.endswith('/chat/completions')]
    assert len(chat_requests) == 2
    assert all(body['model'] == 'qwen3.8-max-0902' for body in chat_requests)
    assert all(body['enable_thinking'] is False for body in chat_requests)
    response_format = chat_requests[1]['response_format']
    assert response_format['type'] == 'json_schema'
    assert response_format['json_schema']['strict'] is True
    assert response_format['json_schema']['schema'] == QUIZ_SCHEMA
    questions = response_format['json_schema']['schema']['properties']['questions']
    assert questions['minItems'] == questions['maxItems'] == 5
    assert len(requests) == 2

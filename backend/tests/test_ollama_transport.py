"""Real LangChain/SDK requests to a private loopback Ollama protocol server."""
import asyncio
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anyio
import httpx
import pytest

from actfrist.model_router import DEFAULTS, QUIZ_SCHEMA, LangChainDriver


QUIZ = {'title': 'Transport quiz', 'questions': [
    {'question': f'Question {index}', 'options': ['A', 'B', 'C', 'D'],
     'correct_index': 0, 'explanation': 'Source evidence', 'citation_ids': ['source']}
    for index in range(5)]}


@contextmanager
def ollama_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append((self.path, body))
            answer = json.dumps(QUIZ) if isinstance(body.get('format'), dict) else 'Final answer'
            thinking = {'model': body['model'], 'done': False,
                        'message': {'role': 'assistant', 'content': '', 'thinking': 'PRIVATE reasoning'}}
            final = {'model': body['model'], 'done': True,
                     'message': {'role': 'assistant', 'content': answer,
                                 'thinking': 'PRIVATE reasoning'},
                     'prompt_eval_count': 3, 'eval_count': 5}
            payload = ('\n'.join(json.dumps(part) for part in [thinking, final]) + '\n'
                       if body.get('stream') else json.dumps(final)).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/x-ndjson' if body.get('stream') else 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', requests
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


@pytest.mark.parametrize('operation', ['stream', 'text', 'quiz'])
def test_local_requests_disable_thinking_and_return_only_final_content(operation):
    with ollama_server() as (url, requests):
        driver = LangChainDriver('ollama', {**DEFAULTS, 'ollama_base_url': url,
                                          'ollama_model': 'qwen3.5:4b'})

        async def check():
            messages = [{'role': 'user', 'content': 'Source evidence'}]
            if operation == 'stream':
                result = ''.join([part async for part in driver.stream(messages)])
            elif operation == 'text':
                result = await driver.text(messages, 37)
            else:
                result = await driver.quiz('Source evidence')
            assert result == (QUIZ if operation == 'quiz' else 'Final answer')
            assert 'PRIVATE' not in json.dumps(result)

        asyncio.run(check())
        assert len(requests) == 1
        path, body = requests[0]
        assert path == '/api/chat'
        assert body.get('think') is False, 'Actual Ollama request must disable thinking'
        assert body['model'] == 'qwen3.5:4b'
        assert body['options']['num_ctx'] == 8192
        assert body['options']['num_predict'] == {'stream': 2200, 'text': 37, 'quiz': 3500}[operation]
        if operation == 'quiz':
            assert body['format'] == {**QUIZ_SCHEMA, 'title': 'study_quiz'}


def test_local_cancellation_completes_response_and_client_cleanup(monkeypatch):
    class Upstream(httpx.AsyncByteStream):
        def __init__(self):
            self.waiting = asyncio.Event()
            self.closed = False

        async def __aiter__(self):
            yield (json.dumps({'model': 'qwen3.5:4b', 'done': False,
                               'message': {'role': 'assistant', 'content': 'Partial'}}) + '\n').encode()
            self.waiting.set()
            await asyncio.Event().wait()

        async def aclose(self):
            await asyncio.sleep(0)
            self.closed = True

    async def check():
        upstream, clients = Upstream(), []
        original_async, original_sync = httpx.AsyncClient, httpx.Client

        def handler(request):
            return httpx.Response(200, stream=upstream, headers={'content-type': 'application/x-ndjson'})

        class OfflineAsync(original_async):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs, transport=httpx.MockTransport(handler))
                clients.append(self)

        class OfflineSync(original_sync):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs, transport=httpx.MockTransport(handler))
                clients.append(self)

        monkeypatch.setattr(httpx, 'AsyncClient', OfflineAsync)
        monkeypatch.setattr(httpx, 'Client', OfflineSync)
        received = []

        async def consume():
            async for part in LangChainDriver('ollama', DEFAULTS).stream([]):
                received.append(part)

        async with anyio.create_task_group() as group:
            group.start_soon(consume)
            await asyncio.wait_for(upstream.waiting.wait(), 5)
            group.cancel_scope.cancel()
        assert received == ['Partial']
        assert upstream.closed, 'Response cleanup must finish under AnyIO cancellation'
        assert len(clients) == 2 and all(client.is_closed for client in clients)

    asyncio.run(check())

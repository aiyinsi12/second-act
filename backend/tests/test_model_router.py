import asyncio
import json

import pytest

from actfrist.cloud import DEFAULTS, CloudError, ModelRouter, Settings


class Models:
    def encode(self, texts):
        return {'dense': [[1.0]+[0.0]*1023 for _ in texts], 'sparse': [{1:1.0} for _ in texts]}


class Driver:
    def __init__(self, label, stream_error=None, partial=False, quiz_error=False):
        self.label, self.stream_error, self.partial, self.quiz_error = label, stream_error, partial, quiz_error
        self.calls = 0
        self.closed = False

    async def stream(self, messages):
        self.calls += 1
        try:
            if self.partial:
                yield '本地片段'
            if self.stream_error:
                raise self.stream_error
            yield self.label
        finally:
            self.closed = True

    async def text(self, messages, max_tokens=64):
        return self.label

    async def quiz(self, prompt):
        self.calls += 1
        if self.quiz_error:
            return {'questions': []}
        return {'title':'测试练习','questions':[
            {'question':f'题目{i}', 'options':['A','B','C','D'], 'correct_index':0,
             'explanation':'来自资料', 'citation_ids':['chunk']} for i in range(5)]}


def router(local, cloud, **changes):
    return ModelRouter({**DEFAULTS,'api_key':'offline-test',**changes}, models=Models(),
                       driver_factory=lambda kind: local if kind=='ollama' else cloud)


def test_fallback_before_first_text_only():
    local=Driver('local', CloudError('本地连接失败',503))
    cloud=Driver('cloud')
    provider=router(local,cloud)
    async def check():
        assert ''.join([text async for text in provider.stream_chat([])])=='cloud'
    asyncio.run(check())
    assert local.closed and cloud.closed
    assert provider.last_route['provider']=='openai'
    assert provider.last_route['fallback'] is True


def test_failure_after_text_does_not_mix_models():
    local=Driver('local', CloudError('本地中途故障',503), partial=True)
    cloud=Driver('cloud')
    provider=router(local,cloud)
    async def check():
        received=[]
        with pytest.raises(CloudError):
            async for text in provider.stream_chat([]):
                received.append(text)
        assert received==['本地片段']
    asyncio.run(check())
    assert cloud.calls==0 and local.closed


def test_cancel_does_not_trigger_cloud_fallback():
    local=Driver('local', asyncio.CancelledError())
    cloud=Driver('cloud')
    async def check():
        with pytest.raises(asyncio.CancelledError):
            async for _ in router(local,cloud).stream_chat([]):
                pass
    asyncio.run(check())
    assert cloud.calls==0


def test_quiz_invalid_local_switches_on_next_bounded_attempt():
    local=Driver('local',quiz_error=True)
    cloud=Driver('cloud')
    provider=router(local,cloud)
    citations=[{'id':'chunk','material_name':'测试','locator':'第一章','text':'原文'}]
    async def check():
        with pytest.raises(ValueError):
            await provider.quiz(citations,'medium','')
        data=await provider.quiz(citations,'medium','')
        assert len(data['questions'])==5
    asyncio.run(check())
    assert local.calls==1 and cloud.calls==1
    assert provider.last_route['fallback'] is True


def test_local_only_needs_no_cloud_key():
    local=Driver('local')
    cloud=Driver('cloud')
    provider=router(local,cloud,provider='ollama',api_key='')
    async def check():
        assert ''.join([text async for text in provider.stream_chat([])])=='local'
        assert len((await provider.embed(['原文']))[0])==1024
    asyncio.run(check())
    assert cloud.calls==0


def test_settings_migrates_embedding_and_keeps_key_private(tmp_path):
    (tmp_path/'model_settings.json').write_text(json.dumps({'api_key':'kept-key','embedding_model':'text-embedding-v4'}))
    settings=Settings(tmp_path)
    assert settings.snapshot()['api_key']=='kept-key'
    assert settings.public()['embedding_model']=='BAAI/bge-m3'
    assert settings.public()['provider']=='local_first'
    assert 'kept-key' not in json.dumps(settings.public())
    settings.save({'provider':'ollama','api_key':''})
    assert settings.snapshot()['api_key']=='kept-key'

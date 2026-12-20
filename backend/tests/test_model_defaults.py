"""Desktop defaults and explicit configuration precedence without private files."""
from actfrist.base import config
from actfrist.main import ModelRequest
from actfrist.model_router import DEFAULTS, Settings


def test_desktop_model_defaults_agree_across_settings_runtime_and_request(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PROJECT_ROOT', tmp_path)
    monkeypatch.delenv('OLLAMA_MODEL', raising=False)
    monkeypatch.delenv('OLLAMA_BASE_URL', raising=False)
    monkeypatch.setenv('MYSQL_PASSWORD', 'offline-placeholder')
    runtime = config.runtime_config()
    settings = Settings(tmp_path).snapshot()
    request = ModelRequest(base_url=DEFAULTS['base_url'], chat_model=DEFAULTS['chat_model'])
    assert runtime.ollama_model == settings['ollama_model'] == request.ollama_model == 'qwen3.5:4b'
    assert runtime.ollama_base_url == settings['ollama_base_url'] == request.ollama_base_url == 'http://127.0.0.1:11434'
    assert settings['provider'] == 'local_first'
    assert settings['chat_model'] == 'qwen3.8-max-0902'


def test_desktop_defaults_preserve_explicit_runtime_and_saved_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setenv('MYSQL_PASSWORD', 'offline-placeholder')
    monkeypatch.setenv('OLLAMA_MODEL', 'explicit-model')
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')
    runtime = config.runtime_config()
    assert runtime.ollama_model == 'explicit-model'
    assert runtime.ollama_base_url == 'http://127.0.0.1:11434'
    settings = Settings(tmp_path)
    settings.save({'ollama_model': 'saved-model', 'ollama_base_url': 'http://saved.invalid:11434'})
    restored = Settings(tmp_path).snapshot()
    assert restored['ollama_model'] == 'saved-model'
    assert restored['ollama_base_url'] == 'http://saved.invalid:11434'

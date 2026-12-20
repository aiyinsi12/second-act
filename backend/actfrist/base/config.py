"""INI < project .env < process environment, without exposing credentials."""
from configparser import ConfigParser
from dataclasses import dataclass, field
import os
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def read_env(path: Path) -> dict[str, str]:
    values = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("\"'")
    return values


@dataclass(frozen=True)
class RuntimeConfig:
    mysql_host: str
    mysql_port: int
    mysql_user: str
    mysql_password: str = field(repr=False)
    mysql_database: str
    redis_url: str = field(repr=False)
    milvus_uri: str
    milvus_collection: str
    models_dir: Path
    ollama_base_url: str
    ollama_model: str
    app_data_dir: Path
    mysql_root_password: str = field(default="", repr=False)
    embedding_batch_size: int = 4
    torch_threads: int = 4


def runtime_config(data_dir=None) -> RuntimeConfig:
    ini = ConfigParser(interpolation=None)
    ini.read(PROJECT_ROOT / "config.ini", encoding="utf-8-sig")
    values = {key.upper(): value for section in ini.sections() for key, value in ini[section].items()}
    values.update(read_env(PROJECT_ROOT / ".env"))
    values.update(os.environ)

    def get(key, default=""):
        return values.get(key, default)

    def number(key, default):
        value = int(get(key, str(default)))
        if value < 1:
            raise ValueError(f"{key} must be positive")
        return value

    def path(value):
        result = Path(value).expanduser()
        return result if result.is_absolute() else PROJECT_ROOT / result

    password = get("MYSQL_PASSWORD")
    if not password:
        raise RuntimeError("MYSQL_PASSWORD is required; run scripts/bootstrap_environment.py")
    redis_password = get("REDIS_PASSWORD")
    redis_auth = f":{quote(redis_password, safe='')}@" if redis_password else ""
    redis_url = get("REDIS_URL", f"redis://{redis_auth}{get('REDIS_HOST', '127.0.0.1')}:{number('REDIS_PORT', 16379)}/0")
    return RuntimeConfig(
        mysql_host=get("MYSQL_HOST", "127.0.0.1"), mysql_port=number("MYSQL_PORT", 13306),
        mysql_user=get("MYSQL_USER", "actfrist"), mysql_password=password,
        mysql_database=get("MYSQL_DATABASE", "actfrist"), redis_url=redis_url,
        milvus_uri=get("MILVUS_URI", "http://127.0.0.1:19530"),
        milvus_collection=get("MILVUS_COLLECTION", "actfrist_chunks"),
        models_dir=path(get("MODELS_DIR", "models")),
        ollama_base_url=get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=get("OLLAMA_MODEL", "qwen3.5:4b"),
        app_data_dir=path(str(data_dir) if data_dir is not None else get("APP_DATA_DIR", "data")),
        mysql_root_password=get("MYSQL_ROOT_PASSWORD"),
        embedding_batch_size=number("EMBEDDING_BATCH_SIZE", 4), torch_threads=number("TORCH_THREADS", 4),
    )

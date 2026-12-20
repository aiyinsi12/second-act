"""Generate local credentials once. Existing .env is never overwritten."""
import argparse
from pathlib import Path
import secrets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ollama-models-dir", default="D:/Work/ollama/models")
    parser.add_argument("--ollama-model", default="qwen3.5:4b")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root / ".env"
    if target.exists():
        print("Existing .env preserved; credentials were not printed.")
        return
    content = (root / ".env.example").read_text(encoding="utf-8")
    for key in ("MYSQL_PASSWORD", "MYSQL_ROOT_PASSWORD", "REDIS_PASSWORD", "MINIO_ROOT_PASSWORD"):
        content = content.replace(f"{key}=\n", f"{key}={secrets.token_hex(24)}\n")
    content = content.replace("MODELS_DIR=models", f"MODELS_DIR={Path(args.models_dir).absolute().as_posix()}")
    content = content.replace("APP_PORT=8765", f"APP_PORT={args.port}")
    content = content.replace("OLLAMA_MODELS=D:/Work/ollama/models", f"OLLAMA_MODELS={Path(args.ollama_models_dir).resolve().as_posix()}")
    content = content.replace("OLLAMA_MODEL=qwen3.5:4b", f"OLLAMA_MODEL={args.ollama_model}")
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    target.chmod(0o600)
    print("Created local .env with random credentials; credentials were not printed.")


if __name__ == "__main__":
    main()

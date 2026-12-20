"""Lightweight local runtime for demos without Docker, MySQL, or model weights."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .rag_qa.core.vector_store import VectorStore
from .storage import dumps, uid


LOCAL_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS materials (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        subject TEXT NOT NULL,
        fingerprint TEXT NOT NULL,
        status TEXT NOT NULL,
        error TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(subject, fingerprint)
    )""",
    """CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        material_id TEXT NOT NULL,
        text TEXT NOT NULL,
        locator TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        indexed INTEGER NOT NULL DEFAULT 0,
        embedding_model TEXT,
        FOREIGN KEY(material_id) REFERENCES materials(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS chunk_children (
        id TEXT PRIMARY KEY,
        chunk_id TEXT NOT NULL,
        text TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        UNIQUE(chunk_id, ordinal),
        FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS faq (
        id TEXT PRIMARY KEY,
        material_id TEXT NOT NULL,
        chunk_id TEXT NOT NULL,
        subject TEXT NOT NULL,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        signature BLOB NOT NULL UNIQUE,
        FOREIGN KEY(material_id) REFERENCES materials(id) ON DELETE CASCADE,
        FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        id TEXT NOT NULL UNIQUE,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        status TEXT NOT NULL,
        citations TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS questions (
        id TEXT PRIMARY KEY,
        subject TEXT NOT NULL,
        question TEXT NOT NULL,
        options TEXT NOT NULL,
        correct_index INTEGER NOT NULL,
        explanation TEXT NOT NULL,
        citations TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS quizzes (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        subject TEXT NOT NULL,
        difficulty TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS quiz_questions (
        quiz_id TEXT NOT NULL,
        question_id TEXT NOT NULL,
        ordinal INTEGER NOT NULL,
        PRIMARY KEY(quiz_id, question_id),
        UNIQUE(quiz_id, ordinal),
        FOREIGN KEY(quiz_id) REFERENCES quizzes(id) ON DELETE CASCADE,
        FOREIGN KEY(question_id) REFERENCES questions(id)
    )""",
    """CREATE TABLE IF NOT EXISTS attempts (
        id TEXT PRIMARY KEY,
        quiz_id TEXT NOT NULL,
        submission_id TEXT NOT NULL UNIQUE,
        correct INTEGER NOT NULL,
        total INTEGER NOT NULL,
        result TEXT NOT NULL,
        created_at TEXT NOT NULL,
        FOREIGN KEY(quiz_id) REFERENCES quizzes(id)
    )""",
    """CREATE TABLE IF NOT EXISTS wrong_book (
        id TEXT PRIMARY KEY,
        question_id TEXT NOT NULL UNIQUE,
        selected INTEGER,
        wrong_count INTEGER NOT NULL,
        mastered INTEGER NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY(question_id) REFERENCES questions(id)
    )""",
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _faq_signature(subject, question, answer):
    content = json.dumps(
        [subject, question, answer],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).digest()


def _translate_mysql(sql):
    """Translate the few MySQL-only upsert statements used by the app."""
    if "ON DUPLICATE KEY UPDATE id=faq.id" in sql:
        return re.sub(r"\s+ON DUPLICATE KEY UPDATE.*", "", sql, flags=re.S).replace(
            "INSERT INTO faq",
            "INSERT OR IGNORE INTO faq",
            1,
        )
    if "wrong_count=wrong_book.wrong_count+1" in sql:
        base = re.sub(r"\s+ON DUPLICATE KEY UPDATE.*", "", sql, flags=re.S)
        return base + """
            ON CONFLICT(question_id) DO UPDATE SET
                selected=excluded.selected,
                wrong_count=wrong_book.wrong_count+1,
                mastered=0,
                updated_at=excluded.updated_at
        """
    return sql


class _StatementResult:
    def __init__(self, cursor):
        self.rowcount = cursor.rowcount
        self.lastrowid = cursor.lastrowid
        self._rows = cursor.fetchall() if cursor.description else ()
        self._offset = 0

    def fetchone(self):
        if self._offset >= len(self._rows):
            return None
        row = self._rows[self._offset]
        self._offset += 1
        return row

    def fetchall(self):
        rows = self._rows[self._offset:]
        self._offset = len(self._rows)
        return rows


class _LocalTransaction:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, sql, args=()):
        cursor = self.connection.execute(_translate_mysql(sql), tuple(args))
        return _StatementResult(cursor)

    def executemany(self, sql, rows):
        cursor = self.connection.executemany(_translate_mysql(sql), rows)
        return _StatementResult(cursor)

    def acquire_lock(self, _namespace, _identifier, _timeout=30):
        # Local transactions are serialized by LocalStorage's process-wide lock.
        return None

    def release_locks(self):
        return None


class LocalStorage:
    """SQLite implementation of the subset of Storage used by the application."""

    def __init__(self, directory, config=None):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.path = self.directory / "actfrist_local.sqlite3"
        self._lock = threading.RLock()

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self):
        with self._lock, self._connection() as connection:
            for statement in LOCAL_SCHEMA:
                connection.execute(statement)

    @contextmanager
    def connect(self):
        with self._lock, self._connection() as connection:
            yield _LocalTransaction(connection)

    @staticmethod
    def _dict(row):
        return dict(row) if row is not None else None

    def all(self, sql, args=()):
        with self.connect() as connection:
            return [
                self._dict(row)
                for row in connection.execute(sql, args).fetchall()
            ]

    def one(self, sql, args=()):
        with self.connect() as connection:
            return self._dict(connection.execute(sql, args).fetchone())

    def execute(self, sql, args=()):
        with self.connect() as connection:
            return connection.execute(sql, args).rowcount

    def insert_faq(self, rows):
        values = [(*row, _faq_signature(*row[3:6])) for row in rows]
        if not values:
            return 0
        with self.connect() as connection:
            return connection.executemany(
                """INSERT INTO faq
                (id,material_id,chunk_id,subject,question,answer,signature)
                VALUES (?,?,?,?,?,?,?)
                ON DUPLICATE KEY UPDATE id=faq.id""",
                values,
            ).rowcount

    def citation(self, chunk_id):
        return self.one(
            """SELECT c.id,c.material_id,m.name material_name,m.subject,c.text,c.locator
               FROM chunks c JOIN materials m ON m.id=c.material_id WHERE c.id=?""",
            (chunk_id,),
        )

    def vector_citation(self, vector_id):
        parent = self.one(
            """SELECT c.id,c.material_id,m.name material_name,m.subject,c.text,c.locator
               FROM chunk_children s JOIN chunks c ON c.id=s.chunk_id
               JOIN materials m ON m.id=c.material_id WHERE s.id=?""",
            (vector_id,),
        )
        return parent if parent is not None else self.citation(vector_id)

    def create_session(self, title="新的学习对话"):
        session = {
            "id": uid(),
            "title": title,
            "created_at": _now(),
            "updated_at": _now(),
        }
        self.execute(
            "INSERT INTO sessions (id,title,created_at,updated_at) VALUES (?,?,?,?)",
            tuple(session.values()),
        )
        return session

    def add_message(self, session_id, role, content="", status="complete", citations=None):
        message_id = uid()
        timestamp = _now()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO messages
                (id,session_id,role,content,status,citations,created_at)
                VALUES (?,?,?,?,?,?,?)""",
                (
                    message_id,
                    session_id,
                    role,
                    content,
                    status,
                    dumps(citations or []),
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE sessions SET updated_at=? WHERE id=?",
                (timestamp, session_id),
            )
        return message_id

    def finish_message(self, message_id, content, status):
        self.execute(
            "UPDATE messages SET content=?,status=? WHERE id=?",
            (content, status, message_id),
        )

    def messages(self, session_id):
        rows = self.all(
            """SELECT id,role,content,status,citations,created_at FROM messages
               WHERE session_id=? ORDER BY created_at,seq""",
            (session_id,),
        )
        for row in rows:
            row["citations"] = json.loads(row["citations"])
        return rows

    def recover(self):
        with self.connect() as connection:
            connection.execute(
                "UPDATE messages SET status='interrupted' WHERE status='streaming'"
            )
            connection.execute(
                """UPDATE materials SET status='pending_embedding'
                   WHERE status='parsing' AND EXISTS (
                       SELECT 1 FROM chunks WHERE material_id=materials.id
                   )"""
            )
            connection.execute(
                """UPDATE materials SET status='failed',
                   error='上次解析被中断，请重新上传。' WHERE status='parsing'"""
            )


class LocalModels:
    """Deterministic lightweight encoder for local demo retrieval."""

    batch_size = 4

    def encode(self, texts):
        dense_rows, sparse_rows = [], []
        for text in texts:
            normalized = text.lower()
            tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized)
            tokens += [left + right for left, right in zip(tokens, tokens[1:])]
            if not tokens:
                tokens = [normalized or "empty"]

            dense = [0.0] * 1024
            sparse = {}
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
                dense_index = int.from_bytes(digest[:4], "big") % 1024
                dense[dense_index] += 1.0 if digest[4] % 2 else -1.0
                sparse_index = int.from_bytes(digest[5:9], "big") % 100_000 + 1
                sparse[sparse_index] = sparse.get(sparse_index, 0.0) + 1.0

            norm = sum(value * value for value in dense) ** 0.5
            dense_rows.append([value / norm for value in dense])
            sparse_rows.append(sparse)
        return {"dense": dense_rows, "sparse": sparse_rows}

    def rerank(self, query, texts):
        if not texts:
            return []
        query_vector = self.encode([query])["dense"][0]
        return [
            sum(left * right for left, right in zip(query_vector, vector))
            for vector in self.encode(texts)["dense"]
        ]

    def classify(self, _query):
        return {"category": "通用知识", "confidence": 0.9}

    def status(self):
        return {
            "embedding_model": "lightweight-local",
            "device": "cpu",
            "encoder_loaded": True,
            "reranker_loaded": True,
            "classifier_loaded": True,
            "models_present": True,
        }


class _MemoryClient:
    def close(self):
        return None


class MemoryCache:
    """Thread-safe in-memory replacement for the optional Redis cache."""

    def __init__(self):
        self.lock = threading.RLock()
        self.version = 0
        self.values = {}
        self.client = _MemoryClient()

    def generation(self):
        with self.lock:
            return self.version

    def _key(self, kind, query, subject, ids, limit):
        return (
            self.version,
            kind,
            query,
            subject,
            tuple(sorted(set(ids or []))),
            limit,
        )

    def get(self, kind, query, subject, ids, limit=None):
        with self.lock:
            value = self.values.get(self._key(kind, query, subject, ids, limit))
            return json.loads(json.dumps(value)) if value is not None else None

    def set(self, kind, query, subject, ids, value, limit=None):
        with self.lock:
            self.values[self._key(kind, query, subject, ids, limit)] = (
                json.loads(json.dumps(value))
            )

    def set_if_current(self, kind, query, subject, ids, value, limit, generation):
        with self.lock:
            if generation == self.version:
                self.values[self._key(kind, query, subject, ids, limit)] = (
                    json.loads(json.dumps(value))
                )

    def invalidate(self):
        with self.lock:
            self.version += 1
            self.values.clear()


@dataclass(frozen=True)
class LocalConfig:
    app_data_dir: Path
    milvus_uri: str
    local_mode: bool = True
    milvus_collection: str = "actfrist_chunks"
    models_dir: Path = Path("models")
    mysql_database: str = "actfrist_local"
    redis_url: str = "memory://local"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3.5:4b"
    embedding_batch_size: int = 4
    torch_threads: int = 4


def build_local_app(create_app):
    """Construct the full FastAPI app with local substitutes for external services."""
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data" / "local"
    data_dir.mkdir(parents=True, exist_ok=True)

    config = LocalConfig(
        app_data_dir=data_dir,
        milvus_uri=str(data_dir / "milvus_local.db"),
        models_dir=project_root / "models",
    )
    models = LocalModels()
    cache = MemoryCache()
    storage = LocalStorage(data_dir, config=config)
    vector_store = VectorStore(config, models, storage=storage, cache=cache)

    app = create_app(
        data_dir=data_dir,
        seed_dir=project_root / "samples",
        config=config,
        storage=storage,
        models=models,
        vector_store=vector_store,
        cache=cache,
        auto_index_seed=True,
    )
    return app

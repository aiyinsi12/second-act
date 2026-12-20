"""Real, private MySQL databases plus controlled local retrieval dependencies."""
import re
import json
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pymysql

_databases = {}


class ControlledLocalModels:
    def __init__(self):
        self.encode_calls = []

    def encode(self, texts):
        self.encode_calls.append(list(texts))
        return {'dense': [[1.0] + [0.0] * 1023 for _ in texts],
                'sparse': [{1: 1.0} for _ in texts]}

    def classify(self, query):
        return {'category': '通用知识', 'confidence': 0.99}

    def rerank(self, query, texts):
        return [0.9] * len(texts)

    def status(self):
        return {'encoder': 'controlled', 'reranker': 'controlled', 'classifier': 'controlled'}


class ControlledCache:
    def __init__(self):
        self.version, self.values = 0, {}
        self.lock = threading.RLock()

    def generation(self):
        with self.lock:
            return self.version

    def _key(self, kind, query, subject, ids, limit):
        return (self.version, kind, query, subject, tuple(sorted(set(ids or []))), limit)

    def get(self, kind, query, subject, ids, limit=None):
        with self.lock:
            return self.values.get(self._key(kind, query, subject, ids, limit))

    def set_if_current(self, kind, query, subject, ids, value, limit, generation):
        with self.lock:
            if generation == self.version:
                self.values[self._key(kind, query, subject, ids, limit)] = json.loads(json.dumps(value))

    def invalidate(self):
        with self.lock:
            self.version += 1
            self.values.clear()


class ControlledVectorStore:
    def __init__(self, models, cache):
        self.models, self.cache = models, cache
        self.lock = threading.RLock()
        self.rows = {}

    def ensure(self):
        pass

    def upsert(self, chunks):
        with self.lock:
            self.models.encode([chunk['text'] for chunk in chunks])
            self.rows.update((chunk['id'], dict(chunk)) for chunk in chunks)

    def search(self, query, subject=None, material_ids=None, limit=20):
        with self.lock:
            return [dict(row) for row in self.rows.values()
                    if (not subject or row['subject'] == subject)
                    and (not material_ids or row['material_id'] in material_ids)][:limit]

    def delete_material(self, material_id):
        with self.lock:
            self.rows = {key: row for key, row in self.rows.items() if row['material_id'] != material_id}

    def clear(self):
        with self.lock:
            self.rows.clear()

    def count(self):
        with self.lock:
            return len(self.rows)


def dependencies_for(directory):
    from actfrist.base.config import runtime_config
    directory = Path(directory).resolve()
    if directory not in _databases:
        config = runtime_config(directory)
        name = 'actfrist_api_test_' + uuid.uuid4().hex
        admin = pymysql.connect(host=config.mysql_host, port=config.mysql_port, user='root',
                                password=config.mysql_root_password, autocommit=True)
        try:
            with admin.cursor() as cursor:
                cursor.execute(f'CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_bin')
            config = replace(config, mysql_database=name, mysql_user='root',
                             mysql_password=config.mysql_root_password)
            models, cache = ControlledLocalModels(), ControlledCache()
            _databases[directory] = SimpleNamespace(config=config, admin=admin, models=models,
                cache=cache, vectors=ControlledVectorStore(models, cache))
        except BaseException:
            admin.close()
            raise
    return _databases[directory]


def controlled_app(directory, provider=None, seed_dir=None):
    from actfrist.main import create_app
    from actfrist.storage import Storage
    dependencies = dependencies_for(directory)
    storage = Storage(directory, config=dependencies.config)
    return create_app(data_dir=directory, provider=provider, seed_dir=seed_dir,
        config=dependencies.config, storage=storage, models=dependencies.models,
        vector_store=dependencies.vectors, cache=dependencies.cache)


def cleanup_databases():
    for directory, dependencies in list(_databases.items()):
        name = dependencies.config.mysql_database
        # The only destructive command is guarded by the exact generated name shape.
        assert re.fullmatch(r'actfrist_api_test_[0-9a-f]{32}', name)
        try:
            with dependencies.admin.cursor() as cursor:
                cursor.execute(f'DROP DATABASE `{name}`')
        finally:
            dependencies.admin.close()
            del _databases[directory]

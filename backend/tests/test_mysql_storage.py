"""MySQL integration tests create/drop only a random, private test database."""
import importlib.util
import asyncio
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

from actfrist import storage as storage_module
from actfrist.storage import Storage, dumps, now, uid


def test_placeholder_conversion_preserves_quoted_literals_and_comments():
    convert = getattr(storage_module, 'convert_placeholders', None)
    assert callable(convert), 'MySQL adapter must preserve SQL literals when binding qmarks'
    assert convert("SELECT '?' AS literal, ? AS value, '10%' AS pattern -- ?\n/* ? */") == (
        "SELECT '?' AS literal, %s AS value, '10%%' AS pattern -- ?\n/* ? */")


def test_storage_constructor_does_not_open_database_or_create_sqlite(tmp_path, monkeypatch):
    import pymysql
    def forbidden_connection(**kwargs):
        raise AssertionError('Constructor tried to connect')
    monkeypatch.setattr(pymysql, 'connect', forbidden_connection)
    storage = Storage(tmp_path, config=SimpleNamespace(mysql_database='not-opened'))
    assert storage.directory == tmp_path.resolve()
    assert not storage.path.exists()


def test_generation_preserves_provider_failure_and_hides_internal_citation_state():
    from actfrist.cloud import CloudError
    from actfrist.learning import Learning
    citation = dict(id=uid(), material_id=uid(), material_name='source', subject='python',
                    text='source text', locator='p1', indexed=1, embedding_model='bge-m3')
    class Retrieval:
        def candidates(self, subject, material_ids):
            return [citation]
    class Provider:
        calls = 0
        async def quiz(self, citations, difficulty, topic):
            self.calls += 1
            assert set(citations[0]) == {'id', 'material_id', 'material_name', 'subject', 'text', 'locator'}
            raise CloudError('模型鉴权失败。', 401)
    provider = Provider()
    with pytest.raises(CloudError) as error:
        asyncio.run(Learning(None, Retrieval(), lambda: provider).generate('python', [], 'medium', ''))
    assert error.value.status == 401
    assert str(error.value) == '模型鉴权失败。'
    assert provider.calls == 2


@pytest.fixture
def db(tmp_path):
    if os.environ.get('MYSQL_INTEGRATION') != '1':
        pytest.skip('Set MYSQL_INTEGRATION=1 for the real, isolated MySQL checks')
    import pymysql
    from actfrist.base.config import runtime_config
    config = runtime_config(tmp_path)
    name = 'actfrist_test_' + uid().replace('-', '')
    admin = pymysql.connect(host=config.mysql_host, port=config.mysql_port, user='root',
                            password=config.mysql_root_password, autocommit=True)
    with admin.cursor() as cursor:
        cursor.execute(f'CREATE DATABASE `{name}` CHARACTER SET utf8mb4 COLLATE utf8mb4_bin')
    test_config = replace(config, mysql_database=name, mysql_user='root', mysql_password=config.mysql_root_password)
    try:
        storage = Storage(tmp_path, config=test_config)
        storage.initialize()
        yield storage
    finally:
        assert name.startswith('actfrist_test_')
        with admin.cursor() as cursor:
            cursor.execute(f'DROP DATABASE `{name}`')
        admin.close()


def quiz_fixture(db, count=5):
    quiz_id = uid()
    db.execute('INSERT INTO quizzes VALUES (?,?,?,?,?)', (quiz_id, 'test quiz', 'python', 'medium', now()))
    ids = []
    with db.connect() as connection:
        for ordinal in range(count):
            question_id = uid()
            ids.append(question_id)
            connection.execute('INSERT INTO questions VALUES (?,?,?,?,?,?,?)',
                               (question_id, 'python', f'question {ordinal}', dumps(['A', 'B', 'C', 'D']), 0, 'explanation', '[]'))
            connection.execute('INSERT INTO quiz_questions VALUES (?,?,?)', (quiz_id, question_id, ordinal))
    return quiz_id, ids


def migration_module():
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'migrate_sqlite.py'
    spec = importlib.util.spec_from_file_location('migration_review', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('missing', [None, 'faq', 'attempts.result'])
def test_migration_rejects_empty_or_incomplete_business_schema_before_target_access(db, tmp_path, monkeypatch, missing):
    module = migration_module()
    source = tmp_path / 'incomplete.sqlite3'
    old = sqlite3.connect(source)
    try:
        if missing:
            for table, columns in module.TABLES.items():
                if table != missing:
                    columns = [column for column in columns if f'{table}.{column}' != missing]
                    old.execute(f"CREATE TABLE {table} ({','.join(column + ' TEXT' for column in columns)})")
            old.commit()
    finally:
        old.close()
    def forbidden_connection():
        raise AssertionError('Incomplete source reached the target database')
    monkeypatch.setattr(db, 'connect', forbidden_connection)
    monkeypatch.setattr(db, 'initialize', forbidden_connection)
    with pytest.raises(ValueError, match='Missing SQLite business (tables|columns)'):
        module.migrate(source, db, initialize=True)


@pytest.mark.parametrize('concurrent', [False, True])
def test_trailing_space_submission_ids_remain_distinct(db, concurrent):
    from actfrist.learning import Learning
    learning = Learning(db, None, lambda: None)
    quiz_id, ids = quiz_fixture(db, 1)
    inputs = [('retry-id', {}), ('retry-id ', {ids[0]: 0})]
    gate = Barrier(2)
    def submit(item):
        if concurrent:
            gate.wait()
        submission_id, answers = item
        return learning.submit(quiz_id, submission_id, answers)
    if concurrent:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, inputs))
    else:
        results = [submit(item) for item in inputs]
    assert results[0]['id'] != results[1]['id']
    assert [result['correct'] for result in results] == [0, 1]
    assert db.one('SELECT count(*) n FROM attempts')['n'] == 2
    for (submission_id, answers), result in zip(inputs, results):
        assert learning.submit(quiz_id, submission_id, answers) == result


def test_existing_submission_column_upgrades_without_rewriting_records(db):
    quiz_id, _ = quiz_fixture(db, 1)
    attempt_id = uid()
    db.execute('ALTER TABLE attempts MODIFY submission_id VARCHAR(200) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL')
    db.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?)', (attempt_id, quiz_id, 'existing-id ', 0, 1, '{}', now()))
    db.initialize()
    collation = db.one('''SELECT COLLATION_NAME collation FROM information_schema.COLUMNS
                          WHERE TABLE_SCHEMA=? AND TABLE_NAME='attempts' AND COLUMN_NAME='submission_id' ''', (db.config.mysql_database,))
    assert collation['collation'] == 'utf8mb4_0900_bin'
    assert db.one('SELECT id,submission_id FROM attempts WHERE id=?', (attempt_id,)) == {'id': attempt_id, 'submission_id': 'existing-id '}
    db.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?)', (uid(), quiz_id, 'existing-id', 0, 1, '{}', now()))
    assert db.one('SELECT count(*) n FROM attempts')['n'] == 2


def test_migration_preserves_submission_ids_with_trailing_spaces(db, tmp_path):
    module = migration_module()
    source = tmp_path / 'space-ids.sqlite3'
    quiz_id, first, second = uid(), uid(), uid()
    old = sqlite3.connect(source)
    try:
        for table, columns in module.TABLES.items():
            columns = [column for column in columns if column != 'signature']
            old.execute(f"CREATE TABLE {table} ({','.join(column + ' TEXT' for column in columns)})")
        old.execute('INSERT INTO quizzes VALUES (?,?,?,?,?)', (quiz_id, 'legacy quiz', 'python', 'medium', now()))
        for attempt_id, submission_id in ((first, 'old-retry'), (second, 'old-retry ')):
            old.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?)', (attempt_id, quiz_id, submission_id, 0, 0, '{}', now()))
        old.commit()
    finally:
        old.close()
    counts = module.migrate(source, db)
    assert counts['attempts']['inserted'] == 2
    assert db.one('SELECT submission_id FROM attempts WHERE id=?', (first,))['submission_id'] == 'old-retry'
    assert db.one('SELECT submission_id FROM attempts WHERE id=?', (second,))['submission_id'] == 'old-retry '


def test_transaction_closes_real_cursor_after_every_statement(db, monkeypatch):
    import pymysql
    live, maximum = set(), 0
    original_create = pymysql.connections.Connection.cursor
    original_close = pymysql.cursors.DictCursor.close
    def create(connection, *args, **kwargs):
        nonlocal maximum
        cursor = original_create(connection, *args, **kwargs)
        live.add(id(cursor))
        maximum = max(maximum, len(live))
        return cursor
    def close(cursor):
        try:
            return original_close(cursor)
        finally:
            live.discard(id(cursor))
    monkeypatch.setattr(pymysql.connections.Connection, 'cursor', create)
    monkeypatch.setattr(pymysql.cursors.DictCursor, 'close', close)
    with db.connect() as connection:
        first = connection.execute('SELECT ? value', (0,))
        for value in range(1, 100):
            assert connection.execute('SELECT ? value', (value,)).fetchone()['value'] == value
        # Buffered results remain usable even after another statement closes its driver cursor.
        assert first.fetchone()['value'] == 0
        assert first.fetchone() is None
        connection.executemany('SELECT ? value', [(100,), (101,)])
        with pytest.raises(pymysql.err.ProgrammingError):
            connection.execute('SELECT * FROM nonexistent_cursor_test_table')
        assert len(live) == 0
    assert maximum <= 1
    assert live == set()


def test_concurrent_submission_is_atomic_and_returns_same_result(db):
    from actfrist.learning import Learning
    learning = Learning(db, None, lambda: None)
    quiz_id, ids = quiz_fixture(db)
    gate = Barrier(8)
    def submit(_):
        gate.wait()
        return learning.submit(quiz_id, 'same-submission', {ids[0]: 1})
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(submit, range(8)))
    assert all(item == results[0] for item in results)
    assert learning.stats()['attempts'] == 1
    assert len(learning.wrong_book()) == 5
    assert all(item['wrong_count'] == 1 for item in learning.wrong_book())


def test_submission_id_cannot_be_reused_for_another_quiz(db):
    from actfrist.cloud import CloudError
    from actfrist.learning import Learning
    learning = Learning(db, None, lambda: None)
    first, _ = quiz_fixture(db)
    second, _ = quiz_fixture(db)
    learning.submit(first, 'one-id', {})
    with pytest.raises(CloudError) as error:
        learning.submit(second, 'one-id', {})
    assert error.value.status == 409
    assert learning.stats()['attempts'] == 1


def test_grading_rolls_back_all_writes_and_releases_submission_lock(db):
    from actfrist.learning import Learning
    learning = Learning(db, None, lambda: None)
    quiz_id, _ = quiz_fixture(db)
    db.execute("CREATE TRIGGER reject_attempt BEFORE INSERT ON attempts FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='test rejection'")
    try:
        with pytest.raises(Exception, match='test rejection'):
            learning.submit(quiz_id, 'retry-after-rollback', {})
        assert learning.stats()['attempts'] == 0
        assert learning.wrong_book() == []
    finally:
        db.execute('DROP TRIGGER reject_attempt')
    assert learning.submit(quiz_id, 'retry-after-rollback', {})['total'] == 5


def test_wrong_question_practice_keeps_question_identity_and_mastery(db):
    from actfrist.learning import Learning
    learning = Learning(db, None, lambda: None)
    original, ids = quiz_fixture(db, 1)
    learning.submit(original, 'wrong', {})
    wrong = learning.wrong_book()[0]
    practice = learning.practice(wrong['id'])
    assert practice['questions'][0]['id'] == ids[0]
    assert 'correct_index' not in practice['questions'][0]
    learning.submit(practice['id'], 'correct', {ids[0]: 0})
    assert learning.wrong_book()[0]['mastered'] is True
    assert learning.stats()['unmastered'] == 0


def test_faq_full_content_dedup_and_message_order(db, monkeypatch):
    assert db.one("SELECT '?' literal,? bound,'10%' pattern /* ? */", ('safe?%',)) == {
        'literal': '?', 'bound': 'safe?%', 'pattern': '10%'}
    material_id, chunk_id = uid(), uid()
    db.execute('INSERT INTO materials VALUES (?,?,?,?,?,?,?)', (material_id, '資料', 'python', 'a' * 64, 'ready', None, now()))
    db.execute('INSERT INTO chunks (id,material_id,text,locator,ordinal,indexed) VALUES (?,?,?,?,?,?)', (chunk_id, material_id, '正文', 'p1', 0, 1))
    prefix = '长' * 1200
    row = (uid(), material_id, chunk_id, 'python', prefix + '甲', prefix + '答案')
    db.insert_faq([row, (uid(), *row[1:]), (uid(), material_id, chunk_id, 'python', prefix + '乙', prefix + '答案')])
    assert db.one('SELECT count(*) n FROM faq')['n'] == 2
    assert db.citation(chunk_id)['material_name'] == '資料'
    monkeypatch.setattr(storage_module, 'now', lambda: '2026-10-13T00:00:00+00:00')
    session = db.create_session()
    ids = [db.add_message(session['id'], role, role) for role in ('user', 'assistant', 'user')]
    assert [message['id'] for message in db.messages(session['id'])] == ids
    assert all('seq' not in message for message in db.messages(session['id']))
    from actfrist.learning import Learning
    assert Learning(db, None, None).stats()['indexed_chunks'] == 1


def test_migration_preserves_ids_is_repeatable_and_rolls_back(db, tmp_path):
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'migrate_sqlite.py'
    spec = importlib.util.spec_from_file_location('migration', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / 'old.sqlite3'
    material_id, chunk_id, session_id, message_id = uid(), uid(), uid(), uid()
    with sqlite3.connect(source) as old:
        old.executescript('''CREATE TABLE materials (id TEXT,name TEXT,subject TEXT,fingerprint TEXT,status TEXT,error TEXT,created_at TEXT);
            CREATE TABLE chunks (id TEXT,material_id TEXT,text TEXT,locator TEXT,ordinal INTEGER,embedding BLOB,embedding_model TEXT);
            CREATE TABLE sessions(id TEXT,title TEXT,created_at TEXT,updated_at TEXT);
            CREATE TABLE messages(id TEXT,session_id TEXT,role TEXT,content TEXT,status TEXT,citations TEXT,created_at TEXT);''')
        old.execute('INSERT INTO materials VALUES (?,?,?,?,?,?,?)', (material_id, 'old material', 'python', 'b' * 64, 'ready', None, now()))
        old.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?,?)', (chunk_id, material_id, '正文', '旧页', 0, b'old embedding', 'text-embedding-v4'))
        old.execute('INSERT INTO sessions VALUES (?,?,?,?)', (session_id, 'old', now(), now()))
        old.execute('INSERT INTO messages VALUES (?,?,?,?,?,?,?)', (message_id, session_id, 'assistant', 'answer', 'complete', '[]', now()))
        for table in ('faq', 'questions', 'quizzes', 'quiz_questions', 'attempts', 'wrong_book'):
            columns = [column for column in module.TABLES[table] if column != 'signature']
            old.execute(f"CREATE TABLE {table} ({','.join(column + ' TEXT' for column in columns)})")
        faq_id, question_id, quiz_id, attempt_id, wrong_id = [uid() for _ in range(5)]
        old.execute('INSERT INTO faq VALUES (?,?,?,?,?,?)', (faq_id, material_id, chunk_id, 'python', '问', '答'))
        old.execute('INSERT INTO questions VALUES (?,?,?,?,?,?,?)', (question_id, 'python', '问', '["A","B","C","D"]', 0, '答', '[]'))
        old.execute('INSERT INTO quizzes VALUES (?,?,?,?,?)', (quiz_id, 'old quiz', 'python', 'medium', now()))
        old.execute('INSERT INTO quiz_questions VALUES (?,?,?)', (quiz_id, question_id, 0))
        old.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?)', (attempt_id, quiz_id, 'old-submission', 0, 1, '{"correct":0}', now()))
        old.execute('INSERT INTO wrong_book VALUES (?,?,?,?,?,?)', (wrong_id, question_id, 1, 1, 0, now()))
    old.close()
    first = module.migrate(source, db)
    assert first['chunks']['inserted'] == 1
    assert all(first[table]['inserted'] == 1 for table in module.TABLES)
    for table, record_id in (('faq', faq_id), ('questions', question_id), ('quizzes', quiz_id), ('attempts', attempt_id), ('wrong_book', wrong_id)):
        assert db.one(f'SELECT id FROM {table} WHERE id=?', (record_id,))['id'] == record_id
    assert db.one('SELECT indexed,embedding_model FROM chunks WHERE id=?', (chunk_id,)) == {'indexed': 0, 'embedding_model': None}
    db.execute("UPDATE messages SET content='new activity' WHERE id=?", (message_id,))
    second = module.migrate(source, db)
    assert second['messages']['inserted'] == 0
    assert db.messages(session_id)[0]['content'] == 'new activity'
    with sqlite3.connect(source) as old:
        old.execute('INSERT INTO materials VALUES (?,?,?,?,?,?,?)', (uid(), 'should roll back', 'java', 'c' * 64, 'ready', None, now()))
        old.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?,?)', (uid(), uid(), 'orphan', 'p', 0, None, None))
    old.close()
    with pytest.raises(Exception):
        module.migrate(source, db)
    assert db.one('SELECT count(*) n FROM materials')['n'] == 1

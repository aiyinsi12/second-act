"""MySQL persistence. Every transaction owns a connection and its named locks."""
import hashlib
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .mysql_qa.db.schema import SCHEMA
from .mysql_qa.db.storage import Transaction, convert_placeholders


def now():
    return datetime.now(timezone.utc).isoformat()


def uid():
    return str(uuid.uuid4())


def dumps(value):
    return json.dumps(value, ensure_ascii=False)


def faq_signature(subject, question, answer):
    content = json.dumps([subject, question, answer], ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(content.encode('utf-8')).digest()


class Storage:
    def __init__(self, directory, config=None):
        from .base.config import runtime_config
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.config = config or runtime_config(self.directory)
        # Historical snapshot location retained for compatibility; never opened here.
        self.path = self.directory / 'actfrist.sqlite3'

    def initialize(self):
        with self.connect() as connection:
            for statement in SCHEMA:
                connection.execute(statement)
            column = connection.execute('''SELECT COLLATION_NAME collation FROM information_schema.COLUMNS
                WHERE TABLE_SCHEMA=? AND TABLE_NAME='attempts' AND COLUMN_NAME='submission_id' ''',
                (self.config.mysql_database,)).fetchone()
            # CREATE IF NOT EXISTS does not upgrade a previously initialized schema.
            # NO PAD binary equality matches the exact text hashed for submission locks.
            if column['collation'] != 'utf8mb4_0900_bin':
                connection.execute('''ALTER TABLE attempts MODIFY submission_id
                    VARCHAR(200) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_bin NOT NULL''')

    @contextmanager
    def connect(self):
        import pymysql
        connection = pymysql.connect(
            host=self.config.mysql_host, port=self.config.mysql_port,
            user=self.config.mysql_user, password=self.config.mysql_password,
            database=self.config.mysql_database, charset='utf8mb4',
            cursorclass=pymysql.cursors.DictCursor, autocommit=False,
            connect_timeout=10, read_timeout=60, write_timeout=60,
            init_command='SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED')
        transaction = Transaction(connection, self.config.mysql_database)
        try:
            yield transaction
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            # Release after commit/rollback so waiters never observe a partial grade.
            try:
                transaction.release_locks()
            finally:
                connection.close()

    def all(self, sql, args=()):
        with self.connect() as connection:
            return list(connection.execute(sql, args).fetchall())

    def one(self, sql, args=()):
        with self.connect() as connection:
            return connection.execute(sql, args).fetchone()

    def execute(self, sql, args=()):
        with self.connect() as connection:
            return connection.execute(sql, args).rowcount

    def insert_faq(self, rows):
        values = [(*row, faq_signature(*row[3:6])) for row in rows]
        if not values:
            return 0
        with self.connect() as connection:
            return connection.executemany('''INSERT INTO faq
                (id,material_id,chunk_id,subject,question,answer,signature) VALUES (?,?,?,?,?,?,?)
                ON DUPLICATE KEY UPDATE id=faq.id''', values).rowcount

    def citation(self, chunk_id):
        return self.one('''SELECT c.id,c.material_id,m.name material_name,m.subject,c.text,c.locator
                           FROM chunks c JOIN materials m ON m.id=c.material_id WHERE c.id=?''', (chunk_id,))

    def vector_citation(self, vector_id):
        """Expand a child-vector ID to its parent; accept older parent-vector IDs too."""
        parent = self.one('''SELECT c.id,c.material_id,m.name material_name,m.subject,c.text,c.locator
            FROM chunk_children s JOIN chunks c ON c.id=s.chunk_id
            JOIN materials m ON m.id=c.material_id WHERE s.id=?''',(vector_id,))
        return parent if parent is not None else self.citation(vector_id)

    def create_session(self, title='新的学习对话'):
        session = {'id': uid(), 'title': title, 'created_at': now(), 'updated_at': now()}
        self.execute('INSERT INTO sessions (id,title,created_at,updated_at) VALUES (?,?,?,?)', tuple(session.values()))
        return session

    def add_message(self, session_id, role, content='', status='complete', citations=None):
        message_id = uid()
        timestamp = now()
        with self.connect() as connection:
            connection.execute('''INSERT INTO messages (id,session_id,role,content,status,citations,created_at)
                               VALUES (?,?,?,?,?,?,?)''',
                               (message_id, session_id, role, content, status, dumps(citations or []), timestamp))
            connection.execute('UPDATE sessions SET updated_at=? WHERE id=?', (timestamp, session_id))
        return message_id

    def finish_message(self, message_id, content, status):
        self.execute('UPDATE messages SET content=?,status=? WHERE id=?', (content, status, message_id))

    def messages(self, session_id):
        rows = self.all('''SELECT id,role,content,status,citations,created_at FROM messages
                           WHERE session_id=? ORDER BY created_at,seq''', (session_id,))
        for row in rows:
            row['citations'] = json.loads(row['citations'])
        return rows

    def recover(self):
        """Only server startup recovers abandoned work; opening storage does not."""
        with self.connect() as connection:
            connection.execute("UPDATE messages SET status='interrupted' WHERE status='streaming'")
            connection.execute("UPDATE materials SET status='pending_embedding' WHERE status='parsing' AND EXISTS (SELECT 1 FROM chunks WHERE material_id=materials.id)")
            connection.execute("UPDATE materials SET status='failed',error='上次解析被中断，请重新上传。' WHERE status='parsing'")

"""Online SQLite snapshot -> transactional MySQL import; never migrates old vectors.

Run with PYTHONPATH=backend python scripts/migrate_sqlite.py --source data/actfrist.sqlite3
--data-dir data --database actfrist_staging --snapshot data/migration-snapshot.sqlite3.
The destination database must already exist. Configuration supplies credentials.
"""
import argparse
import json
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from actfrist.storage import Storage, faq_signature


TABLES = {
    'materials': ('id', 'name', 'subject', 'fingerprint', 'status', 'error', 'created_at'),
    'chunks': ('id', 'material_id', 'text', 'locator', 'ordinal', 'indexed', 'embedding_model'),
    'faq': ('id', 'material_id', 'chunk_id', 'subject', 'question', 'answer', 'signature'),
    'sessions': ('id', 'title', 'created_at', 'updated_at'),
    'messages': ('id', 'session_id', 'role', 'content', 'status', 'citations', 'created_at'),
    'questions': ('id', 'subject', 'question', 'options', 'correct_index', 'explanation', 'citations'),
    'quizzes': ('id', 'title', 'subject', 'difficulty', 'created_at'),
    'quiz_questions': ('quiz_id', 'question_id', 'ordinal'),
    'attempts': ('id', 'quiz_id', 'submission_id', 'correct', 'total', 'result', 'created_at'),
    'wrong_book': ('id', 'question_id', 'selected', 'wrong_count', 'mastered', 'updated_at'),
}


def online_snapshot(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_file():
        raise FileNotFoundError('SQLite source does not exist')
    if source == target:
        raise ValueError('Snapshot must not overwrite the live source')
    if target.exists():
        raise FileExistsError('Snapshot output already exists; choose a new snapshot path')
    target.parent.mkdir(parents=True, exist_ok=True)
    # sqlite backup captures a consistent view including committed WAL pages.
    with closing(sqlite3.connect(source.as_uri() + '?mode=ro', uri=True, timeout=30)) as old:
        with closing(sqlite3.connect(target)) as snapshot:
            old.backup(snapshot)
            snapshot.commit()
    return target


def import_snapshot(snapshot, storage, initialize=False):
    counts = {table: {'source': 0, 'inserted': 0, 'skipped': 0} for table in TABLES}
    with closing(sqlite3.connect(Path(snapshot).as_uri() + '?mode=ro', uri=True)) as old:
        old.row_factory = sqlite3.Row
        available = {row[0] for row in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        missing = set(TABLES) - available
        if missing:
            raise ValueError('Missing SQLite business tables: ' + ', '.join(sorted(missing)))
        for table, columns in TABLES.items():
            # These fields are generated for the destination and are not required
            # in the old SQLite schema. Legacy embedding values are discarded.
            generated = {'indexed', 'embedding_model'} if table == 'chunks' else {'signature'} if table == 'faq' else set()
            required = set(columns) - generated
            present = {row['name'] for row in old.execute(f'PRAGMA table_info({table})')}
            missing_columns = required - present
            if missing_columns:
                raise ValueError('Missing SQLite business columns: ' + ', '.join(
                    f'{table}.{column}' for column in sorted(missing_columns)))
        # Reject incomplete sources before either destination DDL or data access.
        if initialize:
            storage.initialize()
        with storage.connect() as connection:
            connection.acquire_lock('migration', 'sqlite-business-records')
            for table, columns in TABLES.items():
                # Old messages used rowid to break identical timestamp ties.
                order = ' ORDER BY created_at,rowid' if table == 'messages' else ''
                for record in old.execute(f'SELECT * FROM {table}{order}'):
                    row = dict(record)
                    counts[table]['source'] += 1
                    identity = ('quiz_id', 'question_id') if table == 'quiz_questions' else ('id',)
                    where = ' AND '.join(f'{column}=?' for column in identity)
                    if connection.execute(f'SELECT 1 existing FROM {table} WHERE {where}', tuple(row[key] for key in identity)).fetchone():
                        counts[table]['skipped'] += 1
                        continue
                    if table == 'materials' and row['status'] in ('ready', 'parsing'):
                        row['status'] = 'pending_embedding'
                        row['error'] = None
                    elif table == 'chunks':
                        row['indexed'], row['embedding_model'] = 0, None
                    elif table == 'faq':
                        row['signature'] = faq_signature(row['subject'], row['question'], row['answer'])
                    elif table == 'messages' and row['status'] == 'streaming':
                        row['status'] = 'interrupted'
                    placeholders = ','.join('?' for _ in columns)
                    # Plain INSERT deliberately rejects content/ID conflicts. Skipping
                    # non-ID uniqueness conflicts could silently lose original UUIDs.
                    connection.execute(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders})",
                                       tuple(row[column] for column in columns))
                    counts[table]['inserted'] += 1
    # Returned only after successful commit. An exception means the entire batch rolled back.
    return counts


def migrate(source, storage, snapshot_path=None, initialize=False):
    if snapshot_path is not None:
        snapshot = online_snapshot(source, snapshot_path)
        return import_snapshot(snapshot, storage, initialize=initialize)
    with tempfile.TemporaryDirectory(prefix='sqlite-migration-', dir=storage.directory) as temporary:
        snapshot = online_snapshot(source, Path(temporary) / 'snapshot.sqlite3')
        return import_snapshot(snapshot, storage, initialize=initialize)


def main():
    from actfrist.base.config import runtime_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--database', required=True, help='Explicit existing target MySQL database')
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    config = replace(runtime_config(args.data_dir), mysql_database=args.database)
    storage = Storage(args.data_dir, config=config)
    try:
        counts = migrate(args.source, storage, args.snapshot, initialize=True)
    except Exception as error:
        print(json.dumps({'status': 'failed', 'inserted': 0, 'batch_rolled_back': True,
                          'error_type': type(error).__name__}, ensure_ascii=False))
        return 1
    print(json.dumps({'status': 'committed', 'database': args.database, 'tables': counts}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

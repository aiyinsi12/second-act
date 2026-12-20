"""LangChain ingestion and SQL/Milvus lifecycle with preserved locators."""
import asyncio
import csv
import hashlib
import json
import logging
from contextlib import nullcontext
from pathlib import Path

from langchain_core.documents import Document
from pymysql.err import IntegrityError

from .cloud import safe_error
from .storage import now,uid
from .rag_qa.edu_document_loaders.loaders import EXTENSIONS,load_documents
from .rag_qa.edu_text_splitter.splitter import split_documents,split_child_documents

SUBJECTS = {'python':'Python','java':'Java','ai':'人工智能'}
MAX_BYTES = 20*1024*1024
logger = logging.getLogger(__name__)


def extract(raw,extension):
    return [(doc.metadata['locator'],doc.page_content) for doc in load_documents(raw,extension)]


def split_sections(sections,size=600,overlap=100):
    docs = [Document(page_content=text,metadata={'locator':locator}) for locator,text in sections]
    return [(doc.metadata['locator'],doc.page_content) for doc in split_documents(docs,size,overlap)]


class Materials:
    def __init__(self,storage,settings,get_provider,vector_store=None):
        self.db,self.settings,self.get_provider,self.vector_store = storage,settings,get_provider,vector_store
        self.cache = getattr(vector_store,'cache',None)

    def _lock(self):
        return getattr(self.vector_store,'lock',None) or nullcontext()

    def _invalidate_cache(self):
        if self.cache:
            self.cache.invalidate()

    def list(self,subject=None):
        where,args = ('WHERE m.subject=?',(subject,)) if subject else ('',())
        return self.db.all(f'''SELECT m.id,m.name,m.subject,m.status,m.created_at,m.error,
            count(c.id) chunk_count,coalesce(sum(c.indexed),0) indexed_count
            FROM materials m LEFT JOIN chunks c ON c.material_id=m.id {where}
            GROUP BY m.id ORDER BY m.created_at DESC''',args)

    def get(self,material_id):
        return next((m for m in self.list() if m['id']==material_id),None)

    def ingest(self,name,subject,raw,entries=None,extension=None):
        fingerprint = hashlib.sha256(raw).hexdigest()
        existing = self.db.one('SELECT id FROM materials WHERE subject=? AND fingerprint=?',(subject,fingerprint))
        if existing:
            return {**self.get(existing['id']),'duplicate':True}
        sections = entries if entries is not None else split_sections(extract(raw,extension or Path(name).suffix.lower()))
        if not sections:
            raise ValueError('资料没有可提取的文字，请检查文件内容或扫描清晰度。')
        material_id = uid()
        try:
            with self.db.connect() as connection:
                connection.execute('''INSERT INTO materials
                    (id,name,subject,fingerprint,status,error,created_at) VALUES (?,?,?,?,?,?,?)''',
                    (material_id,name,subject,fingerprint,'pending_embedding',None,now()))
                connection.executemany('''INSERT INTO chunks (id,material_id,text,locator,ordinal)
                    VALUES (?,?,?,?,?)''',[(uid(),material_id,text,locator,ordinal)
                        for ordinal,(locator,text) in enumerate(sections)])
        except IntegrityError:
            existing = self.db.one('SELECT id FROM materials WHERE subject=? AND fingerprint=?',(subject,fingerprint))
            if existing:
                return {**self.get(existing['id']),'duplicate':True}
            raise
        self._invalidate_cache()
        return {**self.get(material_id),'duplicate':False}

    async def index(self,material_id):
        await asyncio.to_thread(self._index,material_id)

    def _child_vectors(self,parents):
        # Persist IDs before external writes so an interrupted batch can be upserted again.
        records = []
        with self.db.connect() as connection:
            for parent in parents:
                children = connection.execute('''SELECT id,text FROM chunk_children
                    WHERE chunk_id=? ORDER BY ordinal''',(parent['id'],)).fetchall()
                if not children:
                    documents = split_child_documents([Document(page_content=parent['text'])])
                    children = [{'id':uid(),'text':doc.page_content} for doc in documents]
                    if not children:
                        raise ValueError('父块没有可索引的子块文字。')
                    connection.executemany('''INSERT INTO chunk_children (id,chunk_id,text,ordinal)
                        VALUES (?,?,?,?)''',[(child['id'],parent['id'],child['text'],ordinal)
                                            for ordinal,child in enumerate(children)])
                records.extend({'id':child['id'],'parent_id':parent['id'],
                                'material_id':parent['material_id'],'subject':parent['subject'],
                                'text':child['text']} for child in children)
        return records

    def _index(self,material_id):
        with self._lock():
            if not self.get(material_id):
                return
            rows = self.db.all('''SELECT c.id,c.material_id,c.text,m.subject FROM chunks c
                JOIN materials m ON m.id=c.material_id WHERE c.material_id=? AND c.indexed=0
                ORDER BY c.ordinal''',(material_id,))
            if not rows:
                self.db.execute("UPDATE materials SET status='ready',error=NULL WHERE id=?",(material_id,))
                return
            try:
                if self.vector_store is None:
                    raise RuntimeError('Local Milvus index is not configured')
                # A parent is ready only after every child vector in its batch is written.
                for offset in range(0,len(rows),16):
                    batch = rows[offset:offset+16]
                    self.vector_store.upsert(self._child_vectors(batch))
                    with self.db.connect() as connection:
                        connection.executemany("UPDATE chunks SET indexed=1,embedding_model='bge-m3' WHERE id=?",
                                               [(row['id'],) for row in batch])
                self.db.execute("UPDATE materials SET status='ready',error=NULL WHERE id=?",(material_id,))
                logger.info('Material index ready: %s (%d chunks)',material_id,len(rows))
            except Exception as error:
                self.db.execute("UPDATE materials SET status='pending_embedding',error=? WHERE id=?",
                                (safe_error(error),material_id))
                logger.warning('Material index pending: %s (%s)',material_id,type(error).__name__)
            finally:
                self._invalidate_cache()

    def reset_index(self,material_id):
        with self._lock():
            with self.db.connect() as connection:
                connection.execute('UPDATE chunks SET indexed=0,embedding_model=NULL WHERE material_id=?',(material_id,))
                connection.execute("UPDATE materials SET status='pending_embedding',error=NULL WHERE id=?",(material_id,))
            self._invalidate_cache()
            if self.vector_store:
                self.vector_store.delete_material(material_id)

    def prepare_retry(self,material_id):
        with self._lock():
            self.db.execute('UPDATE materials SET error=NULL WHERE id=?',(material_id,))

    def invalidate(self):
        with self._lock():
            with self.db.connect() as connection:
                connection.execute('UPDATE chunks SET indexed=0,embedding_model=NULL')
                connection.execute("UPDATE materials SET status='pending_embedding',error=NULL")
            self._invalidate_cache()
            if self.vector_store:
                self.vector_store.clear()

    def delete(self,material_id):
        with self._lock():
            with self.db.connect() as connection:
                connection.execute('DELETE FROM faq WHERE material_id=?',(material_id,))
                connection.execute('DELETE FROM chunks WHERE material_id=?',(material_id,))
                connection.execute('DELETE FROM materials WHERE id=?',(material_id,))
            self._invalidate_cache()
            if self.vector_store:
                try:
                    self.vector_store.delete_material(material_id)
                except Exception as error:
                    logger.warning('Deleted material has pending Milvus cleanup: %s (%s)',material_id,type(error).__name__)

    def seed(self,directory):
        directory = Path(directory).resolve()
        manifest_path = directory/'manifest.json'
        if not manifest_path.exists():
            return
        manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        for item in manifest.get('materials',[]):
            source = (directory/item['file']).resolve()
            if not source.is_relative_to(directory):
                raise ValueError('Sample path outside seed directory')
            self.ingest(item['name'],item['subject'],source.read_bytes(),extension=source.suffix.lower())
        faq_path = (directory/manifest.get('faq_file','faq.csv')).resolve()
        if not faq_path.is_relative_to(directory):
            raise ValueError('FAQ path outside seed directory')
        groups,seen = {subject:[] for subject in SUBJECTS},set()
        aliases = {alias.casefold():subject for subject,name in SUBJECTS.items()
                   for alias in (subject,name,f'{subject}学科',f'{name}学科')}
        with faq_path.open(encoding='utf-8-sig',newline='') as file:
            for row in csv.DictReader(file):
                label = row['学科名称'].strip()
                subject = aliases.get(label.casefold())
                if subject is None:
                    raise ValueError(f'不支持的FAQ学科：{label}')
                question,answer = row['问题'].strip(),row['答案'].strip()
                key = (subject,question,answer)
                if key in seen or not question or not answer:
                    continue
                seen.add(key)
                groups[subject].append((question,answer))
        for subject,rows in groups.items():
            if not rows:
                continue
            material = self.ingest(f'{SUBJECTS[subject]} 常见问题库.md',subject,
                json.dumps(rows,ensure_ascii=False).encode(),entries=[(q,f'问题：{q}\n答案：{a}') for q,a in rows])
            chunks = self.db.all('SELECT id FROM chunks WHERE material_id=? ORDER BY ordinal',(material['id'],))
            self.db.insert_faq([(uid(),material['id'],chunk['id'],subject,q,a) for chunk,(q,a) in zip(chunks,rows)])
        self._invalidate_cache()

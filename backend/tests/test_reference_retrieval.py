"""Service doubles exercise scope and cross-store lifecycle, without real weights."""
import asyncio
import sqlite3
import pytest
from contextlib import contextmanager
from types import SimpleNamespace

from actfrist.retrieval import Retrieval
from actfrist.materials import Materials


class Database:
    def __init__(self):
        self.conn = sqlite3.connect(':memory:', check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute('PRAGMA foreign_keys=ON')
        self.conn.executescript('''CREATE TABLE materials(id TEXT PRIMARY KEY,name TEXT,subject TEXT,
            fingerprint TEXT,status TEXT,error TEXT,created_at TEXT);
            CREATE TABLE chunks(id TEXT PRIMARY KEY,material_id TEXT,text TEXT,locator TEXT,
            ordinal INTEGER,indexed INTEGER DEFAULT 0,embedding_model TEXT);
            CREATE TABLE chunk_children(id TEXT PRIMARY KEY,chunk_id TEXT NOT NULL,text TEXT,ordinal INTEGER,
            UNIQUE(chunk_id,ordinal),FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE);
            CREATE TABLE faq(id TEXT,material_id TEXT,chunk_id TEXT,subject TEXT,question TEXT,answer TEXT);''')
    def all(self, sql, args=()):
        return [dict(x) for x in self.conn.execute(sql,args).fetchall()]
    def one(self, sql, args=()):
        rows = self.all(sql,args)
        return rows[0] if rows else None
    def execute(self, sql, args=()):
        return self.conn.execute(sql,args)
    def citation(self,chunk_id):
        return self.one('''SELECT c.id,c.material_id,m.name material_name,m.subject,c.text,c.locator
            FROM chunks c JOIN materials m ON m.id=c.material_id WHERE c.id=?''',(chunk_id,))
    def insert_faq(self,rows):
        for row in rows:
            if not self.one('SELECT id FROM faq WHERE subject=? AND question=? AND answer=?',row[3:]):
                self.conn.execute('INSERT INTO faq VALUES (?,?,?,?,?,?)',row)
    @contextmanager
    def connect(self):
        with self.conn:
            yield self.conn


class Cache:
    def __init__(self):
        self.values = {}
        self.version = 0
    def get(self, kind, query, subject, ids, limit=None):
        return self.values.get((self.version,kind,query,subject,tuple(sorted(ids or [])),limit))
    def set(self, kind, query, subject, ids, value, limit=None):
        self.values[(self.version,kind,query,subject,tuple(sorted(ids or [])),limit)] = value
    def invalidate(self):
        self.version += 1


class Vectors:
    def __init__(self, cache=None):
        self.cache = cache
        self.rows = []
        self.fail = False
        self.models = SimpleNamespace(classify=lambda q: {'category':'通用知识','confidence':0.99},
                                      rerank=lambda q,texts:[0.9]*len(texts))
    def upsert(self, rows):
        if self.fail:
            raise RuntimeError('service unavailable')
        self.rows.extend(rows)
    def search(self, *args, **kwargs):
        return self.rows
    def delete_material(self, material_id):
        self.rows = [r for r in self.rows if r['material_id'] != material_id]
    def clear(self):
        self.rows.clear()


def fixtures():
    db, cache = Database(), Cache()
    vectors = Vectors(cache)
    materials = Materials(db,SimpleNamespace(snapshot=lambda:{}),lambda:None,vectors)
    py = materials.ingest('py.txt','python',b'Python list uses mutable sequences.')
    java = materials.ingest('java.txt','java',b'Java list uses interfaces.')
    return db,cache,vectors,materials,py,java


def test_cached_deleted_and_out_of_scope_ids_never_become_citations():
    db,cache,vectors,materials,py,java = fixtures()
    retrieval = Retrieval(db,lambda:None,vectors,cache)
    rows = retrieval.candidates()
    cache.set('retrieval','list','python',[py['id']],[r['id'] for r in rows]+['deleted'],6)
    hits = asyncio.run(retrieval.search('list','python',[py['id']]))
    assert hits and all(r['material_id']==py['id'] for r in hits)


def test_deletion_while_redis_responds_cannot_return_old_sql_snapshot():
    db,cache,vectors,materials,py,java = fixtures()
    retrieval = Retrieval(db,lambda:None,vectors,cache)
    cached_ids = [r['id'] for r in retrieval.candidates('python',[py['id']])]
    def delete_during_get(*args):
        materials.delete(py['id'])
        return cached_ids
    cache.get = delete_during_get
    assert asyncio.run(retrieval.search('list','python',[py['id']]))==[]


def test_partial_index_retry_clears_old_error_without_resetting_success():
    db,cache,vectors,materials,py,java = fixtures()
    db.execute("UPDATE materials SET error='previous failure' WHERE id=?",(py['id'],))
    db.execute('UPDATE chunks SET indexed=1 WHERE material_id=?',(py['id'],))
    materials.prepare_retry(py['id'])
    assert materials.get(py['id'])['error'] is None
    assert materials.get(py['id'])['indexed_count']==1


def test_query_plan_includes_original_with_bounded_total_queries():
    from actfrist.rag_qa.core.strategy_selector import StrategySelector
    class Provider:
        async def invoke_text(self,prompt):
            return '{"strategy":"subqueries","queries":["first","second","third"]}'
    models=SimpleNamespace(classify=lambda q:{'category':'专业咨询','confidence':0.9})
    assert asyncio.run(StrategySelector(models,Provider).select('original'))==['original','first','second']


def test_vector_results_are_rehydrated_and_scope_checked():
    db,cache,vectors,materials,py,java = fixtures()
    retrieval = Retrieval(db,lambda:None,vectors,cache)
    vectors.rows = [{**r,'text':'forged cached text'} for r in retrieval.candidates()]
    db.execute('UPDATE chunks SET indexed=1')
    hits = asyncio.run(retrieval.search('list','python',[py['id']]))
    assert hits and all(r['subject']=='python' and r['text']!='forged cached text' for r in hits)


def test_index_failure_keeps_pending_then_success_invalidates_cache():
    db,cache,vectors,materials,py,java = fixtures()
    vectors.fail = True
    asyncio.run(materials.index(py['id']))
    assert materials.get(py['id'])['status']=='pending_embedding'
    assert materials.get(py['id'])['indexed_count']==0
    vectors.fail = False
    asyncio.run(materials.index(py['id']))
    assert materials.get(py['id'])['indexed_count']==1
    assert cache.version > 0


def test_delete_invalidates_sql_and_vector_citations():
    db,cache,vectors,materials,py,java = fixtures()
    asyncio.run(materials.index(py['id']))
    materials.delete(py['id'])
    assert materials.get(py['id']) is None
    assert not Retrieval(db,lambda:None,vectors,cache).candidates('python')
    assert not vectors.rows


def test_classifier_changes_retrieval_plan_without_promoting_hyde_to_evidence():
    from actfrist.rag_qa.core.strategy_selector import StrategySelector
    calls = []
    class Provider:
        async def invoke_text(self,prompt):
            calls.append(prompt)
            return '{"strategy":"hyde","queries":["假设描述只用于检索"]}'
    selector = StrategySelector(SimpleNamespace(classify=lambda q:{'category':'专业咨询','confidence':0.9}),Provider)
    assert asyncio.run(selector.select('原问题'))==['原问题','假设描述只用于检索']
    assert selector.last_strategy=='hyde' and len(calls)==1
    selector.models = SimpleNamespace(classify=lambda q:{'category':'通用知识','confidence':0.9})
    assert asyncio.run(selector.select('另一个问题'))==['另一个问题']
    assert len(calls)==1


def test_missing_generation_service_still_allows_local_retrieval_planning():
    from actfrist.rag_qa.core.strategy_selector import StrategySelector
    selector = StrategySelector(SimpleNamespace(classify=lambda q:{'category':'专业咨询','confidence':0.9}),lambda:None)
    assert asyncio.run(selector.select('没有Key仍可查本地资料'))==['没有Key仍可查本地资料']


def test_recursive_splitter_preserves_headings():
    from actfrist.materials import extract,split_sections
    sections = extract(('# 可变列表\n'+'Python列表支持append。'*100).encode(),'.md')
    chunks = split_sections(sections)
    assert len(chunks)>1 and all(locator=='可变列表' and len(text)<=600 for locator,text in chunks)


def test_shipped_faq_keeps_subject_counts_citations_and_is_idempotent(tmp_path):
    from pathlib import Path
    import shutil
    db = Database()
    materials = Materials(db,None,lambda:None)
    shutil.copyfile(Path(__file__).resolve().parents[2]/'samples'/'faq.csv',tmp_path/'faq.csv')
    (tmp_path/'manifest.json').write_text('{"materials":[],"faq_file":"faq.csv"}')
    materials.seed(tmp_path)
    rows = db.all('SELECT * FROM faq')
    assert len(rows)==563
    assert {subject: sum(row['subject'] == subject for row in rows)
            for subject in ('python', 'java', 'ai')} == {'python': 300, 'java': 163, 'ai': 100}
    assert len({row['question'] for row in rows}) == 563
    assert all(db.citation(row['chunk_id'])['locator']==row['question'] for row in rows)
    materials.seed(tmp_path)
    assert len(db.all('SELECT * FROM faq'))==563


@pytest.mark.parametrize('label', ['人工智能学科', '人工智能', 'AI', 'ai', 'AI学科'])
def test_ai_only_faq_seed_preserves_subject_and_skips_empty_groups(tmp_path, label):
    import csv
    import json
    (tmp_path / 'manifest.json').write_text(json.dumps({'materials': [], 'faq_file': 'faq.csv'}), encoding='utf-8')
    with (tmp_path / 'faq.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['学科名称', '问题', '答案'])
        writer.writerow([label, '为什么引用需要保留来源位置？', '来源位置使回答依据可回到原文核对。'])
        writer.writerow([label, '为什么引用需要保留来源位置？', '来源位置使回答依据可回到原文核对。'])
    db = Database()
    materials = Materials(db, None, lambda: None)
    materials.seed(tmp_path)
    materials.seed(tmp_path)
    rows = db.all('SELECT * FROM faq')
    assert len(rows) == 1 and rows[0]['subject'] == 'ai'
    assert db.citation(rows[0]['chunk_id'])['subject'] == 'ai'
    assert db.citation(rows[0]['chunk_id'])['locator'] == rows[0]['question']
    assert [(row['name'], row['subject']) for row in db.all('SELECT * FROM materials')] == [
        ('人工智能 常见问题库.md', 'ai')]


def test_faq_seed_rejects_unknown_subject_instead_of_assigning_java(tmp_path):
    (tmp_path / 'manifest.json').write_text('{"materials":[],"faq_file":"faq.csv"}', encoding='utf-8')
    (tmp_path / 'faq.csv').write_text('学科名称,问题,答案\n未配置学科,测试问题,测试答案\n', encoding='utf-8')
    db = Database()
    with pytest.raises(ValueError, match='不支持的FAQ学科'):
        Materials(db, None, lambda: None).seed(tmp_path)
    assert db.all('SELECT * FROM faq') == []


def test_redis_scope_version_and_outage():
    from actfrist.mysql_qa.cache.redis_client import RetrievalCache
    class RedisDouble:
        def __init__(self):
            self.data = {}
            self.fail = False
        def get(self,key):
            if self.fail:
                raise ConnectionError()
            return self.data.get(key)
        def set(self,key,value,nx=False,ex=None):
            if self.fail:
                raise ConnectionError()
            if not nx or key not in self.data:
                self.data[key]=value
    redis = RedisDouble()
    cache = RetrievalCache('',client=redis)
    cache.set('retrieval','same','python',['a'],['id'],6)
    assert cache.get('retrieval','same','python',['a'],6)==['id']
    assert cache.get('retrieval','same','java',['a'],6) is None
    assert cache.get('retrieval','same','python',['b'],6) is None
    cache.invalidate()
    assert cache.get('retrieval','same','python',['a'],6) is None
    redis.fail = True
    assert cache.get('retrieval','same','python',['a'],6) is None
    cache.set('retrieval','same','python',['a'],['id'],6)
    cache.invalidate()


def test_milvus_scalar_filter_escapes_values_and_combines_scope():
    from actfrist.rag_qa.core.vector_store import VectorStore
    value = VectorStore.scope_filter('python',['id" or subject == "java'])
    assert value.startswith('subject == "python" and material_id in [')
    assert '\\" or' in value


def test_low_relevance_reranker_does_not_supply_context_for_generation():
    db,cache,vectors,materials,py,java = fixtures()
    vectors.models.rerank = lambda query,texts:[0.0001]*len(texts)
    assert asyncio.run(Retrieval(db,lambda:None,vectors,cache).search('list','python',[py['id']]))==[]


def test_docx_heading_table_and_pptx_slide_locators():
    import io
    from docx import Document
    from pptx import Presentation
    from actfrist.materials import extract
    doc = Document()
    doc.add_heading('课程目标',level=1)
    doc.add_paragraph('学习Python列表')
    table = doc.add_table(rows=1,cols=2)
    table.cell(0,0).text = 'append'
    table.cell(0,1).text = '添加元素'
    stream = io.BytesIO()
    doc.save(stream)
    sections = extract(stream.getvalue(),'.docx')
    assert sections==[('课程目标','学习Python列表\nappend | 添加元素')]
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[1])
    slide.shapes.title.text = '列表课程'
    slide.placeholders[1].text = '列表可变'
    stream = io.BytesIO()
    deck.save(stream)
    sections = extract(stream.getvalue(),'.pptx')
    assert sections[0][0]=='第 1 页幻灯片' and '列表可变' in sections[0][1]


def test_image_and_blank_pdf_use_ocr_with_original_page_locator(monkeypatch):
    from actfrist.rag_qa.edu_document_loaders import loaders
    from pypdf import PdfWriter
    import io
    import sys
    monkeypatch.setattr(loaders,'ocr_image',lambda image:'OCR 原文')
    assert loaders.load_documents(b'controlled image bytes','.png')[0].metadata['locator']=='图片 OCR'
    class Bitmap:
        def to_pil(self):
            return [[1,2],[3,4]]
        def close(self):
            pass
    class Page:
        def render(self,scale):
            return Bitmap()
        def close(self):
            pass
    class Pdf:
        def __init__(self,raw):
            pass
        def __getitem__(self,index):
            return Page()
        def close(self):
            pass
    monkeypatch.setitem(sys.modules,'pypdfium2',SimpleNamespace(PdfDocument=Pdf))
    pdf = PdfWriter()
    pdf.add_blank_page(width=300,height=300)
    stream = io.BytesIO()
    pdf.write(stream)
    docs = loaders.load_documents(stream.getvalue(),'.pdf')
    assert docs[0].metadata['locator']=='第 1 页' and docs[0].page_content=='OCR 原文'


def test_empty_model_directories_do_not_report_weights_present(tmp_path):
    from actfrist.rag_qa.core.models import LocalModels
    for name in ('bge-m3','bge-reranker-large','bert_query_classifier'):
        (tmp_path/name).mkdir()
    models = LocalModels(tmp_path)
    status = models.status()
    assert not status['models_present']
    assert not status['encoder_loaded'] and not status['reranker_loaded'] and not status['classifier_loaded']


def test_partial_index_failure_preserves_completed_batches_and_pending_tail():
    db,cache,vectors,materials,py,java = fixtures()
    material = materials.ingest('multi.md','ai',b'unique multi-page fixture',
        entries=[(str(i),f'Passage {i}') for i in range(20)])
    original_upsert = vectors.upsert
    calls = []
    def fail_second_batch(rows):
        calls.append(len(rows))
        if len(calls)==2:
            raise RuntimeError('controlled second batch failure')
        original_upsert(rows)
    vectors.upsert = fail_second_batch
    asyncio.run(materials.index(material['id']))
    state = materials.get(material['id'])
    assert calls==[16,4] and state['indexed_count']==16
    assert state['status']=='pending_embedding' and state['error']
    vectors.upsert = original_upsert
    asyncio.run(materials.index(material['id']))
    assert materials.get(material['id'])['indexed_count']==20
    assert materials.get(material['id'])['status']=='ready'

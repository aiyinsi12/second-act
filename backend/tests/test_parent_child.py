"""Child-vector recall must expand to live, scoped parent citations."""
import asyncio
import os
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

from actfrist.materials import Materials
from actfrist.rag_qa.core.vector_store import VectorStore
from actfrist.storage import Storage
from api_test_support import ControlledLocalModels
from test_reference_retrieval import Cache, Database, Vectors


def database():
    db = Database()
    db.conn.execute('PRAGMA foreign_keys=ON')
    db.conn.execute('''CREATE TABLE IF NOT EXISTS chunk_children (
        id TEXT PRIMARY KEY,chunk_id TEXT NOT NULL,text TEXT NOT NULL,ordinal INTEGER NOT NULL,
        UNIQUE(chunk_id,ordinal),FOREIGN KEY(chunk_id) REFERENCES chunks(id) ON DELETE CASCADE)''')
    db.vector_citation = lambda vector_id: Storage.vector_citation(db,vector_id)
    return db


def ingest(db,vectors,text):
    materials = Materials(db,None,lambda:None,vectors)
    material = materials.ingest('parent.md','python',text.encode(),entries=[('第一节',text)])
    parent = db.one('SELECT * FROM chunks WHERE material_id=?',(material['id'],))
    return materials,material,parent


def test_index_embeds_short_children_and_preserves_parent_citation():
    db,vectors = database(),Vectors(Cache())
    text = '列表通过append添加一个元素，并保留原有顺序。'*35
    materials,material,parent = ingest(db,vectors,text)
    asyncio.run(materials.index(material['id']))
    children = db.all('SELECT * FROM chunk_children WHERE chunk_id=? ORDER BY ordinal',(parent['id'],))
    assert len(children)>1, 'Indexing must persist and embed child passages'
    assert all(len(row['text'])<=200 for row in children)
    assert {r['id'] for r in vectors.rows}=={r['id'] for r in children}
    assert all(r['id']!=parent['id'] for r in vectors.rows)
    assert db.citation(parent['id'])['text']==text
    assert materials.get(material['id'])['chunk_count']==1
    assert materials.get(material['id'])['indexed_count']==1


@pytest.mark.parametrize('legacy',[False,True],ids=['child-vectors','legacy-parent-vector'])
def test_vector_recall_returns_one_full_parent_instead_of_duplicate_children(legacy):
    db = database()
    materials,material,parent = ingest(db,None,'完整父块：先准备数据，再调用append，最后检查列表结果。')
    db.execute('UPDATE chunks SET indexed=1 WHERE id=?',(parent['id'],))
    for ordinal in range(2):
        db.execute('INSERT INTO chunk_children VALUES (?,?,?,?)',
                   (f'child-{ordinal}',parent['id'],f'子块{ordinal}',ordinal))
    hit_ids = [parent['id']] if legacy else ['child-0','child-1']
    client = SimpleNamespace(hybrid_search=lambda **kwargs:[[{'id':i} for i in hit_ids]])
    models = ControlledLocalModels()
    reranked = []
    models.rerank = lambda query,texts: reranked.extend(texts) or [0.9]*len(texts)
    store = VectorStore(SimpleNamespace(milvus_collection='controlled'),models,db,client=client)
    store._ready = True
    result = store.search('append','python',[material['id']])
    assert [r['id'] for r in result]==[parent['id']], 'Child hits must resolve and deduplicate by parent ID'
    assert result[0]['text']==parent['text']
    assert result[0]['locator']=='第一节'
    assert reranked==[parent['text']]
    assert store.search('append','java',[material['id']])==[]
    db.execute('UPDATE chunks SET indexed=0 WHERE id=?',(parent['id'],))
    assert store.search('append','python',[material['id']])==[]
    materials.delete(material['id'])
    assert db.all('SELECT * FROM chunk_children')==[]
    assert store.search('append','python',[material['id']])==[]


def test_failed_child_index_reuses_ids_and_does_not_mark_parent_complete():
    db,vectors = database(),Vectors(Cache())
    materials,material,parent = ingest(db,vectors,'可重试的父块内容，子块写入必须保持稳定。'*35)
    recorded = []
    original = vectors.upsert
    def fail_after_partial_write(rows):
        recorded.extend(r['id'] for r in rows)
        original(rows[:1])
        raise RuntimeError('controlled partial child-vector failure')
    vectors.upsert = fail_after_partial_write
    asyncio.run(materials.index(material['id']))
    children = db.all('SELECT * FROM chunk_children WHERE chunk_id=? ORDER BY ordinal',(parent['id'],))
    assert len(children)>1, 'Retry state must persist the original child IDs'
    assert materials.get(material['id'])['indexed_count']==0
    assert materials.get(material['id'])['status']=='pending_embedding'
    vectors.upsert = original
    asyncio.run(materials.index(material['id']))
    retried = db.all('SELECT * FROM chunk_children WHERE chunk_id=? ORDER BY ordinal',(parent['id'],))
    assert retried==children
    assert set(recorded)=={row['id'] for row in retried}
    assert materials.get(material['id'])['indexed_count']==1


def test_reset_upgrades_legacy_vectors_without_changing_faq_parent_id():
    db,vectors = database(),Vectors(Cache())
    materials,material,parent = ingest(db,vectors,'旧资料也能升级子块索引，原文及FAQ引用保持原ID。'*30)
    vectors.upsert([{**parent,'subject':'python'}])
    db.execute('UPDATE chunks SET indexed=1 WHERE id=?',(parent['id'],))
    db.insert_faq([('faq',material['id'],parent['id'],'python','如何升级？','重新索引。')])
    materials.reset_index(material['id'])
    asyncio.run(materials.index(material['id']))
    assert vectors.rows and all(row['id']!=parent['id'] for row in vectors.rows)
    assert db.one('SELECT chunk_id FROM faq')['chunk_id']==parent['id']
    assert db.citation(parent['id'])['text']==parent['text']


def test_child_splitter_keeps_source_metadata_and_respects_parent_boundary():
    from langchain_core.documents import Document
    from actfrist.rag_qa.edu_text_splitter.splitter import split_child_documents
    parent = Document(page_content='第一节的列表操作说明。'*60,metadata={'locator':'第 3 页','parent_id':'p1'})
    children = split_child_documents([parent])
    assert len(children)>1
    assert all(doc.metadata==parent.metadata and doc.page_content in parent.page_content
               and 0<len(doc.page_content)<=200 for doc in children)


def test_duplicate_children_do_not_hide_a_better_parent_beyond_first_window():
    db = database()
    materials = Materials(db,None,lambda:None,None)
    material = materials.ingest('long-faq.md','python',b'long faq fixture',entries=[
        ('长答案','较长的FAQ答案说明，许多子块来自同一个父块。'*600),
        ('目标答案','append会原地修改列表，返回None。')])
    parents = db.all('''SELECT c.id,c.material_id,c.text,m.subject FROM chunks c
        JOIN materials m ON m.id=c.material_id WHERE c.material_id=? ORDER BY c.ordinal''',(material['id'],))
    records = materials._child_vectors(parents)
    db.execute('UPDATE chunks SET indexed=1')
    calls = []
    def search(**kwargs):
        calls.append(kwargs['limit'])
        return [[{'id':row['id']} for row in records[:kwargs['limit']]]]
    models = ControlledLocalModels()
    models.rerank = lambda query,texts:[0.99 if text==parents[1]['text'] else 0.1 for text in texts]
    store = VectorStore(SimpleNamespace(milvus_collection='controlled'),models,db,
                        client=SimpleNamespace(hybrid_search=search))
    store._ready = True
    result = store.search('append','python',[material['id']],limit=2)
    assert result[0]['id']==parents[1]['id'], 'Expand recall when duplicate children consume the first window'
    assert len(result)==2 and len(calls)>1
    assert max(calls)<=1024


@pytest.mark.skipif(os.environ.get('MILVUS_INTEGRATION')!='1',reason='Set MILVUS_INTEGRATION=1 for isolated real SQL/vector checks')
def test_real_mysql_milvus_parent_expansion_and_legacy_upgrade(tmp_path):
    from api_test_support import dependencies_for
    from actfrist.retrieval import Retrieval
    from actfrist.storage import uid
    dependencies = dependencies_for(tmp_path)
    db = Storage(tmp_path,config=dependencies.config)
    db.initialize()
    collection = 'actfrist_child_test_'+uid().replace('-','')
    assert re.fullmatch(r'actfrist_api_test_[0-9a-f]{32}',db.config.mysql_database)
    assert re.fullmatch(r'actfrist_child_test_[0-9a-f]{32}',collection)
    # Exercise startup against a legacy database where only the new side table is absent.
    db.execute('DROP TABLE chunk_children')
    db.initialize()
    db.initialize()
    models = ControlledLocalModels()
    store = VectorStore(replace(db.config,milvus_collection=collection),models,db)
    materials = Materials(db,None,lambda:None,store)
    text = 'Python列表的append添加单个元素，返回None；原列表会发生改变。'*14
    material = materials.ingest('parent-child-live.md','python',text.encode(),entries=[('第二章 / 列表',text)])
    parent = db.one('SELECT * FROM chunks WHERE material_id=?',(material['id'],))
    db.insert_faq([(uid(),material['id'],parent['id'],'python','append返回什么？','返回None。')])
    try:
        store.upsert([{**parent,'subject':'python'}])
        db.execute('UPDATE chunks SET indexed=1 WHERE id=?',(parent['id'],))
        assert [r['id'] for r in store.search('append','python',[material['id']])]==[parent['id']]
        materials.reset_index(material['id'])
        asyncio.run(materials.index(material['id']))
        assert materials.get(material['id'])['status']=='ready'
        children = db.all('SELECT * FROM chunk_children WHERE chunk_id=?',(parent['id'],))
        assert len(children)>1
        assert store.count()==len(children)
        assert db.one('SELECT chunk_id FROM faq')['chunk_id']==parent['id']
        hits = store.search('append','python',[material['id']])
        assert len(hits)==1 and hits[0]['id']==parent['id'] and hits[0]['text']==text
        assert hits[0]['locator']=='第二章 / 列表'
        assert store.search('append','java',[material['id']])==[]
        result = asyncio.run(Retrieval(db,lambda:None,store).search('append','python',[material['id']]))
        assert len(result)==1 and result[0]['id']==parent['id'] and result[0]['text']==text
        materials.delete(material['id'])
        assert not db.all('SELECT * FROM chunk_children')
        assert not db.all('SELECT * FROM faq')
        assert store.count()==0
        print(f'REAL SQL+MILVUS: {len(children)} child vectors -> 1 parent; legacy, FAQ ID, scope, cascade PASS')
    finally:
        store.client.drop_collection(collection)

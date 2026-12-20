"""Milvus hybrid dense/sparse retrieval with SQL authority and CPU reranking."""
import json
import logging
import threading

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, config, models, storage=None, cache=None, client=None):
        self.config, self.models, self.storage, self.cache = config,models,storage,cache
        self.name = config.milvus_collection
        self.lock = threading.RLock()
        self._client, self._ready = client,False

    @property
    def client(self):
        if self._client is None:
            from pymilvus import MilvusClient
            self._client = MilvusClient(uri=self.config.milvus_uri)
        return self._client

    def ensure(self):
        with self.lock:
            if self._ready:
                return
            from pymilvus import DataType,MilvusClient
            if not self.client.has_collection(self.name):
                schema = MilvusClient.create_schema(auto_id=False,enable_dynamic_field=False)
                schema.add_field('id',DataType.VARCHAR,is_primary=True,max_length=64)
                schema.add_field('material_id',DataType.VARCHAR,max_length=64)
                schema.add_field('subject',DataType.VARCHAR,max_length=32)
                schema.add_field('dense',DataType.FLOAT_VECTOR,dim=1024)
                schema.add_field('sparse',DataType.SPARSE_FLOAT_VECTOR)
                indexes = self.client.prepare_index_params()
                indexes.add_index(field_name='dense',index_type='AUTOINDEX',metric_type='COSINE')
                indexes.add_index(field_name='sparse',index_type='SPARSE_INVERTED_INDEX',
                                  metric_type='IP',params={'inverted_index_algo':'DAAT_MAXSCORE'})
                self.client.create_collection(collection_name=self.name,schema=schema,index_params=indexes,
                                              consistency_level='Strong')
            description = self.client.describe_collection(self.name)
            fields = {f['name']:f for f in description['fields']}
            if not {'id','material_id','subject','dense','sparse'} <= fields.keys():
                raise ValueError('Milvus collection schema does not match BGE-M3')
            if int(fields['dense']['params'].get('dim',0))!=1024:
                raise ValueError('Milvus dense vector dimension must be 1024')
            self.client.load_collection(self.name)
            self._ready = True

    @staticmethod
    def scope_filter(subject,material_ids):
        conditions = []
        if subject:
            conditions.append('subject == '+json.dumps(subject,ensure_ascii=False))
        if material_ids:
            conditions.append('material_id in '+json.dumps(sorted(set(material_ids)),ensure_ascii=False))
        return ' and '.join(conditions)

    def upsert(self,chunks):
        with self.lock:
            self.ensure()
            batch_size = getattr(self.models,'batch_size',4)
            for offset in range(0,len(chunks),batch_size):
                batch = chunks[offset:offset+batch_size]
                encoded = self.models.encode([r['text'] for r in batch])
                records = [{'id':r['id'],'material_id':r['material_id'],'subject':r['subject'],
                            'dense':dense,'sparse':sparse}
                    for r,dense,sparse in zip(batch,encoded['dense'],encoded['sparse'])]
                if len(records)!=len(batch):
                    raise ValueError('BGE-M3 embedding count does not match chunks')
                self.client.upsert(collection_name=self.name,data=records)
            self.client.flush(collection_name=self.name)

    def search(self,query,subject=None,material_ids=None,limit=6):
        with self.lock:
            self.ensure()
            from pymilvus import AnnSearchRequest,RRFRanker
            if self.storage is None:
                raise RuntimeError('VectorStore requires SQL storage to verify citations')
            encoded = self.models.encode([query])
            filter_value = self.scope_filter(subject,material_ids)
            candidate_limit = min(64,max(20,limit*4))
            n = candidate_limit
            rows,seen,seen_vectors = [],set(),set()
            while True:
                requests = [AnnSearchRequest(data=encoded['dense'],anns_field='dense',
                    param={'metric_type':'COSINE','params':{}},limit=n,expr=filter_value)]
                if encoded['sparse'][0]:
                    requests.append(AnnSearchRequest(data=encoded['sparse'],anns_field='sparse',
                        param={'metric_type':'IP','params':{}},limit=n,expr=filter_value))
                hits = self.client.hybrid_search(collection_name=self.name,reqs=requests,
                    ranker=RRFRanker(),limit=n,output_fields=['material_id','subject'],consistency_level='Strong')[0]
                for hit in hits:
                    if hit['id'] in seen_vectors:
                        continue
                    seen_vectors.add(hit['id'])
                    row = self.storage.vector_citation(hit['id'])
                    if row is None or (subject and row['subject']!=subject) or (
                            material_ids and row['material_id'] not in material_ids):
                        continue
                    chunk_id = row['id']
                    if chunk_id in seen:
                        continue
                    # Pending/invalidated vectors must never remain searchable.
                    current = self.storage.one('SELECT indexed FROM chunks WHERE id=?',(chunk_id,))
                    if current and current['indexed']:
                        seen.add(chunk_id)
                        rows.append(row)
                        if len(rows)>=candidate_limit:
                            break
                if len(rows)>=candidate_limit or len(hits)<n or n>=1024:
                    break
                # Several children may name one parent. Grow the window before reranking.
                n = min(1024,n*2)
            if not rows:
                return []
            scores = self.models.rerank(query,[r['text'] for r in rows])
            return [r for score,r in sorted(zip(scores,rows),key=lambda pair:pair[0],reverse=True)
                    if score>=0.05][:limit]

    def delete_material(self,material_id):
        with self.lock:
            self.ensure()
            self.client.delete(collection_name=self.name,
                filter='material_id == '+json.dumps(material_id,ensure_ascii=False))

    def clear(self):
        with self.lock:
            self.ensure()
            self.client.delete(collection_name=self.name,filter='id != ""')
            self.client.flush(collection_name=self.name)

    def count(self):
        self.ensure()
        rows = self.client.query(collection_name=self.name,filter='id != ""',
            output_fields=['count(*)'],consistency_level='Strong')
        return int(rows[0]['count(*)'])

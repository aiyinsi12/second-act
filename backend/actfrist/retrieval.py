"""Scoped SQL BM25 plus Milvus BGE-M3 hybrid search and trained query planning."""
import asyncio

from .mysql_qa.retrieval.bm25_search import rank,tokenize
from .mysql_qa.retrieval.faq_search import FAQSearch
from .rag_qa.core.strategy_selector import StrategySelector


class Retrieval:
    def __init__(self,storage,get_provider,vector_store=None,cache=None):
        self.db,self.get_provider,self.vector_store,self.cache = storage,get_provider,vector_store,cache
        self.selector = StrategySelector(vector_store.models,get_provider) if vector_store else None
        self.faq_search = FAQSearch(self._faq_questions, self.exact_faq, cache)

    def candidates(self,subject=None,material_ids=None):
        filters,args = [],[]
        if subject:
            filters.append('m.subject=?')
            args.append(subject)
        if material_ids:
            filters.append('m.id IN ('+','.join('?' for _ in material_ids)+')')
            args.extend(material_ids)
        where = ' WHERE '+' AND '.join(filters) if filters else ''
        return self.db.all('''SELECT c.id,c.material_id,m.name material_name,m.subject,c.text,c.locator,c.indexed
            FROM chunks c JOIN materials m ON m.id=c.material_id'''+where,args)

    async def search(self,query,subject=None,material_ids=None,limit=6):
        if limit<1:
            return []
        generation = (await asyncio.to_thread(self.cache.generation)
                      if self.cache and hasattr(self.cache,'generation') else None)
        rows = await asyncio.to_thread(self.candidates,subject,material_ids)
        if not rows:
            return []
        allowed = {row['id']:row for row in rows}
        if self.cache:
            cached = await asyncio.to_thread(self.cache.get,'retrieval',query,subject,material_ids,limit)
            if isinstance(cached,list):
                result = [allowed[i] for i in cached if isinstance(i,str) and i in allowed]
                if len(result)==len(cached):
                    # A material can be deleted while waiting for Redis, so rehydrate
                    # from current scoped SQL rather than the pre-cache snapshot.
                    live = {r['id']:r for r in await asyncio.to_thread(self.candidates,subject,material_ids)}
                    return [self._public(live[r['id']]) for r in result[:limit] if r['id'] in live]
        queries = await self.selector.select(query) if self.selector else [query]
        fused = {}
        for planned in queries:
            rankings = [await asyncio.to_thread(rank,planned,rows)]
            if self.vector_store is not None and any(row['indexed'] for row in rows):
                rankings.append(await asyncio.to_thread(self.vector_store.search,planned,subject,material_ids,20))
            for ranking in rankings:
                for position,row in enumerate(ranking,1):
                    if row['id'] in allowed:
                        fused[row['id']] = fused.get(row['id'],0)+1/(60+position)
        chosen = sorted(fused,key=fused.get,reverse=True)[:min(24,max(limit,limit*3))]
        if chosen and self.vector_store is not None:
            scores = await asyncio.to_thread(self.vector_store.models.rerank,query,[allowed[i]['text'] for i in chosen])
            # BGE CrossEncoder emits sigmoid scores; extremely weak matches are not evidence.
            chosen = [i for score,i in sorted(zip(scores,chosen),reverse=True) if score>=0.05][:limit]
        else:
            chosen = chosen[:limit]
        current = {r['id']:r for r in await asyncio.to_thread(self.candidates,subject,material_ids)}
        chosen = [i for i in chosen if i in current]
        if self.cache:
            if hasattr(self.cache,'set_if_current'):
                await asyncio.to_thread(self.cache.set_if_current,'retrieval',query,subject,material_ids,chosen,limit,generation)
            else:
                await asyncio.to_thread(self.cache.set,'retrieval',query,subject,material_ids,chosen,limit)
        return [self._public(current[i]) for i in chosen]

    @staticmethod
    def _public(row):
        return {k:v for k,v in row.items() if k not in {'indexed','embedding','embedding_model'}}

    def _faq_rows(self,subject=None,material_ids=None,question=None):
        conditions,args = ['1=1'],[]
        if question is not None:
            conditions.append('f.question=?')
            args.append(question.strip())
        if subject:
            conditions.append('m.subject=?')
            args.append(subject)
        if material_ids:
            conditions.append('m.id IN ('+','.join('?' for _ in material_ids)+')')
            args.extend(material_ids)
        sql = '''SELECT f.* FROM faq f JOIN chunks c ON c.id=f.chunk_id AND c.material_id=f.material_id
            JOIN materials m ON m.id=c.material_id AND m.subject=f.subject WHERE '''+' AND '.join(conditions)
        return self.db.all(sql,args)

    def _faq_questions(self,subject=None,material_ids=None):
        return [row['question'] for row in self._faq_rows(subject,material_ids)]

    def exact_faq(self,question,subject=None,material_ids=None):
        # BM25 selects the original FAQ question; SQL remains authoritative for its answer.
        matches = self._faq_rows(subject,material_ids,question)
        if len({r['answer'] for r in matches})!=1 or not matches[0]['answer'].strip():
            return None
        return matches[0]

    def search_faq(self,question,subject=None,material_ids=None):
        return self.faq_search.search(question,subject,material_ids)

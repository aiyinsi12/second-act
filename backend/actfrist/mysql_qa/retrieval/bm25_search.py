import logging
import re

import jieba
from rank_bm25 import BM25Okapi

jieba.setLogLevel(logging.ERROR)


def tokenize(text):
    return [t.lower() for t in jieba.lcut(text) if t.strip() and re.search(r'\w',t)] or ['__empty__']


def rank(query, rows, limit=20):
    if not rows:
        return []
    corpus, tokens = [tokenize(row['text']) for row in rows],tokenize(query)
    scores = BM25Okapi(corpus).get_scores(tokens)
    indices = [i for i,words in enumerate(corpus) if set(tokens)&set(words)]
    return [rows[i] for i in sorted(indices,key=lambda i:scores[i],reverse=True)[:limit]]

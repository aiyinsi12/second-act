"""Scoped FAQ lookup: BM25 questions, Softmax selection, SQL answers."""
import logging
import math
import threading
import time
from collections import OrderedDict

import numpy as np
from rank_bm25 import BM25Okapi

from .bm25_search import tokenize

logger = logging.getLogger(__name__)
FAQ_THRESHOLD = 0.85


class FAQSearch:
    def __init__(self, fetch_questions, fetch_answer, cache=None):
        self.fetch_questions = fetch_questions
        self.fetch_answer = fetch_answer
        self.cache = cache
        self._indices = OrderedDict()
        self._lock = threading.RLock()

    def _cache_set(self, kind, query, subject, material_ids, value, generation):
        if not self.cache or generation is None:
            return
        self.cache.set_if_current(kind, query, subject, material_ids, value, None, generation)

    @staticmethod
    def _valid_corpus(value):
        if not isinstance(value, dict):
            return False
        questions, tokens = value.get('questions'), value.get('tokens')
        return (isinstance(questions, list) and bool(questions)
                and all(isinstance(q, str) and q.strip() for q in questions)
                and len(set(questions)) == len(questions)
                and isinstance(tokens, list) and len(tokens) == len(questions)
                and all(isinstance(words, list) and words
                        and all(isinstance(word, str) and word.strip() for word in words)
                        for words in tokens))

    def _load_data(self, subject, material_ids, generation):
        # Scope and corpus generation isolate subjects, materials and older data.
        key = (generation, subject, tuple(sorted(set(material_ids or []))))
        with self._lock:
            cached = self._indices.get(key) if generation is not None else None
            if cached and cached[0] > time.monotonic():
                self._indices.move_to_end(key)
                return cached[1:]
            corpus = (self.cache.get('faq_corpus:bm25:v1', '', subject, material_ids)
                      if self.cache and generation is not None else None)
            source = 'Redis'
            if not self._valid_corpus(corpus):
                source = 'MySQL'
                # Keep strings consistently on both cold start and Redis reload.
                questions = list(dict.fromkeys(
                    q.strip() for q in self.fetch_questions(subject, material_ids)
                    if isinstance(q, str) and q.strip()))
                if not questions:
                    return None
                corpus = {'questions': questions, 'tokens': [tokenize(q) for q in questions]}
                # Store both aligned lists atomically in one JSON value.
                self._cache_set('faq_corpus:bm25:v1', '', subject, material_ids, corpus, generation)
            questions, tokens = corpus['questions'], corpus['tokens']
            model = BM25Okapi(tokens)
            logger.info('FAQ index ready (source=%s, questions=%d)', source, len(questions))
            if generation is not None:
                self._indices[key] = (time.monotonic() + 300, questions, tokens, model)
                self._indices.move_to_end(key)
                while len(self._indices) > 16:
                    self._indices.popitem(last=False)
            return questions, tokens, model

    @staticmethod
    def _softmax(scores):
        # Subtract the maximum to keep exp() stable for large BM25 scores.
        weights = np.exp(scores - np.max(scores))
        return weights / weights.sum()

    @staticmethod
    def _valid_answer(value, threshold):
        if not isinstance(value, dict):
            return False
        for field in ('id', 'chunk_id', 'question', 'answer'):
            if not isinstance(value.get(field), str) or not value[field].strip():
                return False
        confidence, score = value.get('confidence'), value.get('bm25_score')
        return (type(confidence) in (int, float) and math.isfinite(confidence)
                and threshold < confidence <= 1
                and type(score) in (int, float) and math.isfinite(score))

    def search(self, query, subject=None, material_ids=None, threshold=FAQ_THRESHOLD):
        if not isinstance(query, str) or not query.strip():
            return None
        query = query.strip()
        query_tokens = tokenize(query)
        if query_tokens == ['__empty__']:
            return None
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError('FAQ threshold must be between zero and one')
        generation = self.cache.generation() if self.cache else None
        kind = f'faq_answer:bm25-softmax:v1:{threshold!r}'
        cached = self.cache.get(kind, query, subject, material_ids) if self.cache else None
        if self._valid_answer(cached, threshold):
            # A cache hit still checks live SQL, scope, answer conflicts and source ID.
            current = self.fetch_answer(cached['question'], subject, material_ids)
            if current and all(current[field] == cached[field]
                               for field in ('id', 'chunk_id', 'answer')):
                logger.info('FAQ cache hit (Softmax=%.3f)', cached['confidence'])
                return {**current, 'confidence': cached['confidence'],
                        'bm25_score': cached['bm25_score'], 'cache_hit': True}
        data = self._load_data(subject, material_ids, generation)
        if data is None:
            return None
        questions, tokens, model = data
        scores = model.get_scores(query_tokens)
        if not np.isfinite(scores).all():
            return None
        # Normalize the FULL scoped corpus before choosing the best question.
        probabilities = self._softmax(scores)
        best = int(probabilities.argmax())
        confidence = float(probabilities[best])
        # Softmax alone would assign probability 1 to an unrelated singleton.
        if confidence <= threshold or not set(query_tokens).intersection(tokens[best]):
            logger.info('FAQ below threshold; continuing to RAG (Softmax=%.3f)', confidence)
            return None
        answer = self.fetch_answer(questions[best], subject, material_ids)
        if not answer or not answer['answer'].strip():
            return None
        result = {**answer, 'confidence': confidence, 'bm25_score': float(scores[best])}
        # SQL's BINARY signature belongs to persistence, not JSON answer payloads.
        payload = {field: result[field] for field in (
            'id', 'chunk_id', 'question', 'answer', 'confidence', 'bm25_score')}
        self._cache_set(kind, query, subject, material_ids, payload, generation)
        logger.info('FAQ matched (Softmax=%.3f)', confidence)
        return {**result, 'cache_hit': False}

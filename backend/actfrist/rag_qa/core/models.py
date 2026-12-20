"""Read-only lazy CPU inference; one shared lock bounds model working memory."""
import logging
import os
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class LocalModels:
    def __init__(self, models_dir, batch_size=4, threads=4):
        # Preserve the ASCII Windows junction used by SentencePiece 0.2.0.
        self.directory = Path(models_dir).absolute()
        self.batch_size, self.threads = batch_size, threads
        # Establish offline loading before the first BERT/FlagEmbedding/HF import.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        self.lock = threading.RLock()
        self._encoder = self._reranker = self._classifier = None
        self._tokenizer = None
        self._threads_configured = False

    def _torch(self):
        import torch
        if not self._threads_configured:
            torch.set_num_threads(self.threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                # Another shared model owner may already have initialized this process pool.
                pass
            self._threads_configured = True
        return torch

    def _path(self, name):
        path = self.directory / name
        if not self._present(name):
            raise FileNotFoundError(f'本地模型文件缺失或不完整：{name}')
        return str(path)

    def _present(self,name):
        path = self.directory/name
        if not (path/'config.json').is_file():
            return False
        if not any((path/file).is_file() for file in
                ('model.safetensors','pytorch_model.bin','model.safetensors.index.json','pytorch_model.bin.index.json')):
            return False
        if not any((path/file).is_file() for file in ('vocab.txt','tokenizer.json','sentencepiece.bpe.model')):
            return False
        if name=='bge-m3' and not all((path/file).is_file() for file in ('sparse_linear.pt','colbert_linear.pt')):
            return False
        return True

    def encode(self, texts):
        if not texts:
            return {'dense': [], 'sparse': []}
        with self.lock:
            self._torch()
            if self._encoder is None:
                # FlagEmbedding 1.3.5 does not forward local_files_only to every loader;
                # offline mode and verified absolute local directories enforce local reads.
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                from FlagEmbedding import BGEM3FlagModel
                self._encoder = BGEM3FlagModel(self._path('bge-m3'), use_fp16=False,
                    devices='cpu', local_files_only=True, trust_remote_code=False)
                logger.info('Loaded local BGE-M3 CPU')
            output = self._encoder.encode(list(texts), batch_size=self.batch_size, max_length=512,
                return_dense=True, return_sparse=True, return_colbert_vecs=False)
            dense = np.asarray(output['dense_vecs'], dtype=np.float32)
            if dense.shape != (len(texts), 1024) or not np.isfinite(dense).all():
                raise ValueError('BGE-M3 produced invalid dense vectors')
            if np.any(np.linalg.norm(dense, axis=1) == 0):
                raise ValueError('BGE-M3 produced zero vectors')
            sparse = [{int(k): float(v) for k, v in row.items() if float(v)>0}
                      for row in output['lexical_weights']]
            if len(sparse)!=len(texts) or any(k<0 or not np.isfinite(v) for row in sparse for k,v in row.items()):
                raise ValueError('BGE-M3 produced invalid sparse vectors')
            return {'dense': dense.tolist(), 'sparse': sparse}

    def rerank(self, query, texts):
        if not texts:
            return []
        with self.lock:
            self._torch()
            if self._reranker is None:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(self._path('bge-reranker-large'), device='cpu',
                    max_length=512, local_files_only=True, trust_remote_code=False)
                logger.info('Loaded local BGE reranker CPU')
            scores = self._reranker.predict([(query, text) for text in texts],
                batch_size=self.batch_size, show_progress_bar=False)
            values = np.asarray(scores, dtype=np.float32).reshape(-1)
            if len(values)!=len(texts) or not np.isfinite(values).all():
                raise ValueError('Reranker produced invalid scores')
            return values.tolist()

    def classify(self, query):
        with self.lock:
            torch = self._torch()
            if self._classifier is None:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                classifier_path = self._path('bert_query_classifier')
                # Classifier checkpoints without a vocabulary reuse the base Chinese tokenizer.
                tokenizer_path = (classifier_path if (Path(classifier_path)/'vocab.txt').exists()
                                  else self._path('bert-base-chinese'))
                self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path,
                    local_files_only=True, trust_remote_code=False)
                self._classifier = AutoModelForSequenceClassification.from_pretrained(
                    classifier_path, local_files_only=True, trust_remote_code=False).to('cpu').eval()
                logger.info('Loaded trained BERT query classifier CPU')
            encoding = self._tokenizer(query, truncation=True, padding=True,
                                       max_length=128, return_tensors='pt')
            with torch.inference_mode():
                probabilities = torch.softmax(self._classifier(**encoding).logits, dim=-1)[0]
            if not torch.isfinite(probabilities).all():
                raise ValueError('BERT produced invalid class probabilities')
            index = int(probabilities.argmax())
            if len(probabilities) != 2:
                raise ValueError('Expected a two-label BERT classifier')
            return {'category': ('通用知识', '专业咨询')[index], 'confidence':float(probabilities[index])}

    def status(self):
        return {'embedding_model':'bge-m3', 'device':'cpu',
                'encoder_loaded':self._encoder is not None,
                'reranker_loaded':self._reranker is not None,
                'classifier_loaded':self._classifier is not None,
                'models_present':all(self._present(name) for name in
                    ('bge-m3','bge-reranker-large','bert_query_classifier'))}

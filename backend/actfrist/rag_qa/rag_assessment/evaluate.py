"""Collect real SSE answers and evaluate with RAGAS; never synthesize scores."""
import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
from langchain_core.embeddings import Embeddings

from ...base.config import runtime_config
from ...model_router import LangChainDriver, Settings, safe_error


class ServiceEmbeddings(Embeddings):
    """Reuse the running BGE-M3 encoder instead of another 2GB model copy."""
    def __init__(self, app_url):
        self.url = app_url.rstrip('/') + '/api/v1/embeddings'

    @staticmethod
    def vectors(response, count):
        response.raise_for_status()
        vectors = response.json()['vectors']
        if len(vectors) != count or any(len(v) != 1024 for v in vectors):
            raise ValueError('BGE-M3 embedding service returned invalid dimensions')
        return vectors

    def embed_documents(self, texts):
        result = []
        with httpx.Client(timeout=300) as client:
            for start in range(0, len(texts), 10):
                batch = texts[start:start + 10]
                result.extend(self.vectors(client.post(self.url, json={'texts': batch}), len(batch)))
        return result

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts):
        result = []
        async with httpx.AsyncClient(timeout=300) as client:
            for start in range(0, len(texts), 10):
                batch = texts[start:start + 10]
                result.extend(self.vectors(await client.post(self.url, json={'texts': batch}), len(batch)))
        return result

    async def aembed_query(self, text):
        return (await self.aembed_documents([text]))[0]


def read_dataset(path, collect=False):
    raw = Path(path).read_text(encoding='utf-8-sig')
    rows = json.loads(raw) if raw.lstrip().startswith('[') else [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError('评估集必须包含至少一条记录。')
    for index, row in enumerate(rows, 1):
        for field in ('question', 'ground_truth') + (() if collect else ('answer',)):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'评估集第 {index} 条缺少 {field}。')
        if not collect and (not isinstance(row.get('contexts'), list) or
                not row['contexts'] or not all(isinstance(text, str) and text.strip() for text in row['contexts'])):
            raise ValueError(f'评估集第 {index} 条缺少原文 contexts。')
    return rows


async def collect_answers(rows, app_url):
    collected = []
    async with httpx.AsyncClient(timeout=600) as client:
        for row in rows:
            payload = {'question': row['question'], 'material_ids': row.get('material_ids', [])}
            if row.get('subject'):
                payload['subject'] = row['subject']
            answer, sources, complete, kind = '', [], False, None
            async with client.stream('POST', app_url.rstrip('/') + '/api/v1/chat', json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith('event: '):
                        kind = line[7:]
                    elif line.startswith('data: '):
                        data = json.loads(line[6:])
                        if kind == 'delta':
                            answer += data['text']
                        elif kind == 'sources':
                            sources = [source['text'] for source in data['items']]
                        elif kind == 'done':
                            complete = data['status'] == 'complete'
                        elif kind == 'error':
                            raise ValueError('应用问答未完成，停止评估。')
            if not complete or not answer.strip() or not sources:
                raise ValueError('应用未返回完整的有引用回答，停止评估。')
            collected.append({**row, 'answer': answer, 'contexts': sources})
    return collected


async def run(arguments):
    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    rows = read_dataset(arguments.dataset, arguments.collect)
    if arguments.collect:
        rows = await collect_answers(rows, arguments.app_url)
    config = runtime_config(arguments.data_dir)
    settings = Settings(config.app_data_dir, {'ollama_base_url': config.ollama_base_url,
                                            'ollama_model': config.ollama_model}).snapshot()
    output = Path(arguments.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if any(path.exists() for path in (output, output.with_suffix('.input.json'), output.with_suffix('.metadata.json'))):
        raise FileExistsError('评估输出已存在，请使用新的输出路径。')
    # Save actual evaluation input, including collected citations, for reproducibility.
    output.with_suffix('.input.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    async with LangChainDriver(arguments.provider, settings).opened_model(3500) as model:
        result = evaluate(Dataset.from_list([{key: row[key] for key in
                ('question', 'answer', 'contexts', 'ground_truth')} for row in rows]),
            metrics=[Faithfulness(), ResponseRelevancy(strictness=1),
                     LLMContextPrecisionWithReference(name='context_precision'), LLMContextRecall()],
            llm=LangchainLLMWrapper(model),
            embeddings=LangchainEmbeddingsWrapper(ServiceEmbeddings(arguments.app_url)),
            run_config=RunConfig(timeout=300, max_retries=1, max_workers=1),
            raise_exceptions=True, show_progress=False)
    frame = result.to_pandas()
    metrics = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall']
    if frame[metrics].isna().any().any():
        raise ValueError('评估存在缺失分数；未生成成功报告。')
    frame.to_csv(output, index=False, encoding='utf-8-sig')
    metadata = {'evaluated_at': datetime.now(timezone.utc).isoformat(), 'rows': len(rows),
        'ragas_version': '0.2.6', 'judge_provider': arguments.provider,
        'judge_model': settings['chat_model' if arguments.provider == 'openai' else 'ollama_model'],
        'embedding_model': 'BAAI/bge-m3', 'metrics': {name: float(frame[name].mean()) for name in metrics}}
    output.with_suffix('.metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description='Collect actual ActFrist answers and run RAGAS evaluation')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--provider', choices=['openai', 'ollama'], default='openai')
    parser.add_argument('--app-url', default='http://127.0.0.1:8765')
    parser.add_argument('--data-dir')
    parser.add_argument('--collect', action='store_true')
    arguments = parser.parse_args()
    try:
        asyncio.run(run(arguments))
    except FileExistsError:
        parser.exit(1, '评估输出已存在，请使用新的输出路径。\n')
    except Exception as error:
        parser.exit(1, safe_error(error) + '\n')


if __name__ == '__main__':
    main()

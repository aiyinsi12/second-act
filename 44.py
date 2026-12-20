import hashlib
import json
import os
import re
import sys
from pathlib import Path
from pprint import pprint
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from actfrist.rag_qa.core.vector_store import VectorStore
from pymilvus import AnnSearchRequest, DataType, MilvusClient, RRFRanker


MILVUS_URI = os.getenv("MILVUS_URI", str(PROJECT_ROOT / "milvus_demo.db"))
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "actfrist_chunks")


class DemoModels:
    """为教学脚本生成确定性的 1024 维稠密向量和稀疏向量。"""

    batch_size = 2

    def encode(self, texts):
        dense_rows, sparse_rows = [], []

        for text in texts:
            normalized = text.lower()
            tokens = re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", normalized)
            tokens += [left + right for left, right in zip(tokens, tokens[1:])]
            if not tokens:
                tokens = [normalized or "empty"]

            dense = [0.0] * 1024
            sparse = {}

            for token in tokens:
                digest = hashlib.blake2b(
                    token.encode("utf-8"),
                    digest_size=16,
                ).digest()
                dense_index = int.from_bytes(digest[:4], "big") % 1024
                sign = 1.0 if digest[4] % 2 else -1.0
                dense[dense_index] += sign

                sparse_index = int.from_bytes(digest[5:9], "big") % 100_000 + 1
                sparse[sparse_index] = sparse.get(sparse_index, 0.0) + 1.0

            norm = sum(value * value for value in dense) ** 0.5
            dense_rows.append([value / norm for value in dense])
            sparse_rows.append(sparse)

        return {"dense": dense_rows, "sparse": sparse_rows}

    def rerank(self, query, texts):
        """用轻量编码器计算相似度，代替正式 BGE reranker。"""
        if not texts:
            return []
        query_vector = self.encode([query])["dense"][0]
        text_vectors = self.encode(texts)["dense"]
        return [
            sum(left * right for left, right in zip(query_vector, vector))
            for vector in text_vectors
        ]


DEMO_CHUNKS = [
    {
        "id": "chunk-python-list-1",
        "material_id": "material-python",
        "subject": "python",
        "text": "Python 列表使用 append 方法向末尾添加元素。",
    },
    {
        "id": "chunk-python-list-2",
        "material_id": "material-python",
        "subject": "python",
        "text": "Python 可以使用 insert 方法在列表指定位置添加元素。",
    },
    {
        "id": "chunk-java-interface-1",
        "material_id": "material-java",
        "subject": "java",
        "text": "Java 接口定义一组方法签名，用于约束实现类的行为。",
    },
    {
        "id": "chunk-java-interface-2",
        "material_id": "material-java",
        "subject": "java",
        "text": "Java 类通过 implements 关键字实现接口。",
    },
]


class DemoStorage:
    """模拟 MySQL 引用回查，为本地 search 演示提供分块记录。"""

    def __init__(self, chunks):
        self.rows = {
            chunk["id"]: {**chunk, "indexed": 1}
            for chunk in chunks
        }

    def citation(self, chunk_id):
        row = self.rows.get(chunk_id)
        return dict(row) if row is not None else None

    def one(self, _sql, params):
        row = self.rows.get(params[0])
        return {"indexed": row["indexed"]} if row is not None else None


def scope_filter(subject=None, material_ids=None):
    """生成与正式 VectorStore 相同形式的标量过滤表达式。"""
    conditions = []
    if subject:
        conditions.append("subject == " + json.dumps(subject, ensure_ascii=False))
    if material_ids:
        conditions.append(
            "material_id in " + json.dumps(sorted(set(material_ids)), ensure_ascii=False)
        )
    return " and ".join(conditions)


def ensure_collection(client, collection_name):
    """集合不存在时，创建脚本需要的五字段双向量集合。"""
    if client.has_collection(collection_name):
        return

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
    schema.add_field("material_id", DataType.VARCHAR, max_length=64)
    schema.add_field("subject", DataType.VARCHAR, max_length=32)
    schema.add_field("chunk_text", DataType.VARCHAR, max_length=2048)
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

    indexes = client.prepare_index_params()
    indexes.add_index(
        field_name="dense",
        index_type="AUTOINDEX",
        metric_type="COSINE",
    )
    indexes.add_index(
        field_name="sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
        params={"inverted_index_algo": "DAAT_MAXSCORE"},
    )

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=indexes,
        consistency_level="Strong",
    )


def upsert_entities(client, collection_name, models, chunks):
    """新增或更新向量；chunks 应来自 MySQL 的文档分块记录。"""
    for offset in range(0, len(chunks), models.batch_size):
        batch = chunks[offset:offset + models.batch_size]

        # 文本新增或发生变化时，重新生成两类向量。
        encoded = models.encode([row["text"] for row in batch])
        records = [
            {
                "id": row["id"],
                "material_id": row["material_id"],
                "subject": row["subject"],
                "chunk_text": row["text"],
                "dense": dense,
                "sparse": sparse,
            }
            for row, dense, sparse in zip(
                batch, encoded["dense"], encoded["sparse"]
            )
        ]

        if len(records) != len(batch):
            raise ValueError("向量数量与文档分块数量不一致")

        # 主键不存在时新增，已存在时以完整记录覆盖。
        pprint(client.upsert(
            collection_name=collection_name,
            data=records,
        ))

    client.flush(collection_name)


def delete_material_entities(client, collection_name, material_id):
    """删除指定资料在 Milvus 中的全部分块向量。"""
    # 用 JSON 编码字符串，避免引号等字符破坏过滤表达式。
    expression = "material_id == " + json.dumps(material_id)

    return client.delete(
        collection_name=collection_name,
        filter=expression,
    )


def query_operation(client, collection_name, models):
    """演示六种向量搜索方式。"""
    encoded = models.encode([
        "Python 列表如何添加元素？",
        "Java 接口有什么作用？",
    ])
    vectors = encoded["dense"]

    # 两个向量字段共存时，明确指定搜索 dense 字段。
    common = {
        "collection_name": collection_name,
        "anns_field": "dense",
        "limit": 5,
        "search_params": {
            "metric_type": "COSINE",
            "params": {},
        },
    }

    # 1. 单向量搜索：传入一个查询向量。
    print("\n1. 单向量搜索")
    pprint(client.search(**common, data=vectors[:1]))

    # 2. 批量向量搜索：每个查询向量对应一组结果。
    print("\n2. 批量向量搜索")
    pprint(client.search(**common, data=vectors))

    # 3. 分区搜索（扩展示例）：使用已经存在的分区。
    # 本项目没有创建业务分区，通常只有 _default。
    print("\n3. 分区搜索")
    if MILVUS_URI.startswith(("http://", "https://")):
        partitions = client.list_partitions(collection_name)
    else:
        # Milvus Lite 暂未实现 list_partitions，但仍支持搜索默认分区。
        partitions = ["_default"]
    print("已有分区：", partitions)

    pprint(client.search(
        **common,
        data=vectors[:1],
        partition_names=partitions,
    ))

    # 4. 指定返回字段：只展示需要的元数据。
    print("\n4. 指定返回字段")
    pprint(client.search(
        **common,
        data=vectors[:1],
        output_fields=["material_id", "subject","chunk_text"],
    ))

    # 5. 过滤搜索：只在 Python 学科的实体中搜索。
    # 项目还可以通过 material_id 限定资料范围。
    print("\n5. 学科过滤搜索")
    pprint(client.search(
        **common,
        data=vectors[:1],
        filter='subject == "python"',
        output_fields=["material_id", "subject"],
    ))

    # 6. 范围搜索（扩展示例）：设置相似度分数区间。
    # COSINE 使用 radius < 分数 <= range_filter。
    # 以下 0.4、0.9 为教学示例阈值。
    print("\n6. 范围搜索")
    range_options = {
        **common,
        "search_params": {
            "metric_type": "COSINE",
            "params": {
                "radius": 0.4,
                "range_filter": 0.9,
            },
        },
    }

    pprint(client.search(
        **range_options,
        data=vectors[:1],
        output_fields=["material_id", "subject"],
    ))


def hybrid_operation(
    client, collection_name, models, query,
    subject=None, material_ids=None, limit=6,
):
    """演示项目使用的稠密、稀疏向量融合步骤。"""
    encoded = models.encode([query])
    expression = scope_filter(subject, material_ids)
    candidate_count = min(64, max(20, limit * 4))

    # 稠密向量使用 COSINE，稀疏向量使用 IP。
    requests = [
        AnnSearchRequest(
            data=encoded["dense"],
            anns_field="dense",
            param={"metric_type": "COSINE", "params": {}},
            limit=candidate_count,
            expr=expression,
        )
    ]

    # 稀疏向量为空时，保留稠密向量检索。
    if encoded["sparse"][0]:
        requests.append(AnnSearchRequest(
            data=encoded["sparse"],
            anns_field="sparse",
            param={"metric_type": "IP", "params": {}},
            limit=candidate_count,
            expr=expression,
        ))

    return client.hybrid_search(
        collection_name=collection_name,
        reqs=requests,
        ranker=RRFRanker(),
        limit=limit,
        output_fields=["material_id", "subject"],
        consistency_level="Strong",
    )


def main():
    models = DemoModels()
    client = MilvusClient(uri=MILVUS_URI, timeout=30)

    try:
        collection_name = COLLECTION_NAME

        print(f"Milvus URI：{MILVUS_URI}")
        print(f"当前集合：{collection_name}")
        ensure_collection(client, collection_name)

        # 写入可重复执行的演示数据，避免查询结果为空。
        upsert_entities(client, collection_name, models, DEMO_CHUNKS)
        client.load_collection(collection_name, timeout=60)

        # 运行单路、批量、分区、字段、过滤、范围及混合检索。
        query_operation(client, collection_name, models)

        print("\n7. 稠密与稀疏向量混合检索")
        pprint(hybrid_operation(
            client, collection_name, models,
            query="Python 列表如何添加元素？",
            subject="python",
        ))

        print("\n8. 调用 44.py 内的 DemoVectorStore.search")
        config = SimpleNamespace(
            milvus_uri=MILVUS_URI,
            milvus_collection=collection_name,
        )
        vector_store = DemoVectorStore(
            config,
            models,
            storage=DemoStorage(DEMO_CHUNKS),
            client=client,
        )
        results = vector_store.search(
            "好看的电视剧",
            subject="python",
            limit=3,
        )
        pprint(results)
    finally:
        client.close()


class DemoVectorStore(VectorStore):
    def search(self, query, subject=None, material_ids=None, limit=6):
        """混合检索，回查 MySQL 后使用本地模型重排。"""
        with self.lock:
            print(
                f"[44.py search] 开始：query={query!r}, "
                f"subject={subject!r}, material_ids={material_ids!r}, limit={limit}"
            )
            self.ensure()
            print(f"[44.py search] 集合已就绪：{self.name}")

            from pymilvus import AnnSearchRequest, RRFRanker

            if self.storage is None:
                raise RuntimeError(
                    "VectorStore requires SQL storage to verify citations"
                )

            encoded = self.models.encode([query])
            print(
                f"[44.py search] dense 维度：{len(encoded['dense'][0])}，"
                f"sparse 非零项：{len(encoded['sparse'][0])}"
            )
            filter_value = self.scope_filter(subject, material_ids)
            n = min(64, max(20, limit * 4))
            print(
                f"[44.py search] 候选数量：{n}，"
                f"过滤条件：{filter_value or '无'}"
            )

            # 稠密向量：使用余弦相似度搜索。
            requests = [
                AnnSearchRequest(
                    data=encoded["dense"],
                    anns_field="dense",
                    param={"metric_type": "COSINE", "params": {}},
                    limit=n,
                    expr=filter_value,
                )
            ]

            # 稀疏向量非空时，加入稀疏检索。
            if encoded["sparse"][0]:
                requests.append(AnnSearchRequest(
                    data=encoded["sparse"],
                    anns_field="sparse",
                    param={"metric_type": "IP", "params": {}},
                    limit=n,
                    expr=filter_value,
                ))

            # 使用 RRF 融合排名，取得候选分块。
            hits = self.client.hybrid_search(
                collection_name=self.name,
                reqs=requests,
                ranker=RRFRanker(),
                limit=n,
                output_fields=["material_id", "subject"],
                consistency_level="Strong",
            )[0]
            print(f"[44.py search] Milvus 候选数量：{len(hits)}")

            rows, seen = [], set()

            for hit in hits:
                chunk_id = hit["id"]

                if chunk_id in seen:
                    continue
                seen.add(chunk_id)

                # 回查 MySQL，核对分块是否存在以及检索范围。
                row = self.storage.citation(chunk_id)
                if row is None or (
                    subject and row["subject"] != subject
                ) or (
                    material_ids and row["material_id"] not in material_ids
                ):
                    continue

                # 已失效或尚未完成索引的分块不进入结果。
                current = self.storage.one(
                    "SELECT indexed FROM chunks WHERE id=?",
                    (chunk_id,),
                )
                if current and current["indexed"]:
                    rows.append(row)

            print(f"[44.py search] SQL 校验后有效结果：{len(rows)}")
            if not rows:
                print("[44.py search] 没有有效结果，返回空列表")
                return []

            # 使用 BGE-reranker-large 重排，并过滤低分结果。
            scores = self.models.rerank(
                query, [r["text"] for r in rows]
            )
            print(f"[44.py search] rerank 完成：{len(scores)} 条")
            results = [
                r
                for score, r in sorted(
                    zip(scores, rows),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
                if score >= 0.05
            ][:limit]
            print(f"[44.py search] 最终返回：{len(results)} 条")
            for index, row in enumerate(results, start=1):
                print(
                    f"[44.py search] 第 {index} 条："
                    f"id={row['id']}, subject={row['subject']}, "
                    f"text={row['text']!r}"
                )
            return results


if __name__ == "__main__":
    main()

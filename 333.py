"""ActFrist Milvus 集合与索引教学示例，请保存到项目根目录。"""

import os
from pathlib import Path
from pprint import pprint

PROJECT_ROOT = Path(__file__).resolve().parent

from pymilvus import DataType, MilvusClient


# 默认使用无需 Docker 的本地 Milvus Lite。
# 如需连接正式服务，可设置 MILVUS_URI=http://127.0.0.1:19530。
MILVUS_URI = os.getenv("MILVUS_URI", str(PROJECT_ROOT / "milvus_demo.db"))
MILVUS_COLLECTION = os.getenv("MILVUS_COLLECTION", "actfrist_chunks")


def validate_schema(description):
    """校验已有集合的字段类型、主键设置、字符串长度和向量维度。"""
    fields = {field["name"]: field for field in description["fields"]}
    expected_types = {
        "id": DataType.VARCHAR,
        "material_id": DataType.VARCHAR,
        "subject": DataType.VARCHAR,
        "dense": DataType.FLOAT_VECTOR,
        "sparse": DataType.SPARSE_FLOAT_VECTOR,
    }

    # 1. 检查项目需要的五个字段及其类型。
    for name, expected_type in expected_types.items():
        if name not in fields:
            raise ValueError(f"集合缺少字段：{name}")

        if fields[name]["type"] != expected_type:
            raise ValueError(f"字段 {name} 的类型应为 {expected_type.name}")

    # 2. 检查主键和动态字段设置。
    if not fields["id"].get("is_primary", False):
        raise ValueError("id 字段必须是主键")

    if description.get("auto_id", False):
        raise ValueError("本项目要求 auto_id=False，由程序提供主键")

    if description.get("enable_dynamic_field", False):
        raise ValueError("本项目要求 enable_dynamic_field=False")

    # 3. 检查字符串字段的最大长度。
    for name, expected_length in {
        "id": 64,
        "material_id": 64,
        "subject": 32,
    }.items():
        actual_length = int(fields[name]["params"].get("max_length", 0))

        if actual_length != expected_length:
            raise ValueError(
                f"字段 {name} 的 max_length 应为 {expected_length}，"
                f"实际为 {actual_length}"
            )

    # 4. BGE-M3 的稠密向量必须是 1024 维。
    dimension = int(fields["dense"]["params"].get("dim", 0))

    if dimension != 1024:
        raise ValueError(f"dense 向量维度应为 1024，实际为 {dimension}")

def validate_indexes(index_infos):
    """按字段检查两个向量索引，避免把“有索引”当成“索引齐全”。"""
    indexes_by_field = {
        info["field_name"]: info for info in index_infos
    }
    expected_indexes = {
        "dense": ("AUTOINDEX", "COSINE"),
        "sparse": ("SPARSE_INVERTED_INDEX", "IP"),
    }

    for field_name, (index_type, metric_type) in expected_indexes.items():
        info = indexes_by_field.get(field_name)

        # 1. 分别确认 dense、sparse 都有索引。
        if info is None:
            raise ValueError(f"向量字段 {field_name} 缺少索引")

        # 2. 检查索引类型和相似度度量方式。
        if info.get("index_type") != index_type:
            raise ValueError(f"{field_name} 的索引类型应为 {index_type}")

        if info.get("metric_type") != metric_type:
            raise ValueError(f"{field_name} 的度量方式应为 {metric_type}")

        # 3. 索引正在构建或构建失败时，停止加载并提示实际状态。
        state = info.get("state")

        if state != "Finished":
            raise RuntimeError(
                f"{field_name} 索引尚未构建完成，当前状态：{state}；"
                "请检查索引状态后重新运行"
            )

def operate_table():
    """连接 Milvus，创建或校验集合，并输出索引详情。"""
    client = None

    try:
        # 1. 使用演示配置连接 Milvus。
        collection_name = MILVUS_COLLECTION
        client = MilvusClient(uri=MILVUS_URI, timeout=30)
        print("Milvus 客户端已连接")
        print(f"Milvus URI：{MILVUS_URI}")
        print(f"当前集合：{collection_name}")

        # 2. 集合不存在时，按项目实际结构创建。
        if not client.has_collection(collection_name):
            schema = MilvusClient.create_schema(
                auto_id=False,               # 主键由程序提供
                enable_dynamic_field=False,  # 关闭动态字段
            )

            # 分块编号：字符串主键。
            schema.add_field(
                "id", DataType.VARCHAR,
                is_primary=True, max_length=64,
            )

            # 资料编号：关联原始资料。
            schema.add_field(
                "material_id", DataType.VARCHAR, max_length=64,
            )

            # 学科：用于分类和条件过滤。
            schema.add_field(
                "subject", DataType.VARCHAR, max_length=32,
            )

            # BGE-M3 生成的 1024 维稠密向量。
            schema.add_field(
                "dense", DataType.FLOAT_VECTOR, dim=1024,
            )

            # BGE-M3 生成的稀疏向量。
            schema.add_field(
                "sparse", DataType.SPARSE_FLOAT_VECTOR,
            )

            # 3. 分别配置稠密向量与稀疏向量索引。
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
            print("集合创建成功")
        else:
            print("集合已存在，开始校验")

        # 4. 新建或已存在的集合，都检查字段和向量维度。
        description = client.describe_collection(collection_name)
        validate_schema(description)
        print("集合结构校验通过")
        print(description)

        # 5. 获取索引详情，再按字段校验两个向量索引。
        index_names = client.list_indexes(collection_name)
        index_infos = [
            client.describe_index(
                collection_name=collection_name,
                index_name=index_name,
            )
            for index_name in index_names
        ]

        validate_indexes(index_infos)
        print("dense、sparse 索引校验通过")

        # 6. 两项校验通过后，加载集合供后续检索。
        client.load_collection(collection_name, timeout=60)
        print("集合加载成功")

        # 7. 输出索引详细信息，便于教学截图。
        print("\n========== 索引详细信息 ==========")

        for info in index_infos:
            print(f"\n索引名称：{info['index_name']}")
            pprint(info, sort_dicts=False)

        print("\n集合操作完成")

    except Exception as error:
        print(f"操作失败：{error}")
        raise

    finally:
        # 8. 无论成功或失败，都关闭已创建的客户端。
        if client is not None:
            client.close()
            print("Milvus 客户端已关闭")

def upsert(self, chunks):
    """将文档分块转换为向量，新增或覆盖 Milvus 实体。"""

    # 1. 使用共享锁，协调并发操作。
    with self.lock:
        # 检查并加载集合。
        self.ensure()

        # 2. 按模型配置分批处理，默认每批 4 条。
        batch_size = getattr(self.models, "batch_size", 4)

        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset:offset + batch_size]

            # 3. 使用 BGE-M3 编码文档正文。
            # 同时生成 1024 维稠密向量和稀疏向量。
            encoded = self.models.encode([
                chunk["text"] for chunk in batch
            ])

            # 4. 按集合 Schema 组装完整实体。
            records = [
                {
                    "id": chunk["id"],                    # 分块编号
                    "material_id": chunk["material_id"],  # 资料编号
                    "subject": chunk["subject"],          # 学科
                    "dense": dense,                       # 稠密向量
                    "sparse": sparse,                     # 稀疏向量
                }
                for chunk, dense, sparse in zip(
                    batch,
                    encoded["dense"],
                    encoded["sparse"],
                )
            ]

            # 检查每个分块是否都有对应的向量。
            if len(records) != len(batch):
                raise ValueError(
                    "BGE-M3 embedding count does not match chunks"
                )

            # 5. 主键不存在时新增，已存在时覆盖完整实体。
            self.client.upsert(
                collection_name=self.name,
                data=records,
            )

        # 6. 刷新集合数据。
        self.client.flush(collection_name=self.name)


def delete_material(self, material_id):
    """删除指定资料在 Milvus 中的全部分块向量。"""

    with self.lock:
        self.ensure()

        # 按资料编号过滤，JSON 编码用于正确处理特殊字符。
        self.client.delete(
            collection_name=self.name,
            filter="material_id == " + json.dumps(
                material_id,
                ensure_ascii=False,
            ),
        )

if __name__ == "__main__":
    operate_table()

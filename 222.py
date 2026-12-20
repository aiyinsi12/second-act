import os
from pathlib import Path

from pymilvus import MilvusClient


# 默认使用本地文件型 Milvus Lite，无需 Docker。
# 如需连接正式 Milvus 服务，可设置：
# export MILVUS_URI=http://127.0.0.1:19530
PROJECT_ROOT = Path(__file__).resolve().parent
MILVUS_URI = os.getenv("MILVUS_URI", str(PROJECT_ROOT / "milvus_demo.db"))


# 1. 连接 Milvus 数据库
def connect_milvus() -> MilvusClient:
    """
    创建 Milvus 数据库客户端。
    Returns:
        MilvusClient: Milvus 客户端实例
    """
    print("正在连接 Milvus 数据库...")
    if not MILVUS_URI:
        raise ValueError("Milvus 连接地址未配置！")

    print(f"Milvus URI：{MILVUS_URI}")
    client = MilvusClient(uri=MILVUS_URI)
    return client


# 2. 验证数据库连接
def check_connection(client: MilvusClient):
    """
    通过查询集合列表验证 Milvus 是否可正常访问。
    """
    # 查询当前数据库中的所有集合
    collections = client.list_collections()
    print("✅ Milvus 数据库连接成功！")
    print(f"当前集合数量：{len(collections)}")
    print(f"集合列表：{collections}")


# 3. 程序入口
if __name__ == "__main__":
    client = None
    try:
        # 创建数据库连接
        client = connect_milvus()
        # 验证连接并输出结果
        check_connection(client)
    except Exception as e:
        print(f"❌ Milvus 数据库操作失败：{e}")
    finally:
        # 关闭客户端，释放连接资源
        if client is not None:
            client.close()
            print("Milvus 客户端已关闭。")

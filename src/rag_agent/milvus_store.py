from __future__ import annotations

from typing import Iterable

from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

from .config import MILVUS_COLLECTION, MILVUS_DIM, MILVUS_TOKEN, MILVUS_URI


def _connect() -> None:#连接到Milvus数据库，使用配置中的URI和可选的令牌进行连接
    kwargs = {"uri": MILVUS_URI}
    if MILVUS_TOKEN:
        kwargs["token"] = MILVUS_TOKEN
    connections.connect(alias="default", **kwargs)


def ensure_collection() -> Collection:#确保Milvus集合存在，如果不存在则创建它
    _connect()
    if utility.has_collection(MILVUS_COLLECTION):
        col = Collection(MILVUS_COLLECTION)
        col.load()
        return col
    #定义集合的字段模式，包括一个整数ID字段和一个浮点向量字段
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=MILVUS_DIM),
    ]
    schema = CollectionSchema(fields=fields, description="rag chunk vectors")
    col = Collection(name=MILVUS_COLLECTION, schema=schema)
    index_params = {
        "index_type": "HNSW",
        "metric_type": "IP",
        "params": {"M": 16, "efConstruction": 200},
    }
    col.create_index(field_name="vector", index_params=index_params)
    col.load()#milvus数据加载到内存中才能搜索这一步必不可少
    return col


def rebuild_collection(vectors: Iterable[list[float]]) -> None:#全量覆盖更新 将向量 塞入milvus
    _connect()
    if utility.has_collection(MILVUS_COLLECTION):
        utility.drop_collection(MILVUS_COLLECTION)
    col = ensure_collection()

    vecs = list(vectors)
    ids = list(range(len(vecs)))
    if vecs:
        col.insert([ids, vecs])


def search_vector(query_vec: list[float], top_k: int) -> list[tuple[int, float]]:#搜索与查询向量相似的向量，返回前top_k个结果的ID和相似度分数
    col = ensure_collection()
    params = {"metric_type": "IP", "params": {"ef": 64}}
    res = col.search(
        data=[query_vec],
        anns_field="vector",
        param=params,
        limit=top_k,
        output_fields=["id"],
    )
    hits: list[tuple[int, float]] = []
    for h in res[0]:
        hits.append((int(h.id), float(h.score)))
    return hits#返回搜索结果的ID和相似度分数列表

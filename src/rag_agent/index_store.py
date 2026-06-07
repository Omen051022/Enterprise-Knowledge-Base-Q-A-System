from __future__ import annotations

import json
from pathlib import Path

from .models import IndexedChunk


def save_index(path: Path, items: list[IndexedChunk]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)#确保索引文件所在的目录存在，如果不存在则创建它
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json(ensure_ascii=False) + "\n")#将索引项列表保存到指定路径的文件中，每个项以JSON格式写入一行
#明indexed chunk是一个pydantic（v2）模型，pydantic序列化很快还能处理复杂类型

def load_index(path: Path) -> list[IndexedChunk]:
    if not path.exists():
        return []
    out: list[IndexedChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            out.append(IndexedChunk.model_validate(json.loads(line)))
    return out

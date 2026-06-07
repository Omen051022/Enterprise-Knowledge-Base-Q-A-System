from __future__ import annotations

import re

from .models import Chunk, RawDoc


def clean_text(text: str) -> str:#文本的清洗
    text = text.replace("\u3000", " ")#全角空格替换为半角空格
    text = re.sub(r"\n{3,}", "\n\n", text)#连续多个换行替换为两个换行
    text = re.sub(r"[ \t]{2,}", " ", text)#连续多个空格或制表符替换为一个空格
    noise_patterns = [r"\u7248\u6743\u6240\u6709", r"\u7b2c\s*\d+\s*\u9875"]#版权声明和页码的正则表达式
    for p in noise_patterns:
        text = re.sub(p, "", text)#删除版权声明和页码
    return text.strip()#删除首尾空格


def chunk_text(text: str, size: int, overlap: int) -> list[str]:#文本的切分，滑动窗口切分
    if size <= overlap:
        raise ValueError("chunk size must be greater than overlap")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def build_chunks(doc: RawDoc, chunk_size: int, overlap: int) -> list[Chunk]:#主控函数，清洗文档后调用切分，然后封装成chunk对象
    cleaned = clean_text(doc.content)
    parts = chunk_text(cleaned, chunk_size, overlap)
    out: list[Chunk] = []
    for i, part in enumerate(parts, start=1):
        out.append(
            Chunk(
                chunk_id=f"{doc.doc_id}_c{i}",
                doc_id=doc.doc_id,
                title=doc.title,
                source=doc.source,#文档的来源，例如文件路径或URL
                created_at=doc.created_at,#文档的创建时间
                page=1,#文档的页码
                text=part,#chunk的文本内容
            )
        )
    return out

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
保险条款知识库向量索引构建脚本

遍历 docs/ 目录下的 PDF/TXT → 解析文本 → 按段落切片 → 嵌入 → 写入 NumPy 文件

用法：
  python kb_build_index.py          # 增量构建（跳过已有集合）
  python kb_build_index.py --force  # 强制全量重建
"""

import os
import sys
import json
import re
import time
from typing import Dict, List

from kb_vector_store import KBVectorStore, COLLECTIONS, VECTOR_DIR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")

# 向量切片参数
CHUNK_SIZE = 800       # 切片最大字数
CHUNK_OVERLAP = 100    # 切片重叠字数


def chunk_paragraph(text: str, max_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """按段落切分文本，上限 max_size 字，重叠 overlap 字。

    保险条款的结构是"条款编号 + 内容"，段落是自然边界。
    PDF 提取的文本可能没有空行分段，所以单段超过 max_size 时强制切分。
    """
    if not text or len(text.strip()) == 0:
        return []

    if len(text) <= max_size:
        return [text.strip()]

    # 按空行分段；如果没有空行，按单个换行分段
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    if not paragraphs:
        # 没有空行，按单个换行分段
        paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    if not paragraphs:
        return [text.strip()]

    chunks = []
    current_chunk = []

    for para in paragraphs:
        # 单段超过 max_size，强制切分（PDF 表格/长条款可能整段无换行）
        if len(para) > max_size:
            # 先保存当前已累积的 chunk
            if current_chunk:
                chunks.append('\n\n'.join(current_chunk).strip())
                current_chunk = []
            # 按 max_size - overlap 步长强制切分
            step = max_size - overlap
            for j in range(0, len(para), step):
                chunk = para[j:j + max_size]
                if chunk.strip():
                    chunks.append(chunk.strip())
            continue

        para_len = len(para)
        current_len = sum(len(p) + 1 for p in current_chunk) if current_chunk else 0

        if current_chunk and current_len + para_len + 1 > max_size:
            # 当前切片已满，保存
            chunks.append('\n\n'.join(current_chunk).strip())
            # 重叠：保留当前切片末尾 overlap 字
            tail = current_chunk[-1] if current_chunk else ""
            overlap_text = tail[-overlap:] if len(tail) > overlap else tail
            current_chunk = [overlap_text, para] if overlap_text else [para]
        else:
            current_chunk.append(para)

    if current_chunk:
        chunks.append('\n\n'.join(current_chunk).strip())

    return chunks


def extract_text_from_pdf(filepath: str) -> str:
    """从 PDF 提取文本（pdfplumber）"""
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(filepath) as pdf:
            for page in pdf.pages:
                # 提取正文文本
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
                # 提取表格（保险条款大量表格）
                tables = page.extract_tables()
                for table in tables:
                    for row in table:
                        row_text = ' | '.join(str(cell) if cell else '' for cell in row)
                        text_parts.append(row_text)
        return '\n'.join(text_parts)
    except Exception as e:
        print(f"  [PDF 解析失败] {filepath}: {e}")
        return ""


def extract_text_from_txt(filepath: str) -> str:
    """从 TXT 提取文本"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except UnicodeDecodeError:
        # 尝试 GBK 编码
        try:
            with open(filepath, 'r', encoding='gbk') as f:
                return f.read()
        except Exception as e:
            print(f"  [TXT 解析失败] {filepath}: {e}")
            return ""
    except Exception as e:
        print(f"  [TXT 解析失败] {filepath}: {e}")
        return ""


def detect_product_name(filename: str, text: str) -> str:
    """从文件名或文本中检测产品名称"""
    # 从文件名提取（去掉序号和扩展名）
    base = os.path.splitext(filename)[0]
    # 去掉前缀序号（如 "1-"）
    product = re.sub(r'^\d+-', '', base)
    # 去掉括号内容（如 "（亚马逊）"）
    product = re.sub(r'[（(].*?[)）]', '', product).strip()
    return product if product else base


def index_documents(store: KBVectorStore):
    """索引所有保险条款文档"""
    print("[建库] 索引保险条款文档...")

    ids_bm25, docs_bm25, metas_bm25 = [], [], []
    ids_vec, docs_vec, metas_vec = [], [], []
    total_bm25 = 0
    total_vec = 0

    for filename in sorted(os.listdir(DOCS_DIR)):
        filepath = os.path.join(DOCS_DIR, filename)
        if not os.path.isfile(filepath):
            continue

        ext = os.path.splitext(filename)[1].lower()
        if ext not in ('.txt', '.pdf'):
            continue

        print(f"  解析: {filename}")

        # 提取文本
        if ext == '.pdf':
            text = extract_text_from_pdf(filepath)
        else:
            text = extract_text_from_txt(filepath)

        if not text or len(text.strip()) < 50:
            print(f"    [跳过] 文本为空或过短 ({len(text.strip()) if text else 0} 字)")
            continue

        product = detect_product_name(filename, text)

        # 文本清洗：去页眉页脚、合并多余换行
        text = re.sub(r'\n{3,}', '\n\n', text)  # 3+ 换行合并为 2
        text = re.sub(r'第\s*\d+\s*页\s*/\s*共\s*\d+\s*页', '', text)  # 去页码
        text = text.strip()

        # 切片
        chunks = chunk_paragraph(text)
        print(f"    切片: {len(chunks)} 片, 总字数: {len(text)}")

        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue

            chunk_id = f"insurance:{product}:chunk:{i}"

            # 向量轨道：按段落切片
            ids_vec.append(chunk_id)
            docs_vec.append(chunk)
            metas_vec.append({
                "source_file": filename,
                "product": product,
                "entry_type": "保险条款",
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text_preview": chunk[:200],
                "source": "insurance_vec_chunk",
                "char_count": len(chunk),
            })

            # BM25 轨道：与向量轨道用同样的切片，方便 RRF 融合
            ids_bm25.append(chunk_id)
            docs_bm25.append(chunk)
            metas_bm25.append({
                "source_file": filename,
                "product": product,
                "entry_type": "保险条款",
                "chunk_index": i,
                "total_chunks": len(chunks),
                "text_preview": chunk[:200],
                "source": "insurance_bm25_chunk",
                "char_count": len(chunk),
            })

        # 批量写入
        if len(ids_vec) >= 50:
            store.add("kb_insurance_vec", ids_vec, docs_vec, metas_vec)
            total_vec += len(ids_vec)
            print(f"    [Vec] 已写入 {total_vec} 条...")
            ids_vec, docs_vec, metas_vec = [], [], []
            time.sleep(2)  # 嵌入 API 限流间隔

        if len(ids_bm25) >= 50:
            store.add("kb_insurance_bm25", ids_bm25, docs_bm25, metas_bm25)
            total_bm25 += len(ids_bm25)
            print(f"    [BM25] 已写入 {total_bm25} 条...")
            ids_bm25, docs_bm25, metas_bm25 = [], [], []

    # 剩余写入
    if ids_vec:
        store.add("kb_insurance_vec", ids_vec, docs_vec, metas_vec)
        total_vec += len(ids_vec)
    if ids_bm25:
        store.add("kb_insurance_bm25", ids_bm25, docs_bm25, metas_bm25)
        total_bm25 += len(ids_bm25)

    print(f"  保险条款索引完成: BM25={total_bm25} 条, Vector={total_vec} 条")


def build(force: bool = False):
    """主入口"""
    store = KBVectorStore()

    if force:
        print("[建库] 强制重建模式")
        for col in list(COLLECTIONS):
            store.delete_collection(col)
        print("[建库] 旧集合已清理，开始全量重建...")
        index_documents(store)
    else:
        stats = store.get_stats()
        existing = sum(stats.values())
        if existing > 0:
            print(f"[建库] 向量库已有 {existing} 条记录，跳过构建")
            print(f"  各集合: {stats}")
            print(f"  如需重建，运行: python kb_build_index.py --force")
            return
        print("[建库] 向量库为空，开始构建...")
        index_documents(store)

    stats = store.get_stats()
    total = sum(stats.values())
    print(f"\n[建库] 全部完成! 总计 {total} 条向量")
    print(f"  各集合: {stats}")
    print(f"  存储路径: {VECTOR_DIR}")


if __name__ == "__main__":
    force = "--force" in sys.argv
    build(force)

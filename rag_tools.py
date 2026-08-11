#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RAG 检索工具 - 保险条款混合检索（BM25 + 向量 + RRF 融合）

供子 Agent 调用的工具函数。
"""

import os
import re
import json
from typing import Dict, List, Optional

from kb_vector_store import KBVectorStore

# ====== 初始化向量存储 ======
_vector_store = None
try:
    _vector_store = KBVectorStore()
    _stats = _vector_store.get_stats()
    _total = sum(_stats.values())
    print(f"[初始化] 向量知识库已加载: {_stats}, 总计 {_total} 条")
except Exception as e:
    print(f"[警告] 向量知识库不可用: {e}")

# ====== 文档元数据缓存 ======
_docs_metadata: Dict[str, List[dict]] = {}
_docs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")


def _load_metadata():
    """从 docs/ 目录加载文档元数据"""
    global _docs_metadata
    if _docs_metadata:
        return
    for filename in sorted(os.listdir(_docs_dir)):
        filepath = os.path.join(_docs_dir, filename)
        if not os.path.isfile(filepath):
            continue
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ('.txt', '.pdf'):
            continue
        base = os.path.splitext(filename)[0]
        product = re.sub(r'^\d+-', '', base)
        product = re.sub(r'[（(].*?[)）]', '', product).strip()
        _docs_metadata[product] = {
            "product": product,
            "source_file": filename,
            "file_type": ext,
            "filepath": filepath,
        }


_load_metadata()


def _normalize_for_match(s: str) -> str:
    """去除装饰性标点，用于文本匹配。"""
    for ch in "「」『』""''（）()【】《》":
        s = s.replace(ch, "")
    return s


def _match_all_in(query: str, text: str) -> bool:
    """检查 text 中是否包含 query 的至少一半词（空格分词）。
    宽松 AND 逻辑：单关键词退化为普通子串匹配；多关键词要求至少 ceil(N/2) 个词在 text 中。"""
    words = query.split()
    if not words:
        return False
    normalized_text = _normalize_for_match(text)
    matched = sum(1 for w in words if _normalize_for_match(w) in normalized_text)
    threshold = max(1, (len(words) + 1) // 2)
    return matched >= threshold


def _extract_snippet(text: str, query: str, window: int = 120) -> str:
    """提取覆盖最多搜索词的窗口片段。"""
    words = query.split()
    if not words:
        return text[:240].replace('\n', ' ').strip()

    # 长文档多搜索词：找到覆盖最多不同搜索词的窗口位置
    best_pos = -1
    best_count = 0
    for w in words:
        pos = 0
        while True:
            idx = text.find(w, pos)
            if idx == -1:
                break
            window_text = text[max(0, idx - window):min(len(text), idx + window)]
            count = sum(1 for w2 in words if w2 in window_text)
            if count > best_count:
                best_count = count
                best_pos = idx
            pos = idx + len(w)

    if best_pos >= 0:
        start = max(0, best_pos - window)
        end = min(len(text), best_pos + window)
    else:
        start = max(0, text.find(words[0]))
        end = min(len(text), start + 240)

    snippet = text[start:end].replace('\n', ' ').strip()
    return snippet


def _rerank(query: str, documents: List[str], top_n: int = 10) -> Optional[List[int]]:
    """对候选文档列表重排序，返回按相关性降序排列的原始索引列表。失败时返回 None。"""
    if len(documents) <= top_n:
        return None
    try:
        import requests
        QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY")
        resp = requests.post(
            "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
            headers={
                "Authorization": f"Bearer {QWEN_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "qwen3-rerank",
                "input": {
                    "query": query,
                    "documents": documents,
                },
                "parameters": {
                    "top_n": min(top_n, len(documents)),
                },
            },
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("output", {}).get("results", [])
            if results:
                return [r["index"] for r in results]
    except Exception as e:
        print(f"  [Reranker] 调用失败: {e}")
    return None


def _get_doc_key(item: dict) -> str:
    """从检索结果中提取文档标识 key，用于 RRF 融合。

    直接返回完整 doc_id（含 chunk 序号），不做去重归并。
    同一产品的不同切片语义不同（如施工保 Q1-Q4 vs Q7-Q8），
    用 product 做 key 会把关键切片遮蔽掉。
    """
    return item.get("id", "")


def _rrf_fusion(kw_items: list, vec_items: list, k: int = 60) -> list:
    """RRF（倒数排名融合）两路检索结果，返回按融合分降序排列的 (doc_key, score) 列表。"""
    scores: Dict[str, float] = {}
    for rank, item in enumerate(kw_items):
        key = _get_doc_key(item)
        scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
    for rank, item in enumerate(vec_items):
        key = _get_doc_key(item)
        scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ====== 公开工具函数 ======

def hybrid_search(query: str, top_k: int = 10) -> str:
    """混合检索：同时执行关键词匹配和语义搜索，自动融合排序。

    query: 搜索内容（自然语言描述即可）
    top_k: 返回结果数，默认10
    """
    # 关键词路：从原始文档搜索
    kw_docs = _keyword_search_docs(query, top_k=max(top_k, 15))

    # 向量路：从向量库搜索
    vec_docs = []
    if _vector_store is not None:
        vec_raw = _vector_store.search(query, top_k=max(top_k, 15), collection=None)
        vec_docs = vec_raw

    # RRF 融合
    merged = _rrf_fusion(kw_docs, vec_docs, k=60)

    # 取 top_k 结果
    top_keys = [key for key, _ in merged[:top_k]]

    # 构建输出
    lines = [f"\n===== 混合检索「{query}」({len(top_keys)}条结果) ====="]
    for key in top_keys:
        kw_match = [d for d in kw_docs if _get_doc_key(d) == key]
        vec_match = [d for d in vec_docs if _get_doc_key(d) == key] if vec_docs else []
        tags = []
        if kw_match:
            tags.append("关键词")
        if vec_match:
            tags.append("向量")
        tag_str = "+".join(tags)

        if kw_match:
            doc = kw_match[0]
            snippet = doc.get("document", "")
            product = doc.get("product", key)
            source_file = doc.get("source_file", "")
        elif vec_match:
            doc = vec_match[0]
            snippet = doc.get("document", "")
            product = doc.get("product", key)
            source_file = doc.get("source_file", "")
        else:
            continue

        lines.append(f"\n【{product}】({tag_str})")
        lines.append(f"  来源: {source_file}")
        lines.append(f"  片段: {snippet[:300]}...")

    return "\n".join(lines)


def _find_chunk_index(text: str, snippet: str, chunks: list) -> int:
    """根据 snippet 内容在 chunks 中找到对应的 chunk 序号。"""
    if not chunks or not snippet:
        return 0
    # 用 snippet 的前 30 个非空白字符做定位
    probe = re.sub(r"\s+", "", snippet)[:30]
    if not probe:
        return 0
    for i, chunk in enumerate(chunks):
        if probe in re.sub(r"\s+", "", chunk):
            return i
    return 0


def _keyword_search_docs(query: str, top_k: int = 15) -> list:
    """关键词路：从原始文档搜索保险条款。
    返回格式与向量结果统一：[{id, collection, document, product, source_file}]。
    id 格式与向量库一致：insurance:{product}:chunk:{N}，确保 RRF 融合时能正确对应。"""
    results = []

    for product, meta in _docs_metadata.items():
        filepath = meta["filepath"]
        ext = meta["file_type"]

        # 读取文本
        if ext == '.pdf':
            from kb_build_index import extract_text_from_pdf
            text = extract_text_from_pdf(filepath)
        else:
            from kb_build_index import extract_text_from_txt
            text = extract_text_from_txt(filepath)

        if not text or len(text.strip()) < 50:
            continue

        # 匹配
        if not _match_all_in(query, text) and not _match_all_in(query, product):
            continue

        snippet = _extract_snippet(text, query)

        # 计算 snippet 属于哪个 chunk（用于生成与向量库一致的 id）
        from kb_build_index import chunk_paragraph
        chunks = chunk_paragraph(text)
        chunk_idx = _find_chunk_index(text, snippet, chunks)

        results.append({
            "id": f"insurance:{product}:chunk:{chunk_idx}",
            "collection": "kb_insurance_bm25",
            "document": snippet,
            "product": product,
            "source_file": meta["source_file"],
        })

    # Reranker 重排序
    if len(results) > top_k:
        rerank_docs = [f"【{r['product']}】{r['document']}" for r in results]
        reranked = _rerank(query, rerank_docs, top_n=top_k)
        if reranked:
            results = [results[i] for i in reranked]

    return results[:top_k]


def search_by_product(product_name: str, query: str = "", top_k: int = 5) -> str:
    """按产品名称筛选条款内容。

    product_name: 产品名称（如 "雇主责任险"）
    query: 可选，在产品内进一步搜索关键词
    top_k: 返回结果数
    """
    # 模糊匹配产品名
    matched_product = None
    for p in _docs_metadata:
        if _normalize_for_match(product_name) in _normalize_for_match(p) or _normalize_for_match(p) in _normalize_for_match(product_name):
            matched_product = p
            break

    if not matched_product:
        available = "\n".join(f"- {p}" for p in _docs_metadata.keys())
        return f"未找到产品「{product_name}」。可用产品列表：\n{available}"

    meta = _docs_metadata[matched_product]
    filepath = meta["filepath"]
    ext = meta["file_type"]

    if ext == '.pdf':
        from kb_build_index import extract_text_from_pdf
        text = extract_text_from_pdf(filepath)
    else:
        from kb_build_index import extract_text_from_txt
        text = extract_text_from_txt(filepath)

    if not text:
        return f"产品「{matched_product}」文档为空或解析失败。"

    if query:
        # 在产品内搜索关键词
        if not _match_all_in(query, text):
            return f"在产品「{matched_product}」中未找到与「{query}」相关的内容。"
        snippet = _extract_snippet(text, query)
        return f"\n【{matched_product}】（{meta['source_file']}）\n匹配片段: {snippet}..."
    else:
        # 返回产品概览（前 2000 字）
        preview = text[:2000].replace('\n', ' ').strip()
        return f"\n【{matched_product}】（{meta['source_file']}）\n{preview}..."


def get_product_list() -> str:
    """获取所有可用保险产品列表。"""
    if not _docs_metadata:
        return "当前没有已加载的保险产品文档。"

    lines = ["\n===== 可用保险产品列表 ====="]
    for product, meta in sorted(_docs_metadata.items()):
        lines.append(f"- {product}（{meta['source_file']}）")
    return "\n".join(lines)

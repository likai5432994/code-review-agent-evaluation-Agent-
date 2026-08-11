#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
子 Agent 定义 - 5 个角色分工

- retriever: 条款检索 Agent（手动调 RAG 工具 + LLM 整理）
- comparator: 条款对比 Agent（手动调 RAG 工具 + LLM 整理）
- risk_analyzer: 风险分析 Agent（纯 LLM 调用）
- compliance: 合规检查 Agent（纯 LLM 调用）
- critic: 质疑者 Agent（纯 LLM 调用）
"""

import os
import json
from typing import Dict, List, Optional
from dataclasses import dataclass

from dotenv import load_dotenv
load_dotenv()

# ====== LLM 配置 ======
QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")


@dataclass
class AgentResult:
    """子 Agent 执行结果"""
    agent_name: str
    task_id: str
    status: str          # done / failed
    text: str            # 产出文本
    error: str = ""      # 错误信息（failed 时）


def create_llm_client(model: str, temperature: float = 0.2, max_tokens: int = 4096):
    """创建 LLM 客户端（OpenAI 兼容模式）"""
    from openai import OpenAI

    if "deepseek" in model.lower():
        client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
        )
    else:
        client = OpenAI(
            api_key=QWEN_API_KEY,
            base_url=QWEN_BASE_URL,
        )
    return client, model, temperature, max_tokens


# ====== 系统 Prompt 加载 ======

def load_prompt(name: str) -> str:
    """从 prompts/ 目录加载系统 Prompt"""
    prompt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
    path = os.path.join(prompt_dir, f"{name}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Prompt 文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _call_llm(client, model: str, system_prompt: str, user_prompt: str,
              temperature: float = 0.2, max_tokens: int = 4096, timeout: int = 60) -> str:
    """调用 LLM 并返回文本结果。单次调用超过 timeout 秒自动中止。"""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
    )
    return response.choices[0].message.content or ""


def _format_upstream(upstream_results: dict) -> str:
    """格式化上游产出"""
    if not upstream_results:
        return "无"
    return "\n\n".join(
        f"[{task_id}]\n{result}" for task_id, result in upstream_results.items()
    )


# ====== 子 Agent 1：条款检索 Agent（手动调 RAG 工具 + LLM 整理）======

def run_retriever(task_input: dict) -> AgentResult:
    """条款检索 Agent：先调 RAG 工具检索条款原文，再用 LLM 整理结果。

    流程：goal → 提取搜索词 → hybrid_search → LLM 整理
    """
    from rag_tools import hybrid_search, search_by_product, get_product_list

    system_prompt = load_prompt("agent_system_retriever")
    goal = task_input.get("goal", "")
    context = task_input.get("context", "")

    try:
        # 第一步：用 LLM 从 goal/context 中提取搜索查询词
        client, model, temp, max_tok = create_llm_client("qwen-plus", 0.1, 512)
        query_prompt = f"""请从以下任务目标中提取 1-3 个用于检索保险条款的关键词或短语，用空格分隔，只输出关键词，不要其他内容。

任务目标: {goal}
上下文: {context}

关键词:"""
        search_query = _call_llm(client, model, "你是一个关键词提取助手。", query_prompt, temp, max_tok).strip()

        # 第二步：调用 RAG 检索
        search_result = hybrid_search(search_query, top_k=5)

        # 第三步：用 LLM 整理检索结果
        user_prompt = f"""任务目标: {goal}
上下文: {context}

检索关键词: {search_query}

检索结果:
{search_result}

请整理以上检索结果，返回：
1. 检索到的条款原文（每条标注来源产品和文件）
2. 检索过程说明（用了哪些查询词）
3. 信息缺口（如果某些内容没找到）"""

        result_text = _call_llm(client, model, system_prompt, user_prompt, 0.2, 4096)

        return AgentResult(
            agent_name="retriever",
            task_id=task_input.get("task_id", ""),
            status="done",
            text=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="retriever",
            task_id=task_input.get("task_id", ""),
            status="failed",
            text="",
            error=str(e),
        )


# ====== 子 Agent 2：条款对比 Agent（手动调 RAG 工具 + LLM 整理）======

def run_comparator(task_input: dict) -> AgentResult:
    """条款对比 Agent：先检索多个产品条款，再用 LLM 对比差异。

    流程：goal → 提取产品名和对比维度 → 分别检索 → LLM 对比
    """
    from rag_tools import hybrid_search, search_by_product, get_product_list

    system_prompt = load_prompt("agent_system_comparator")
    goal = task_input.get("goal", "")
    context = task_input.get("context", "")
    upstream_results = task_input.get("upstream_results", {})
    upstream_text = _format_upstream(upstream_results)

    try:
        # 第一步：用 LLM 从 goal/context 中提取对比维度和搜索词
        client, model, temp, max_tok = create_llm_client("qwen-plus", 0.1, 1024)
        query_prompt = f"""请从以下任务中提取需要检索的关键词（用于检索保险条款），用空格分隔，只输出关键词，不要其他内容。

任务目标: {goal}
上下文: {context}
上游产出:
{upstream_text}

关键词:"""
        search_query = _call_llm(client, model, "你是一个关键词提取助手。", query_prompt, temp, max_tok).strip()

        # 第二步：调用 RAG 检索
        search_result = hybrid_search(search_query, top_k=8)

        # 第三步：用 LLM 对比整理
        user_prompt = f"""任务目标: {goal}
上下文: {context}

上游产出:
{upstream_text}

检索结果:
{search_result}

请对比相关产品的条款差异，返回：
1. 对比表格（维度、产品A、产品B、差异说明）
2. 关键差异总结
3. 条款引用来源"""

        result_text = _call_llm(client, model, system_prompt, user_prompt, 0.2, 4096)

        return AgentResult(
            agent_name="comparator",
            task_id=task_input.get("task_id", ""),
            status="done",
            text=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="comparator",
            task_id=task_input.get("task_id", ""),
            status="failed",
            text="",
            error=str(e),
        )


# ====== 子 Agent 3：风险分析 Agent（纯 LLM 调用）======

def run_risk_analyzer(task_input: dict) -> AgentResult:
    """风险分析 Agent：从条款中识别潜在风险点。

    纯 LLM 调用，不调用工具，基于上游产出分析。
    """
    system_prompt = load_prompt("agent_system_risk")
    goal = task_input.get("goal", "")
    context = task_input.get("context", "")
    upstream_text = _format_upstream(task_input.get("upstream_results", {}))

    client, model, temp, max_tok = create_llm_client("qwen-plus", 0.2, 4096)

    user_prompt = f"""任务目标: {goal}
上下文: {context}

上游产出:
{upstream_text}

请分析条款中的潜在风险点，返回：
1. 风险点列表（风险等级：高/中/低）
2. 每个风险点的条款依据
3. 针对每个风险点的建议
4. 总体风险评估"""

    try:
        result_text = _call_llm(client, model, system_prompt, user_prompt, temp, max_tok)
        return AgentResult(
            agent_name="risk_analyzer",
            task_id=task_input.get("task_id", ""),
            status="done",
            text=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="risk_analyzer",
            task_id=task_input.get("task_id", ""),
            status="failed",
            text="",
            error=str(e),
        )


# ====== 子 Agent 4：合规检查 Agent（纯 LLM 调用）======

def run_compliance(task_input: dict) -> AgentResult:
    """合规检查 Agent：检查条款是否符合监管要求。

    纯 LLM 调用，基于通用知识检查（无监管法规数据库）。
    """
    system_prompt = load_prompt("agent_system_compliance")
    goal = task_input.get("goal", "")
    context = task_input.get("context", "")
    upstream_text = _format_upstream(task_input.get("upstream_results", {}))

    client, model, temp, max_tok = create_llm_client("qwen-plus", 0.2, 4096)

    user_prompt = f"""任务目标: {goal}
上下文: {context}

上游产出:
{upstream_text}

请检查条款的合规性，返回：
1. 条款是否明确列明保险责任和免责条款
2. 免责条款是否有显著提示
3. 理赔流程是否清晰完整
4. 合规性备注（基于通用知识，未引用具体法条）"""

    try:
        result_text = _call_llm(client, model, system_prompt, user_prompt, temp, max_tok)
        return AgentResult(
            agent_name="compliance",
            task_id=task_input.get("task_id", ""),
            status="done",
            text=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="compliance",
            task_id=task_input.get("task_id", ""),
            status="failed",
            text="",
            error=str(e),
        )


# ====== 子 Agent 5：质疑者 Agent（纯 LLM 调用）======

def run_critic(task_input: dict) -> AgentResult:
    """质疑者 Agent：对其他 Agent 的结论进行批判性审查。

    纯 LLM 调用，使用 deepseek（强推理）。
    """
    system_prompt = load_prompt("agent_system_critic")
    goal = task_input.get("goal", "")
    context = task_input.get("context", "")
    upstream_text = _format_upstream(task_input.get("upstream_results", {}))

    client, model, temp, max_tok = create_llm_client("deepseek-chat", 0.3, 4096)

    user_prompt = f"""任务目标: {goal}
上下文: {context}

所有上游 Agent 产出:
{upstream_text}

请批判性审查以上产出，返回：
1. 条款引用准确性检查（摘录的原文是否真的存在？）
2. 过度推断检查（从条款 A 推断出结论 B 是否合理？）
3. 遗漏检查（是否遗漏了关键条款或维度？）
4. 质疑点列表（明确标注"确认无误"或"需要修正"）"""

    try:
        result_text = _call_llm(client, model, system_prompt, user_prompt, temp, max_tok)
        return AgentResult(
            agent_name="critic",
            task_id=task_input.get("task_id", ""),
            status="done",
            text=result_text,
        )
    except Exception as e:
        return AgentResult(
            agent_name="critic",
            task_id=task_input.get("task_id", ""),
            status="failed",
            text="",
            error=str(e),
        )


# ====== Agent 注册表 ======

AGENT_REGISTRY = {
    "retriever": run_retriever,
    "comparator": run_comparator,
    "risk_analyzer": run_risk_analyzer,
    "compliance": run_compliance,
    "critic": run_critic,
}


def dispatch_agent(agent_name: str, task_input: dict) -> AgentResult:
    """根据 Agent 名称分发执行"""
    if agent_name not in AGENT_REGISTRY:
        return AgentResult(
            agent_name=agent_name,
            task_id=task_input.get("task_id", ""),
            status="failed",
            text="",
            error=f"未知 Agent 类型: {agent_name}，可用: {list(AGENT_REGISTRY.keys())}",
        )
    return AGENT_REGISTRY[agent_name](task_input)

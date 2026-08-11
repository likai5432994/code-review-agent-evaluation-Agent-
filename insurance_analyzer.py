#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
保险条款智能分析助手 - 主 Agent TriggerFlow 编排

三阶段流程：
1. plan_board: 主 Agent 拆解用户问题，生成任务板
2. dispatch_tasks: 按 DAG 依赖逐张派发子 Agent
3. synthesize_report: 汇总所有产出，生成最终报告
"""

import asyncio
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from agently import Agently, TriggerFlow, TriggerFlowRuntimeData
from dotenv import load_dotenv

load_dotenv()

# ====== 配置 ======
PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIR = PROJECT_DIR / ".demo_runs" / "insurance"
RUN_DIR.mkdir(parents=True, exist_ok=True)

MAX_ATTEMPTS = 2
MIN_TASK_CARDS = 2
MAX_TASK_CARDS = 6
ALLOWED_AGENTS = {"retriever", "comparator", "risk_analyzer", "compliance", "critic"}
TASK_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


# ====== 数据结构 ======

@dataclass(frozen=True)
class TaskCard:
    task_id: str
    title: str
    assigned_agent: str
    goal: str
    context: str
    depends_on: tuple = ()
    status: str = "todo"
    result: str = ""
    attempts: int = 0

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["depends_on"] = list(self.depends_on)
        return payload


@dataclass(frozen=True)
class BoardDecision:
    action: str
    task_id: str = ""
    reason: str = ""


# ====== LLM 配置 ======

def configure_master_llm():
    """配置主 Agent LLM（deepseek-v4-pro，强规划）"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("需要 DEEPSEEK_API_KEY（放在 .env 或环境变量）")
    Agently.set_settings(
        "OpenAICompatible",
        {
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            "api_key": api_key,
            "model": os.getenv("DEEPSEEK_DEFAULT_MODEL", "deepseek-chat"),
            "model_type": "chat",
            "request_options": {"temperature": 0},
        },
    )


def configure_report_llm():
    """配置报告生成 LLM（qwen-plus，长文本生成）"""
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("需要 DASHSCOPE_API_KEY（放在 .env 或环境变量）")
    Agently.set_settings(
        "OpenAICompatible",
        {
            "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "api_key": api_key,
            "model": "qwen-plus",
            "model_type": "chat",
            "request_options": {"temperature": 0.2},
        },
    )


# ====== 任务板构建 ======

def create_board_request(user_question: str) -> Any:
    """让主 Agent 拆解用户问题，生成任务板"""
    task_schema = {
        "tasks": [
            {
                "task_id": (str, "稳定 id，小写英文、数字和下划线"),
                "title": (str, "任务标题"),
                "assigned_agent": (str, "只能使用 retriever、comparator、risk_analyzer、compliance、critic 之一"),
                "goal": (str, "这个子 Agent 要完成的局部目标，控制在 160 个中文字符以内"),
                "context": (str, "只写允许给这个子任务看的公共背景，控制在 320 个中文字符以内"),
                "depends_on": [(str, "上游 task_id；没有依赖时返回空列表")],
            }
        ]
    }

    system_prompt = load_prompt("agent_system_master")

    return (
        Agently.create_agent()
        .info({"用户问题": user_question})
        .input(
            f"{system_prompt}\n\n"
            f"用户问题: {user_question}\n\n"
            f"请作为主 Agent，拆解一个可执行任务板。"
            f"任务数量必须在 {MIN_TASK_CARDS}-{MAX_TASK_CARDS} 张之间。"
            f"每张卡都要有清晰局部目标、可交给一个子 Agent 独立推进。"
            f"请自行决定每张卡分配给哪个 Agent，并设计 depends_on。"
            f"依赖关系必须是 DAG，不能循环，不能引用不存在的 task_id，且至少有一张卡依赖上游结果。"
            f"task_id 请使用 lower_snake_case，例如 retrieve_duty、compare_coverage、risk_analysis。"
            f"不要把任务拆成实时查询或本地文件操作；需要外部核验的事实写入目标或上下文里的待核验口径。"
        )
        .output(task_schema)
    )


def validate_model_board(raw_board: object) -> List[TaskCard]:
    """校验任务板：DAG、Agent 类型、task_id 格式"""
    raw_items = raw_board.get("tasks", []) if isinstance(raw_board, dict) else []
    if not isinstance(raw_items, list):
        raise ValueError("主 Agent 必须返回 tasks 列表")
    if not (MIN_TASK_CARDS <= len(raw_items) <= MAX_TASK_CARDS):
        raise ValueError(f"任务数量必须在 {MIN_TASK_CARDS}-{MAX_TASK_CARDS} 张之间，实际为 {len(raw_items)}")

    cards: List[TaskCard] = []
    seen_ids: set = set()
    for index, item in enumerate(raw_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"tasks[{index}] 必须是 dict")
        task_label = f"tasks[{index}]"
        task_id = _require_text(item, "task_id", task_label)
        if not TASK_ID_PATTERN.match(task_id):
            raise ValueError(f"{task_label}.task_id 必须是 lower_snake_case，实际为 {task_id!r}")
        if task_id in seen_ids:
            raise ValueError(f"重复 task_id:{task_id}")
        seen_ids.add(task_id)

        assigned_agent = _require_text(item, "assigned_agent", task_label)
        if assigned_agent not in ALLOWED_AGENTS:
            raise ValueError(f"{task_id}.assigned_agent 只能是 {sorted(ALLOWED_AGENTS)}，实际为 {assigned_agent}")

        depends_on = _normalize_depends_on(item, task_label)
        cards.append(
            TaskCard(
                task_id=task_id,
                title=_compact_text(_require_text(item, "title", task_label), limit=120),
                assigned_agent=assigned_agent,
                goal=_compact_text(_require_text(item, "goal", task_label), limit=360),
                context=_compact_text(_require_text(item, "context", task_label), limit=900),
                depends_on=depends_on,
            )
        )

    known_ids = {card.task_id for card in cards}
    if not any(card.depends_on for card in cards):
        raise ValueError("任务板至少需要一条依赖边，否则无法体现多 Agent 协作")
    for card in cards:
        for dep in card.depends_on:
            if dep == card.task_id:
                raise ValueError(f"{card.task_id} 不能依赖自己")
            if dep not in known_ids:
                raise ValueError(f"{card.task_id} 依赖不存在的任务:{dep}")
    _ensure_board_is_dag(cards)
    return cards


def _require_text(item: dict, key: str, task_label: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{task_label}.{key} 必须是非空字符串")
    return value.strip()


def _normalize_depends_on(item: dict, task_label: str) -> tuple:
    raw_deps = item.get("depends_on", [])
    if raw_deps is None:
        return ()
    if not isinstance(raw_deps, list):
        raise ValueError(f"{task_label}.depends_on 必须是列表")
    return tuple(str(dep).strip() for dep in raw_deps if str(dep).strip())


def _compact_text(text: str, limit: int = 1600) -> str:
    normalized = "\n".join(line.rstrip() for line in text.strip().splitlines() if line.strip())
    if len(normalized) <= limit:
        return normalized
    return normalized[:limit] + "\n...(已由主 Agent 截断)"


def _ensure_board_is_dag(cards: List[TaskCard]) -> None:
    by_id = {card.task_id: card for card in cards}
    resolved: set = set()
    pending = set(by_id)
    while pending:
        ready = [
            task_id
            for task_id in pending
            if all(dep in resolved for dep in by_id[task_id].depends_on)
        ]
        if not ready:
            raise ValueError("任务板依赖存在循环，或某些任务永远无法进入 ready 状态")
        for task_id in ready:
            resolved.add(task_id)
            pending.remove(task_id)


async def build_task_board(user_question: str) -> tuple:
    """构建任务板"""
    configure_master_llm()
    request = create_board_request(user_question)
    raw_board = await request.async_start()
    return validate_model_board(raw_board), raw_board


# ====== 任务调度 ======

def decide_board_action(cards: List[TaskCard]) -> BoardDecision:
    """决定下一步动作"""
    failed = [card.task_id for card in cards if card.status == "failed"]
    if failed:
        return BoardDecision("blocked", reason=f"存在失败任务:{', '.join(failed)}")

    done_ids = {card.task_id for card in cards if card.status == "done"}
    ready = [
        card
        for card in cards
        if card.status == "todo" and set(card.depends_on) <= done_ids
    ]
    if ready:
        target = ready[0]
        action = "retry" if target.attempts > 0 else "dispatch"
        return BoardDecision(action, task_id=target.task_id, reason="依赖已满足")

    unfinished = [card.task_id for card in cards if card.status != "done"]
    if not unfinished:
        return BoardDecision("finish", reason="所有任务已完成")
    return BoardDecision("blocked", reason=f"等待依赖或运行中任务:{', '.join(unfinished)}")


def update_card(cards: List[TaskCard], updated: TaskCard) -> List[TaskCard]:
    return [updated if card.task_id == updated.task_id else card for card in cards]


def done_cards(cards: List[TaskCard]) -> Dict[str, TaskCard]:
    return {card.task_id: card for card in cards if card.status == "done"}


def mark_retry_or_failed(card: TaskCard, error: BaseException) -> TaskCard:
    error_text = _compact_text(str(error), limit=800)
    if card.attempts < MAX_ATTEMPTS:
        return replace(card, status="todo", result=f"上次尝试失败，等待重试:{error_text}")
    return replace(card, status="failed", result=f"已达到最大尝试次数:{error_text}")


def build_worker_input(card: TaskCard, upstream_cards: Dict[str, TaskCard]) -> dict:
    """构建子 Agent 输入"""
    missing = [task_id for task_id in card.depends_on if task_id not in upstream_cards]
    if missing:
        raise RuntimeError(f"{card.task_id} 缺少上游结果:{', '.join(missing)}")

    return {
        "task_id": card.task_id,
        "title": card.title,
        "assigned_agent": card.assigned_agent,
        "goal": card.goal,
        "context": card.context,
        "upstream_results": {
            task_id: _compact_text(upstream_cards[task_id].result, limit=2400)
            for task_id in card.depends_on
        },
    }


# ====== TriggerFlow 编排 ======

master_flow = TriggerFlow(name="insurance-analyzer")


def read_board_state(data: TriggerFlowRuntimeData) -> List[TaskCard]:
    raw = data.get_state("board", {})
    if not isinstance(raw, dict):
        return []
    raw_cards = raw.get("cards", {})
    order = raw.get("order", [])
    if not isinstance(raw_cards, dict):
        return []
    if not isinstance(order, list):
        order = list(raw_cards.keys())

    cards = []
    for task_id in order:
        raw_card = raw_cards.get(str(task_id))
        if isinstance(raw_card, dict):
            cards.append(TaskCard(
                task_id=str(raw_card["task_id"]),
                title=str(raw_card["title"]),
                assigned_agent=str(raw_card["assigned_agent"]),
                goal=str(raw_card["goal"]),
                context=str(raw_card["context"]),
                depends_on=tuple(str(d) for d in raw_card.get("depends_on", [])),
                status=str(raw_card.get("status", "todo")),
                result=str(raw_card.get("result", "")),
                attempts=raw_card.get("attempts", 0) if isinstance(raw_card.get("attempts"), int) else 0,
            ))
    return cards


async def write_board_state(data: TriggerFlowRuntimeData, cards: List[TaskCard]) -> None:
    await data.async_set_state("board", {
        "order": [card.task_id for card in cards],
        "cards": {card.task_id: card.to_dict() for card in cards},
    }, emit=False)


async def append_state_item(data: TriggerFlowRuntimeData, key: str, item: dict) -> None:
    values = data.get_state(key, []) or []
    if not isinstance(values, list):
        values = []
    values.append(item)
    await data.async_set_state(key, values, emit=False)


@master_flow.chunk("plan_board")
async def plan_board(data: TriggerFlowRuntimeData) -> str:
    """主 Agent 建板：拆解用户问题，生成任务板"""
    user_question = str(data.input)
    cards, raw_board = await build_task_board(user_question)

    await data.async_set_state("user_question", user_question, emit=False)
    await data.async_set_state("raw_board", raw_board, emit=False)
    await data.async_set_state("worker_inputs", [], emit=False)
    await data.async_set_state("worker_results", [], emit=False)
    await write_board_state(data, cards)
    await data.async_put_into_stream({"event": "board_created", "task_count": len(cards)})
    return "board_created"


@master_flow.chunk("dispatch_tasks")
async def dispatch_tasks(data: TriggerFlowRuntimeData) -> str:
    """主 Agent 调度：按 DAG 依赖并行派发子 Agent"""
    cards = read_board_state(data)

    while True:
        failed = [card.task_id for card in cards if card.status == "failed"]
        if failed:
            raise RuntimeError(f"主 Agent 阻塞:存在失败任务:{', '.join(failed)}")

        done_ids = {card.task_id for card in cards if card.status == "done"}
        ready = [
            card
            for card in cards
            if card.status == "todo" and set(card.depends_on) <= done_ids
        ]

        if not ready:
            unfinished = [card.task_id for card in cards if card.status != "done"]
            if not unfinished:
                break
            raise RuntimeError(f"主 Agent 阻塞:等待依赖或运行中任务:{', '.join(unfinished)}")

        # 标记本轮所有 ready 任务为 running
        running_cards = []
        for target in ready:
            running = replace(target, status="running", attempts=target.attempts + 1)
            running_cards.append(running)
            cards = update_card(cards, running)
            await data.async_put_into_stream({
                "event": "task_started",
                "action": "retry" if target.attempts > 0 else "dispatch",
                "task_id": running.task_id,
                "agent": running.assigned_agent,
                "attempts": running.attempts,
            })
        await write_board_state(data, cards)

        # 并行执行本轮所有 ready 任务
        from worker_agents import dispatch_agent

        async def _run_one(card: TaskCard):
            worker_input = build_worker_input(card, done_cards(cards))
            try:
                result = await asyncio.to_thread(dispatch_agent, card.assigned_agent, worker_input)
                return card, result, None
            except Exception as error:
                return card, None, error

        results = await asyncio.gather(*[_run_one(card) for card in running_cards])

        # 统一处理本轮结果
        for running, result, error in results:
            if error is not None:
                retried = mark_retry_or_failed(running, error)
                cards = update_card(cards, retried)
                await data.async_put_into_stream({
                    "event": "task_retry" if retried.status == "todo" else "task_failed",
                    "task_id": retried.task_id,
                    "attempts": retried.attempts,
                    "reason": retried.result,
                })
            elif result.status == "done":
                finished = replace(running, status="done", result=result.text)
                cards = update_card(cards, finished)
                await append_state_item(data, "worker_results", {
                    "task_id": result.task_id,
                    "agent_name": result.agent_name,
                    "status": result.status,
                    "text": result.text,
                })
                await data.async_put_into_stream({
                    "event": "task_done",
                    "task_id": finished.task_id,
                    "agent": finished.assigned_agent,
                })
            else:
                retried = mark_retry_or_failed(running, RuntimeError(result.error))
                cards = update_card(cards, retried)
                await data.async_put_into_stream({
                    "event": "task_retry" if retried.status == "todo" else "task_failed",
                    "task_id": retried.task_id,
                    "attempts": retried.attempts,
                    "reason": retried.result,
                })

        await write_board_state(data, cards)

    await data.async_put_into_stream({"event": "dispatch_done"})
    return "dispatch_done"


@master_flow.chunk("synthesize_report")
async def synthesize_report(data: TriggerFlowRuntimeData) -> dict:
    """主 Agent 收尾：汇总所有产出，生成最终报告"""
    cards = read_board_state(data)
    user_question = data.get_state("user_question", "")

    configure_report_llm()

    # 构建报告 Prompt
    system_prompt = load_prompt("agent_system_report")

    # 汇总所有 Agent 产出
    agent_outputs = []
    for card in cards:
        if card.status == "done":
            agent_outputs.append(f"【{card.assigned_agent}】{card.title}\n{card.result}")

    all_outputs = "\n\n".join(agent_outputs) if agent_outputs else "无产出"

    report_schema = {
        "executive_summary": (str, "200字以内的执行摘要"),
        "question": (str, "用户原始问题"),
        "retrieved_clauses": [
            {
                "product": (str, "产品名"),
                "source": (str, "来源文件"),
                "section": (str, "条款编号"),
                "text": (str, "条款原文（精确引用）")
            }
        ],
        "comparison_table": [
            {
                "dimension": (str, "对比维度"),
                "product_a": (str, "产品A的值"),
                "product_b": (str, "产品B的值"),
                "difference": (str, "差异说明")
            }
        ],
        "risk_points": [
            {
                "level": (str, "高/中/低"),
                "description": (str, "风险描述"),
                "clause_basis": (str, "条款依据"),
                "suggestion": (str, "建议")
            }
        ],
        "compliance_notes": [(str, "合规性备注")],
        "critic_findings": [(str, "质疑者发现的问题")],
        "conclusion": (str, "综合结论")
    }

    result = await (
        Agently.create_agent()
        .info({
            "用户问题": user_question,
            "任务板结果": [card.to_dict() for card in cards],
            "Agent 产出汇总": all_outputs,
        })
        .input(
            f"{system_prompt}\n\n"
            f"用户问题: {user_question}\n\n"
            f"各 Agent 产出:\n{all_outputs}\n\n"
            f"请综合以上产出，生成一份结构化的保险条款分析报告。"
            f"报告必须包含：执行摘要、条款引用、对比表格、风险提示、合规备注、质疑者发现、综合结论。"
            f"条款引用必须精确标注来源产品和文件，不能编造。"
        )
        .output(report_schema)
        .async_start()
    )

    if not isinstance(result, dict):
        raise RuntimeError("final_report 必须是 dict")

    await data.async_set_state("final_report", result, emit=False)
    await data.async_put_into_stream({"event": "final_report_ready"})
    return result


# TriggerFlow 编排
master_flow.to(plan_board)
master_flow.when(plan_board).to(dispatch_tasks)
master_flow.when(dispatch_tasks).to(synthesize_report)


# ====== 辅助函数 ======

def load_prompt(name: str) -> str:
    """从 prompts/ 目录加载系统 Prompt"""
    prompt_dir = PROJECT_DIR / "prompts"
    path = prompt_dir / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt 文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def render_report(report: dict) -> str:
    """渲染 Markdown 格式报告"""
    def string_list(key: str) -> list:
        value = report.get(key, [])
        if isinstance(value, list):
            return [str(item) for item in value]
        return [str(value)] if value else []

    lines = [
        "=" * 60,
        "保险条款智能分析报告",
        "=" * 60,
        f"\n【问题】{report.get('question', '')}",
        f"\n【执行摘要】\n{report.get('executive_summary', '')}",
    ]

    # 条款引用
    clauses = report.get("retrieved_clauses", [])
    if clauses:
        lines.append("\n【条款引用】")
        for clause in clauses:
            lines.append(f"- [{clause.get('product', '')}] {clause.get('section', '')}")
            lines.append(f"  {clause.get('text', '')[:200]}...")

    # 对比表格
    comparisons = report.get("comparison_table", [])
    if comparisons:
        lines.append("\n【对比分析】")
        for comp in comparisons:
            lines.append(f"| {comp.get('dimension', '')} | {comp.get('product_a', '')} | {comp.get('product_b', '')} | {comp.get('difference', '')} |")

    # 风险提示
    risks = report.get("risk_points", [])
    if risks:
        lines.append("\n【风险提示】")
        for risk in risks:
            level = risk.get("level", "未知")
            lines.append(f"- [{level}] {risk.get('description', '')}")
            lines.append(f"  依据: {risk.get('clause_basis', '')}")
            lines.append(f"  建议: {risk.get('suggestion', '')}")

    # 合规备注
    compliance = string_list("compliance_notes")
    if compliance:
        lines.append("\n【合规备注】")
        for note in compliance:
            lines.append(f"- {note}")

    # 质疑者发现
    critic = string_list("critic_findings")
    if critic:
        lines.append("\n【质疑者发现】")
        for finding in critic:
            lines.append(f"- {finding}")

    # 结论
    lines.append(f"\n【综合结论】\n{report.get('conclusion', '')}")
    lines.append("\n" + "=" * 60)

    return "\n".join(lines)


def save_run_result(question: str, cards: List[TaskCard], report: dict, stream_events: list):
    """保存运行结果"""
    result = {
        "question": question,
        "tasks": [card.to_dict() for card in cards],
        "final_report": report,
        "stream_events": stream_events,
    }
    path = RUN_DIR / "latest_result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已保存: {path}")


# ====== 主入口 ======

async def run_analysis(user_question: str) -> dict:
    """运行完整分析流程"""
    execution = master_flow.create_execution(auto_close=False)
    start_task = asyncio.create_task(execution.async_start(user_question))

    while execution.result.get_meta().get("status") == "created":
        if start_task.done():
            await start_task
            break
        await asyncio.sleep(0.05)

    async def close_after_start():
        await start_task
        return await execution.async_close()

    close_task = asyncio.create_task(close_after_start())
    stream_events = []
    async for event in execution.get_async_runtime_stream(timeout=None):
        stream_events.append(event)
        if isinstance(event, dict):
            if event.get("event") == "task_started":
                print(f"\n[启动] {event.get('task_id')} ({event.get('agent')})")
            elif event.get("event") == "task_done":
                print(f"[完成] {event.get('task_id')}")
            elif event.get("event") == "task_failed":
                print(f"[失败] {event.get('task_id')}: {event.get('reason', '')[:100]}")
            elif event.get("event") == "board_created":
                print(f"\n[任务板] 已创建 {event.get('task_count')} 张任务卡")
            elif event.get("event") == "final_report_ready":
                print("\n[报告] 已生成")

    state = await close_task
    if state is None:
        raise RuntimeError("TriggerFlow 没有返回 close snapshot")

    cards = read_board_state_from_state(state)
    report = state.get("final_report", {})

    # 打印任务板
    print("\n--- 任务板 ---")
    for card in cards:
        deps = ",".join(card.depends_on) if card.depends_on else "-"
        print(f"{card.task_id:20} | {card.status:7} | {card.assigned_agent:15} | deps: {deps}")

    # 打印报告
    print("\n--- 分析报告 ---")
    print(render_report(report))

    save_run_result(user_question, cards, report, stream_events)
    return report


def read_board_state_from_state(state: dict) -> List[TaskCard]:
    """从 close snapshot 读取任务板"""
    board = state.get("board", {})
    if not isinstance(board, dict):
        return []
    raw_cards = board.get("cards", {})
    order = board.get("order", [])
    if not isinstance(raw_cards, dict):
        return []

    cards = []
    for task_id in order:
        raw_card = raw_cards.get(str(task_id))
        if isinstance(raw_card, dict):
            cards.append(TaskCard(
                task_id=str(raw_card["task_id"]),
                title=str(raw_card["title"]),
                assigned_agent=str(raw_card["assigned_agent"]),
                goal=str(raw_card["goal"]),
                context=str(raw_card["context"]),
                depends_on=tuple(str(d) for d in raw_card.get("depends_on", [])),
                status=str(raw_card.get("status", "todo")),
                result=str(raw_card.get("result", "")),
                attempts=raw_card.get("attempts", 0) if isinstance(raw_card.get("attempts"), int) else 0,
            ))
    return cards


def main():
    """终端交互入口"""
    print("=" * 60)
    print("保险条款智能分析助手")
    print("=" * 60)
    print("输入 'quit' 或 'exit' 退出\n")

    while True:
        try:
            question = input("请输入您的问题: ").strip()
            if not question:
                continue
            if question.lower() in ("quit", "exit"):
                print("再见！")
                break

            print(f"\n正在分析: {question}")
            print("-" * 60)

            report = asyncio.run(run_analysis(question))

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"\n分析出错: {e}")
            print("请重试或输入新的问题\n")


if __name__ == "__main__":
    main()

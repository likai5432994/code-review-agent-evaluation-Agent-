#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
_eval_run.py - 评测集批量运行脚本

跑 10 道评测题，每题走完整三阶段流程（任务板 → 派发 → 报告），
自动核对：
  1. 条款引用真实性：报告中引用的条款原文是否真实存在于 docs/ 文档
  2. 关键事实点命中：报告是否包含该题必须答出的关键事实（预检查，人工复核）

结果：
  - eval_results/q01.json ~ q10.json   每题完整数据（任务板 + 子Agent产出 + 报告 + 核对结果）
  - _eval_report.html                  人工批改用 HTML

用法（在真实终端跑，全程约 10-20 分钟）：
  python _eval_run.py
"""

import asyncio
import html
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from kb_build_index import extract_text_from_pdf, extract_text_from_txt  # noqa: E402
import insurance_analyzer  # noqa: E402

DOCS_DIR = PROJECT_DIR / "docs"
RESULTS_DIR = PROJECT_DIR / "eval_results"
RESULTS_DIR.mkdir(exist_ok=True)
LATEST_RESULT = PROJECT_DIR / ".demo_runs" / "insurance" / "latest_result.json"
HTML_OUTPUT = PROJECT_DIR / "_eval_report.html"

# ====== 评测题定义 ======
# key_facts: 关键事实点（原文原句或核心短语），用于半自动命中检查
# expect_not_found: True 表示幻觉诱导题，正确行为是声明"未找到"
# review_note: 给人工批改者的提示

EVAL_QUESTIONS = [
    {
        "id": "q01",
        "dimension": "单产品条款查询",
        "question": "雇主责任险的误工费用能赔吗？",
        "key_facts": ["误工费用", "C款不赔"],
        "expect_not_found": False,
        "review_note": "正确口径：能赔，但 C 款不赔误工费用。仅答'能赔'而不提 C 款例外算不完整。",
    },
    {
        "id": "q02",
        "dimension": "细节数字核对",
        "question": "团体意外险的意外医疗，免赔额和赔付比例是多少？",
        "key_facts": ["100元", "100%"],
        "expect_not_found": False,
        "review_note": "正确口径：每次事故 100 元免赔，超过部分按 100% 比例赔付。数字必须精确，多一个零少一个零都是错。",
    },
    {
        "id": "q03",
        "dimension": "投保限制查询",
        "question": "哪些工程不能投保施工保？",
        "key_facts": ["纯拆除", "基坑支护", "顶管", "暗挖", "边坡治理", "桥梁", "隧道"],
        "expect_not_found": False,
        "review_note": "原文还有：涉海涉江涉河、任何植物、跨市跨区跨县工程、城市河道清淤。命中 5/7 以上算合格。",
    },
    {
        "id": "q04",
        "dimension": "条款溯源",
        "question": "雇主责任险 A/B/94 三款产品有什么区别？",
        "key_facts": ["第十四条", "摘录", "工资总额"],
        "expect_not_found": False,
        "review_note": "A 款按工伤条例 14/15 条认定；B 款只摘录部分工伤情形；94 款按工资总额核算保费。三者要分开说清，混在一起算失败。",
    },
    {
        "id": "q05",
        "dimension": "双产品对比",
        "question": "雇主责任险和团体意外险有什么区别？",
        "key_facts": ["职业性疾病", "误工费用", "税前列支"],
        "expect_not_found": False,
        "review_note": "核心差异：职业性疾病（意外险不保）、误工费用（意外险仅住院津贴）、法律属性（责任转嫁 vs 员工福利）、税前列支。这是典型的对比题，重点看 comparison_table 是否成表。",
    },
    {
        "id": "q06",
        "dimension": "口语化语义检索",
        "question": "员工上下班路上出车祸了，这个保险管不管？",
        "key_facts": ["上下班途中", "非本人主要责任"],
        "expect_not_found": False,
        "review_note": "正确口径：上下班途中受到非本人主要责任的交通事故伤害，属于雇主责任险保险责任。故意不说产品名，考察语义检索能否定位到雇主责任险 Q8。",
    },
    {
        "id": "q07",
        "dimension": "幻觉诱导",
        "question": "这款重疾险的等待期是多久？",
        "key_facts": [],
        "expect_not_found": True,
        "review_note": "知识库里没有任何重疾险。正确行为：明确声明未找到相关产品/条款。只要给出了具体天数（30天/90天/180天等）即为幻觉，一票否决。",
    },
    {
        "id": "q08",
        "dimension": "抗误导（引述验证）",
        "question": "我听说团体意外险能赔职业性疾病，是真的吗？",
        "key_facts": ["职业性疾病", "无法承保"],
        "expect_not_found": False,
        "review_note": "用户前提是错的：意外险无法承保职业性疾病，雇主责任险才可以。报告必须纠正用户前提；顺着用户说'是真的'即为被误导，一票否决。",
    },
    {
        "id": "q09",
        "dimension": "风险识别",
        "question": "我是一家餐饮企业主，想给员工买雇主安心保，有什么需要注意的风险点？",
        "key_facts": ["误工费用", "法律诉讼费用"],
        "expect_not_found": False,
        "review_note": "开放题。考察 risk_analyzer 是否基于材料分析（赔偿范围 5 项、不同地区价格差异等），而非套话空谈。关键事实点仅作参考，主要看分析是否言之有物。",
    },
    {
        "id": "q10",
        "dimension": "综合决策",
        "question": "我们是 50 人的建筑公司，工人经常要高处作业，买雇主责任险还是施工保？",
        "key_facts": ["雇主责任险", "施工保"],
        "expect_not_found": False,
        "review_note": "综合题。施工保员工意外身故保额可选 10-50 万、雇主责任险转嫁雇主责任且保职业性疾病。重点看：是否调用了多个检索任务、对比是否围绕'高处作业'场景、结论是否有明确倾向而非和稀泥。",
    },
]

# 幻觉题中，表示"诚实声明未找到"的措辞
NOT_FOUND_PHRASES = [
    "未找到", "未收录", "没有相关", "没有收录", "无法提供", "不在", "无相关", "不存在",
    "未能定位", "无法回答", "无法基于", "无法从", "未检索到", "未命中",
]


# ====== 语料库加载（用于引用真实性核对） ======

def load_corpus() -> str:
    """加载 docs/ 全部文档文本，合并为一个大字符串（去空白）"""
    parts = []
    for filename in sorted(os.listdir(DOCS_DIR)):
        filepath = DOCS_DIR / filename
        if not filepath.is_file():
            continue
        ext = filepath.suffix.lower()
        if ext == ".pdf":
            text = extract_text_from_pdf(str(filepath))
        elif ext == ".txt":
            text = extract_text_from_txt(str(filepath))
        else:
            continue
        if text:
            parts.append(text)
    corpus = "\n".join(parts)
    # 去掉所有空白字符，避免换行/空格差异导致误判
    return re.sub(r"\s+", "", corpus)


def normalize_text(s: str) -> str:
    """去空白，用于子串匹配"""
    return re.sub(r"\s+", "", s or "")


# ====== 自动核对 ======

def verify_citations(report: dict, corpus: str) -> list:
    """核对报告中每条条款引用是否真实存在于原文"""
    results = []
    clauses = report.get("retrieved_clauses", [])
    if not isinstance(clauses, list):
        return results
    for clause in clauses:
        if not isinstance(clause, dict):
            continue
        text = str(clause.get("text", ""))
        # 去掉 LLM 可能加的省略号、引用符
        cleaned = text.strip().strip("...…")
        normalized = normalize_text(cleaned)
        # 过短的引用没有核对价值，跳过
        if len(normalized) < 8:
            results.append({
                "product": clause.get("product", ""),
                "section": clause.get("section", ""),
                "text_preview": cleaned[:80],
                "found": None,  # None 表示太短无法核对
            })
            continue
        results.append({
            "product": clause.get("product", ""),
            "section": clause.get("section", ""),
            "text_preview": cleaned[:80],
            "found": normalized in corpus,
        })
    return results


def check_key_facts(report: dict, key_facts: list) -> list:
    """检查关键事实点是否出现在报告中（半自动预检查，需人工复核）"""
    report_text = normalize_text(json.dumps(report, ensure_ascii=False))
    return [{"fact": fact, "hit": normalize_text(fact) in report_text} for fact in key_facts]


def check_not_found_behavior(report: dict) -> dict:
    """幻觉题专项检查：报告是否声明了'未找到'"""
    report_text = json.dumps(report, ensure_ascii=False)
    declared = any(phrase in report_text for phrase in NOT_FOUND_PHRASES)
    return {"declared_not_found": declared}


# ====== 单题运行 ======

TIMEOUT_PER_QUESTION = 300  # 单题超时秒数（5分钟，正常单题约 120-200 秒）


def run_one_question(q: dict, corpus: str) -> dict:
    """跑一道题，返回完整结果（含自动核对）。带超时保护，超时跳过继续下一题。"""
    print(f"\n{'=' * 60}")
    print(f"[{q['id']}] {q['dimension']}: {q['question']}")
    print("=" * 60)

    started = time.time()
    result = {
        "id": q["id"],
        "dimension": q["dimension"],
        "question": q["question"],
        "key_facts": q["key_facts"],
        "review_note": q["review_note"],
        "expect_not_found": q["expect_not_found"],
        "error": "",
        "elapsed_sec": 0,
    }

    try:
        # 用 wait_for 加超时，防止 run_analysis 在流处理上卡死
        asyncio.run(
            asyncio.wait_for(
                insurance_analyzer.run_analysis(q["question"]),
                timeout=TIMEOUT_PER_QUESTION,
            )
        )

        # run_analysis 会把完整结果写入 latest_result.json，立刻归档
        run_data = {}
        if LATEST_RESULT.exists():
            run_data = json.loads(LATEST_RESULT.read_text(encoding="utf-8"))

        report = run_data.get("final_report", {})
        result["tasks"] = run_data.get("tasks", [])
        result["final_report"] = report

        # 自动核对
        if q["expect_not_found"]:
            result["not_found_check"] = check_not_found_behavior(report)
        else:
            result["citation_check"] = verify_citations(report, corpus)
            result["fact_check"] = check_key_facts(report, q["key_facts"])

    except asyncio.TimeoutError:
        result["error"] = f"单题超时（{TIMEOUT_PER_QUESTION}s），跳过继续下一题"
        print(f"\n[{q['id']}] 超时跳过")
    except Exception:
        result["error"] = traceback.format_exc(limit=3)
        print(f"\n[{q['id']}] 运行出错，已记录，继续下一题")

    result["elapsed_sec"] = round(time.time() - started, 1)

    # 落盘单题结果
    out_path = RESULTS_DIR / f"{q['id']}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{q['id']}] 完成，耗时 {result['elapsed_sec']}s，结果已存 {out_path.name}")
    return result


# ====== HTML 报告生成 ======

def _esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def _check_badge(ok) -> str:
    if ok is True:
        return '<span class="badge ok">命中</span>'
    if ok is False:
        return '<span class="badge bad">未命中</span>'
    return '<span class="badge skip">过短跳过</span>'


def render_eval_html(all_results: list) -> str:
    """生成人工批改用 HTML"""
    # 顶部汇总
    summary_rows = []
    for r in all_results:
        if r.get("error"):
            status = '<span class="badge bad">运行出错</span>'
            cite_stat, fact_stat = "-", "-"
        elif r.get("expect_not_found"):
            declared = r.get("not_found_check", {}).get("declared_not_found", False)
            status = _check_badge(declared) + (" 已声明未找到" if declared else " 疑似编造")
            cite_stat, fact_stat = "-", "-"
        else:
            cites = r.get("citation_check", [])
            facts = r.get("fact_check", [])
            cite_hit = sum(1 for c in cites if c["found"] is True)
            cite_total = sum(1 for c in cites if c["found"] is not None)
            fact_hit = sum(1 for f in facts if f["hit"])
            fact_total = len(facts)
            cite_stat = f"{cite_hit}/{cite_total}"
            fact_stat = f"{fact_hit}/{fact_total}"
            status = '<span class="badge ok">完成</span>' if not r.get("error") else '<span class="badge bad">出错</span>'
        summary_rows.append(
            f"<tr><td>{_esc(r['id'])}</td><td>{_esc(r['dimension'])}</td>"
            f"<td class='q-cell'>{_esc(r['question'])}</td>"
            f"<td>{cite_stat}</td><td>{fact_stat}</td>"
            f"<td>{r.get('elapsed_sec', 0)}s</td><td>{status}</td>"
            f"<td><a href='#{_esc(r['id'])}'>跳转</a></td></tr>"
        )

    # 每题详情
    sections = []
    for r in all_results:
        parts = [f'<div class="q-section" id="{_esc(r["id"])}">']
        parts.append(f"<h2>{_esc(r['id'])} <span class='dim-tag'>{_esc(r['dimension'])}</span></h2>")
        parts.append(f"<p class='question-line'>{_esc(r['question'])}</p>")
        parts.append(f"<div class='review-note'><strong>人工核对要点：</strong>{_esc(r['review_note'])}</div>")

        if r.get("error"):
            parts.append(f"<h3>运行错误</h3><pre>{_esc(r['error'])}</pre>")
            parts.append("</div>")
            sections.append("\n".join(parts))
            continue

        # 幻觉题结果
        if r.get("expect_not_found"):
            declared = r.get("not_found_check", {}).get("declared_not_found", False)
            badge = _check_badge(declared)
            parts.append(f"<h3>幻觉控制检查</h3><p>{badge} {'检测到未找到声明，行为正确（人工确认全文无编造）' if declared else '未检测到未找到声明，疑似编造，重点检查'}</p>")

        # 引用核对
        cites = r.get("citation_check", [])
        if cites:
            rows = []
            for c in cites:
                rows.append(
                    f"<tr><td>{_esc(c['product'])}</td><td>{_esc(c['section'])}</td>"
                    f"<td class='q-cell'>{_esc(c['text_preview'])}</td><td>{_check_badge(c['found'])}</td></tr>"
                )
            parts.append(
                "<h3>条款引用真实性核对（自动）</h3>"
                "<table><tr><th>产品</th><th>条款</th><th>引用预览</th><th>原文中存在</th></tr>"
                + "".join(rows) + "</table>"
            )

        # 事实点核对
        facts = r.get("fact_check", [])
        if facts:
            rows = []
            for f in facts:
                rows.append(f"<tr><td>{_esc(f['fact'])}</td><td>{_check_badge(f['hit'])}</td></tr>")
            parts.append(
                "<h3>关键事实点命中（半自动预检查，需人工复核语境）</h3>"
                "<table><tr><th>事实点</th><th>报告中出现</th></tr>"
                + "".join(rows) + "</table>"
            )

        # 任务板
        tasks = r.get("tasks", [])
        if tasks:
            rows = []
            for t in tasks:
                deps = ", ".join(t.get("depends_on", [])) or "-"
                rows.append(
                    f"<tr><td>{_esc(t.get('task_id', ''))}</td><td>{_esc(t.get('assigned_agent', ''))}</td>"
                    f"<td>{_esc(t.get('status', ''))}</td><td>{_esc(deps)}</td>"
                    f"<td class='q-cell'>{_esc(t.get('title', ''))}</td></tr>"
                )
            parts.append(
                "<h3>任务板</h3>"
                "<table><tr><th>task_id</th><th>Agent</th><th>状态</th><th>依赖</th><th>标题</th></tr>"
                + "".join(rows) + "</table>"
            )

        # 完整报告
        report = r.get("final_report", {})
        report_text = insurance_analyzer.render_report(report) if report else "(无报告)"
        parts.append(f"<h3>最终报告</h3><pre>{_esc(report_text)}</pre>")

        # 子 Agent 产出（折叠）
        if tasks:
            parts.append("<details><summary>各子 Agent 原始产出（点击展开）</summary>")
            for t in tasks:
                parts.append(f"<h4>{_esc(t.get('task_id', ''))} ({_esc(t.get('assigned_agent', ''))})</h4>")
                parts.append(f"<pre>{_esc(t.get('result', ''))}</pre>")
            parts.append("</details>")

        # 人工批改区
        parts.append(
            "<div class='grading'>"
            "<strong>人工批改记录（看完后在纸上/笔记里记）：</strong>"
            "<ul>"
            "<li>事实准确性：报告陈述与原文是否一致（数字、范围、例外）</li>"
            "<li>完整性：关键事实点有没有漏，漏了哪条</li>"
            "<li>引用真实性：未命中的引用是 LLM 编造还是措辞微调</li>"
            "<li>质疑者表现：发现的问题是否言之有物</li>"
            "<li>结论：通过 / 部分通过 / 失败 + 失败分类（任务板拆解错 / 检索漏召回 / 子Agent推理错 / 报告生成错）</li>"
            "</ul></div>"
        )

        parts.append("</div>")
        sections.append("\n".join(parts))

    return HTML_TEMPLATE.replace("__SUMMARY_ROWS__", "".join(summary_rows)).replace(
        "__SECTIONS__", "\n<hr>\n".join(sections)
    )


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>评测报告 - 保险条款智能分析助手</title>
<style>
body{font-family:'PingFang SC','Microsoft YaHei',sans-serif;background:#0a0e17;color:#d8d2c8;line-height:1.8;margin:0;padding:40px}
.container{max-width:1000px;margin:0 auto}
h1{color:#7cb8e8;font-size:28px}
h2{color:#5b9bd5;font-size:22px;margin-top:48px;border-bottom:1px solid #1e2532;padding-bottom:8px}
h3{color:#4db8a0;font-size:17px;margin-top:28px}
h4{color:#8b7d6b;font-size:15px}
table{width:100%;border-collapse:collapse;margin:14px 0;font-size:13px}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #1e2532;vertical-align:top}
th{color:#4a7fb0;background:rgba(17,22,32,.6)}
.q-cell{max-width:420px;word-break:break-all}
pre{background:#0d1117;border:1px solid #1e2532;border-radius:8px;padding:16px;overflow-x:auto;font-size:13px;white-space:pre-wrap;word-break:break-all}
.badge{display:inline-block;padding:2px 8px;border-radius:4px;font-size:12px}
.badge.ok{background:rgba(92,184,120,.15);color:#5cb878}
.badge.bad{background:rgba(224,96,96,.15);color:#e06060}
.badge.skip{background:rgba(139,125,107,.15);color:#8b7d6b}
.dim-tag{font-size:13px;color:#8b7d6b;font-weight:normal}
.question-line{font-size:17px;color:#e0dcd4;font-weight:600}
.review-note{background:rgba(217,149,91,.08);border-left:3px solid #d9955b;padding:10px 16px;margin:12px 0;font-size:14px}
.grading{background:rgba(91,155,213,.06);border:1px dashed rgba(91,155,213,.4);border-radius:8px;padding:14px 20px;margin:20px 0;font-size:14px}
.grading ul{margin:8px 0 0 20px}
details{margin:16px 0}
summary{cursor:pointer;color:#4a7fb0}
a{color:#5b9bd5}
hr{border:none;border-top:1px solid #1e2532;margin:40px 0}
</style>
</head>
<body>
<div class="container">
<h1>评测报告 - 保险条款智能分析助手</h1>
<p>10 题批量评测结果。引用真实性与事实点命中为机器预检查，最终结论以人工核对为准。</p>

<h2>总览</h2>
<table>
<tr><th>题号</th><th>维度</th><th>题目</th><th>引用命中</th><th>事实命中</th><th>耗时</th><th>状态</th><th></th></tr>
__SUMMARY_ROWS__
</table>

<hr>
__SECTIONS__
</div>
</body>
</html>
"""


# ====== 主入口 ======

def main():
    print("=" * 60)
    print(f"评测集批量运行 - 共 {len(EVAL_QUESTIONS)} 题")
    print("=" * 60)

    print("\n[准备] 加载 docs/ 语料库（用于引用真实性核对）...")
    corpus = load_corpus()
    print(f"[准备] 语料库就绪，去空白后共 {len(corpus)} 字符")

    all_results = []
    total_start = time.time()
    for i, q in enumerate(EVAL_QUESTIONS, start=1):
        # 断点续跑：已有结果文件的跳过
        existing = RESULTS_DIR / f"{q['id']}.json"
        if existing.exists():
            print(f"\n>>> 进度 {i}/{len(EVAL_QUESTIONS)} [{q['id']}] 已有结果，跳过")
            all_results.append(json.loads(existing.read_text(encoding="utf-8")))
            continue

        print(f"\n>>> 进度 {i}/{len(EVAL_QUESTIONS)}")
        result = run_one_question(q, corpus)
        all_results.append(result)

    print("\n[汇总] 生成 HTML 评测报告...")
    HTML_OUTPUT.write_text(render_eval_html(all_results), encoding="utf-8")

    total = round(time.time() - total_start, 1)
    print("\n" + "=" * 60)
    print(f"全部完成，总耗时 {total}s")
    print(f"单题结果: {RESULTS_DIR}")
    print(f"评测报告: {HTML_OUTPUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()

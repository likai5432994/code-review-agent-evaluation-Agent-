#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试完整的多 Agent 协作流程"""

import asyncio
import sys
from insurance_analyzer import run_analysis

# 测试问题
QUESTION = "雇主责任险和团体意外险有什么区别？"


async def main():
    print(f"测试问题: {QUESTION}")
    print("=" * 60)
    try:
        report = await run_analysis(QUESTION)
        print("\n\n[测试完成] 报告已生成")
        print(f"报告字段: {list(report.keys()) if isinstance(report, dict) else type(report)}")
    except Exception as e:
        print(f"\n[测试失败] {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

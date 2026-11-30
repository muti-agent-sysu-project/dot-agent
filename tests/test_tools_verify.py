"""工具沙箱与校验器单测。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dot_agent.orchestrator.tools import default_registry  # noqa: E402
from dot_agent.orchestrator.verify import Verifier, answer_equiv, check_constraints  # noqa: E402


def test_intent_parsing():
    reg = default_registry()
    assert reg.parse_intent("查询上海明天的天气") == ("get_weather", {"city": "上海"})
    assert reg.parse_intent("发送提醒给同事")[0] == "send_reminder"
    assert reg.parse_intent("计算 12*(3+4)")[0] == "calculator"
    assert reg.parse_intent("今天心情不错") is None


def test_tool_exec_ok_and_errors():
    reg = default_registry()
    ok = reg.try_execute("查询北京的天气")
    assert ok.ok and "北京" in ok.output and ok.error_code == "OK"
    # 参数缺失（正则只抓到城市但工具需要 city——构造直接调用）
    bad = reg.execute("get_weather", {})
    assert not bad.ok and bad.error_code == "ARG_INVALID"
    # 幻觉工具
    ghost = reg.execute("nonexistent_tool", {})
    assert not ghost.ok and ghost.error_code == "NOT_FOUND"
    # 非法表达式（沙箱白名单拦截）
    evil = reg.execute("calculator", {"expr": "__import__('os')"})
    assert not evil.ok and evil.error_code == "ARG_INVALID"


def test_direct_calculation_requires_a_complete_integer_request():
    registry = default_registry()
    assert registry.try_integer_calculation("帮我计算 12*(3+4) 的结果").output.endswith("= 84")
    assert registry.try_integer_calculation("请计算：1234567 × (3−2)？").output.endswith("= 1234567")
    for query in ("计算 3 + 4 并发送提醒", "解释如何计算 3 + 4", "计算 3 +",
                  "计算 2**30", "计算 3/4", "2026-11-30", "计算 " + "1+" * 90 + "2"):
        assert registry.try_integer_calculation(query) is None


def test_answer_equiv_tolerance():
    assert answer_equiv("答案是 6.0001 组", "6")
    assert answer_equiv("共 48 平方米", "48")
    assert not answer_equiv("42", "48")


def test_numeric_score_reads_final_result_instead_of_any_mentioned_number():
    from eval.runner import score_one

    item = {"score": "num", "expected": "5"}
    assert not score_one(item, "中间量 5，最终答案是 8")
    assert not score_one(item, "计算得 5。\n最终答案：未知")
    assert not score_one(item, "中间量是 5。无法确定结果。")
    assert not score_one(item, "答案：5 或 8")
    assert not score_one(item, "答案：**5** 或 8")
    assert score_one(item, "最终答案：**5分钟后**剩30升。")
    assert score_one(item, "先取 8。\n最终答案：\n" + r"\boxed{5}" + "\n验算用了 2 种方法。")
    assert score_one(item, "8 - 3 = 5")
    assert answer_equiv("Final answer: -1.25e3", "-1,250")


def test_constraints():
    assert check_constraints("总花费 460 元", [{"op": "le", "value": 500}])
    assert not check_constraints("总花费 620 元", [{"op": "le", "value": 500}])
    assert check_constraints("安排 4 段", [{"op": "ge", "value": 3}, {"op": "le", "value": 4}])
    assert check_constraints("含素食 6 份", [{"op": "contains", "value": "素食"}])


def test_eval_reports_even_median_and_nearest_rank_p95():
    from eval.runner import summarize

    rows = [dict(time_s=t, correct=True, cloud_in=0, cloud_out=0, unknown=0)
            for t in range(1, 11)]
    result = summarize(rows)
    assert result["t_med"] == 5.5 and result["t_p95"] == 10


def test_verifier_exec_without_tool_result():
    v = Verifier()
    assert v.verify("exec", "q", "某个答案") is True      # 无工具结果退化为非空判定
    assert v.verify("exec", "q", "", {"tool_result": type("R", (), {"ok": False})()}) is False


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all passed")

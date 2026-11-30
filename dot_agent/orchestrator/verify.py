"""输出校验器（真实版）。

四种校验方式按策略表分发（对应《任务分类技术实现路线.md》§2.1）：
  consistency : 答案非空且可归一化（一致性率在 signals.py 计算）
  answer_equiv: 数值抽取 + 相对误差容差（expected 提供时），
                否则校验答案实体可抽取性
  constraint  : 约束谓词逐条检查（数值上/下限/相等/计数），
                谓词随自建 PLANNING 数据集提供
  exec        : 工具沙箱结果判定（tools.py 的 ToolResult 已含错误码）
"""
from __future__ import annotations

import math
import re

from .signals import normalize_answer

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_REL_TOL = 1e-4
_SCALAR_RE = re.compile(
    r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
)
_FINAL_MARKER = re.compile(r"####|(?:最终)?答案(?:是|为)?|(?:final\s+)?\banswer\b(?:\s+is)?", re.I)
_HIGHLIGHT = re.compile(r"(?:\*\*([^*]+)\*\*|\\boxed\{([^{}]+)\})")


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM_RE.findall(text)]


def _final_scalar(text: str) -> float | None:
    """读取显式结论或最后一行。多个候选数且没有明确等式结果时不猜。"""
    markers = list(_FINAL_MARKER.finditer(text))
    if markers:
        text = re.sub(r"^(?:\*\*)?\s*[:：]\s*", "", text[markers[-1].end():])
    text = text.replace(r"\[", "").replace(r"\]", "").replace("$$", "")
    lines = [line.strip() for line in text.splitlines() if line.strip(" \t*:：")]
    if not lines:
        return None
    while len(lines) > 1 and lines[-1].startswith(("如果你想", "如果需要", "If you'd like")):
        lines.pop()
    line = lines[0] if markers else lines[-1]
    clauses = [s for s in re.split(r"[。；;！!]|\.(?=\s|$)", line) if re.search(r"\w", s)]
    if not clauses:
        return None
    line = clauses[0] if markers else clauses[-1]
    # 保留显式标出的标量；“**5** 或 8”和“**5** + 3”仍需检查完整表达式。
    line = line.lstrip()
    marked = _HIGHLIGHT.match(line)
    if marked and markers:
        continuation = line[marked.end():].lstrip()
        if not re.match(r"(?:或|和|至|到|、|or\b|and\b|[=+*/×÷~−-])", continuation, re.I):
            line = marked[1] or marked[2]
    line = line.rsplit("=", 1)[-1].replace("−", "-")
    values = _SCALAR_RE.findall(line)
    if len(values) != 1:
        return None
    value = float(values[0].replace(",", ""))
    return value if math.isfinite(value) else None


def answer_equiv(answer: str, expected: str | None = None) -> bool:
    if expected is None:
        # 无期望答案：答案中可抽取数值实体，或非空短语（开放生成）
        return bool(_numbers(answer)) or len(answer.strip()) > 0
    if not _SCALAR_RE.search(expected):
        return normalize_answer(answer) == normalize_answer(expected)
    got, want = _final_scalar(answer), _final_scalar(expected)
    if got is None or want is None:
        return False
    return abs(got - want) <= _REL_TOL * max(1.0, abs(want))


def check_constraints(answer: str, constraints: list[dict]) -> bool:
    """约束谓词：[{op: "le|ge|eq|contains", value: 数值或字符串}]。
    answer 中出现的所有数值都必须满足数值型约束（保守策略）。
    """
    nums = _numbers(answer)
    for c in constraints:
        op, value = c.get("op"), c.get("value")
        if op == "contains":
            if str(value) not in answer:
                return False
        elif isinstance(value, (int, float)):
            if op == "le" and any(n > value for n in nums):
                return False
            if op == "ge" and any(n < value for n in nums):
                return False
            if op == "eq" and not any(abs(n - value) <= _REL_TOL * max(1, abs(value)) for n in nums):
                return False
    return True


class Verifier:
    def verify(self, kind: str, question: str, answer: str, extra: dict | None = None) -> bool:
        extra = extra or {}
        if kind == "consistency":
            return len(normalize_answer(answer)) > 0
        if kind == "answer_equiv":
            return answer_equiv(answer, extra.get("expected"))
        if kind == "constraint":
            constraints = extra.get("constraints")
            if constraints:
                return check_constraints(answer, constraints)
            return bool(answer.strip())
        if kind == "exec":
            tool_result = extra.get("tool_result")
            if tool_result is None:
                # 子任务未走工具执行（描述不含工具意图）：退化为答案非空判定
                return bool(answer.strip())
            return tool_result.ok
        return True

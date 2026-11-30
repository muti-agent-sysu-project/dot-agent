"""DoT 式端云分工回归：原题上下文、依赖判断、关键步骤与最终答案。"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dot_agent.gateway.stub import StubModelClient
from dot_agent.orchestrator.scheduler import TaskScheduler
from dot_agent.pipeline import AgentPipeline
from dot_agent.types import Caller, ModelTier, SubTask

QUERY = "鸡兔同笼共10个头28只脚, 兔有几只?"


def _subs(*descs: str) -> list[SubTask]:
    return [SubTask(id=f"s{i}", description=d) for i, d in enumerate(descs, 1)]


def test_key_steps_select_sinks_only():
    subs = _subs("a", "b", "c", "d")
    assert TaskScheduler.key_steps(subs, [("s1", "s3"), ("s2", "s3"),
                                           ("s3", "s4")]) == {"s4"}
    assert TaskScheduler.key_steps(subs, [("s1", "s3"), ("s2", "s3")]) == {"s3", "s4"}


def test_key_steps_ignore_cycle_and_invalid_edges():
    subs = _subs("a", "b", "c")
    assert TaskScheduler.key_steps(subs, [("s1", "s2"), ("s2", "s3"),
                                           ("s3", "s1")]) == set()  # 环不标关键
    assert TaskScheduler.key_steps(subs, [("s9", "s1")]) == set()    # 无效边不标关键
    assert TaskScheduler.key_steps(subs, None) == set()


def _recording_client(tier: ModelTier, calls: list[dict], behavior):
    def wrapped(prompt: str, caller: Caller):
        out = behavior(prompt, caller)
        calls.append({"tier": tier, "caller": caller, "prompt": prompt, "answer": out})
        return out

    return StubModelClient(tier, name=f"{tier.value}-rec", behavior=wrapped)


def _local(prompt: str, caller: Caller):
    if caller is Caller.CLASSIFY:
        return "REASONING"
    if caller is Caller.DECOMPOSE:
        return "1. 求头数\n2. 求兔数"
    if caller is Caller.DEP_JUDGE:  # 不应被调用：依赖判断默认走云端
        return "s1 -> s2"
    return "10"


def _cloud(prompt: str, caller: Caller):
    if caller is Caller.DECOMPOSE:
        return "1. 求头数\n2. 求兔数"
    if caller is Caller.DEP_JUDGE:
        return "s1 -> s2"
    if caller is Caller.EXECUTE:
        return "4只"
    return "4"


def _run(decompose_tier: str = "local"):
    local_calls: list[dict] = []
    cloud_calls: list[dict] = []
    with patch.dict(os.environ, {"DOT_DECOMPOSE_TIER": decompose_tier}):
        agent = AgentPipeline(
            _recording_client(ModelTier.MD, local_calls, _local),
            _recording_client(ModelTier.MC, cloud_calls, _cloud),
            run_id="test-dot-routing", mode="signal",
        )
        result = asyncio.run(agent.run(QUERY))
    return result, local_calls, cloud_calls


def test_subtask_prompt_carries_original_problem_and_answers():
    _, local_calls, cloud_calls = _run()
    sink_prompts = [c["prompt"] for c in cloud_calls
                    if c["caller"] is Caller.EXECUTE]
    assert len(sink_prompts) == 1
    prompt = sink_prompts[0]
    assert f"原问题: {QUERY}" in prompt
    assert "s1:" in prompt          # 已完成的直接前驱答案进入上下文
    assert "求兔数" in prompt


def test_dependency_judge_goes_to_cloud_and_sink_is_key_step():
    result, local_calls, cloud_calls = _run()
    assert not [c for c in local_calls if c["caller"] is Caller.DEP_JUDGE]
    assert [c for c in cloud_calls if c["caller"] is Caller.DEP_JUDGE]

    by_id = {st["id"]: st for st in result.subtasks}
    assert by_id["s2"]["assigned"] == ModelTier.MC.value   # 汇点关键步骤交给云端
    assert by_id["s1"]["assigned"] == ModelTier.MD.value   # 普通子任务留在本地


def test_context_budget_retains_older_direct_parent_before_unrelated_answer():
    from dot_agent.orchestrator.escalator import EscalationGuard
    from dot_agent.orchestrator.router import POLICY
    from dot_agent.types import Label
    from types import SimpleNamespace

    calls = []
    agent = AgentPipeline(
        StubModelClient(ModelTier.MD), _recording_client(ModelTier.MC, calls, _cloud),
        context_budget_bytes=10,
    )
    execute = agent._make_executor(SimpleNamespace(label=Label.REASONING), POLICY[Label.REASONING],
                                   EscalationGuard(), [], "q")
    node = SubTask("s3", "c", deps=["s1"], key=True)
    asyncio.run(execute(node, {"s1": "parent", "s2": "unrelated"}))
    assert "s1: parent" in calls[0]["prompt"] and "s2:" not in calls[0]["prompt"]


def test_single_key_step_becomes_final_answer_without_extra_summary():
    result, _, cloud_calls = _run()
    assert result.success and result.path == "pipeline"
    assert result.answer == "4只"
    assert any("唯一关键步骤" in line for line in result.trace)
    assert not [c for c in cloud_calls if c["caller"] is Caller.SUMMARIZE]


def test_decompose_defaults_to_local():
    _, local_calls, cloud_calls = _run()
    assert [c for c in local_calls if c["caller"] is Caller.DECOMPOSE]
    assert not [c for c in cloud_calls if c["caller"] is Caller.DECOMPOSE]


def test_standalone_arithmetic_bypasses_both_models():
    local = StubModelClient(ModelTier.MD)
    cloud = StubModelClient(ModelTier.MC)
    result = asyncio.run(AgentPipeline(local, cloud).run("帮我计算 12*(3+4) 的结果"))
    assert result.success and result.path == "local_calculator"
    assert result.answer == "12*(3+4) = 84"
    assert local.call_count == cloud.call_count == result.metrics["C_API_total"] == 0


def test_decompose_can_switch_to_cloud():
    _, local_calls, cloud_calls = _run(decompose_tier="cloud")
    assert [c for c in cloud_calls if c["caller"] is Caller.DECOMPOSE]
    assert not [c for c in local_calls if c["caller"] is Caller.DECOMPOSE]


def test_decompose_returns_none_when_model_keeps_failing():
    from dot_agent.orchestrator.decomposer import TaskDecomposer

    class DeadDecomposeClient(StubModelClient):
        async def generate(self, prompt, *, max_tokens=512, temperature=0.0,
                           caller=Caller.EXECUTE):
            if caller is Caller.DECOMPOSE:
                raise RuntimeError("model_incomplete_answer")
            return await super().generate(
                prompt, max_tokens=max_tokens, temperature=temperature, caller=caller
            )

    decomposer = TaskDecomposer(DeadDecomposeClient(ModelTier.MC, name="dead"))
    assert asyncio.run(decomposer.decompose(QUERY)) is None


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all passed")

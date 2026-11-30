"""依赖图调度：直接前驱全部完成后即可执行。无法确认依赖时保守串行。"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from graphlib import CycleError, TopologicalSorter

from ..gateway.base import ModelClient
from ..gateway.openai_compat import GenerationError
from ..types import Caller, SubTask

DEP_JUDGE_PROMPT = """任务: "{query}" 已分解为以下子问题:
{subtask_list}

请判断子问题之间的依赖关系：若子问题 A 的结果是子问题 B 的必要输入，
则 A 必须先完成。每行只输出一条依赖，格式为 "s1 -> s3"。
若所有子问题都互相独立，只输出 NONE。

依赖关系:"""

_EDGE_RE = re.compile(r"(?:(?:[-*]|\d+[.)])\s+)?(s\d+)\s*(?:->|→)\s*(s\d+)")
Executor = Callable[[SubTask, dict[str, str]], Awaitable[str]]


class TaskScheduler:
    def __init__(self, client: ModelClient, judge_client: ModelClient | None = None) -> None:
        self.client = client
        self.judge_client = judge_client or client

    async def judge_deps(self, query: str, subtasks: list[SubTask]) -> list[tuple[str, str]] | None:
        listing = "\n".join(f"{st.id}: {st.description}" for st in subtasks)
        prompt = DEP_JUDGE_PROMPT.format(query=query, subtask_list=listing)
        try:
            result = await self.judge_client.generate(
                prompt, max_tokens=256, temperature=0.0, caller=Caller.DEP_JUDGE
            )
        except GenerationError as error:
            if str(error) in {"model_empty_answer", "model_incomplete_answer"}:
                return None
            raise
        lines = [line.strip() for line in result.text.splitlines() if line.strip()]
        if len(lines) >= 2 and lines[0] in {"```", "```text", "```plaintext"} and lines[-1] == "```":
            lines = lines[1:-1]
        if len(lines) == 1 and lines[0].upper() in {"NONE", "无依赖", "[]"}:
            return []
        if not lines:
            return None

        edges = []
        for line in lines:
            match = _EDGE_RE.fullmatch(line)
            if not match:
                return None
            edges.append((match[1], match[2]))
        return edges

    @staticmethod
    def _plan(
        subtasks: list[SubTask], edges: list[tuple[str, str]] | None
    ) -> tuple[TopologicalSorter, dict[str, set[str]], set[str]]:
        """返回已验证的图、前驱和云端关键步骤。无边图继续普通路由。"""
        parents = {st.id: set() for st in subtasks}
        if edges is not None and all(a in parents and b in parents for a, b in edges):
            for a, b in edges:
                parents[b].add(a)
            graph = TopologicalSorter(parents)
            try:
                graph.prepare()
            except CycleError:
                pass
            else:
                sinks = set(parents).difference(a for a, _ in edges) if edges else set()
                return graph, parents, sinks

        # 缺失、无效引用及环均按分解顺序执行；不能据此判定哪个步骤要交给云端。
        for i, st in enumerate(subtasks):
            parents[st.id] = {subtasks[i - 1].id} if i else set()
        graph = TopologicalSorter(parents)
        graph.prepare()
        return graph, parents, set()

    @staticmethod
    def key_steps(subtasks: list[SubTask], edges: list[tuple[str, str]] | None) -> set[str]:
        _, _, sinks = TaskScheduler._plan(subtasks, edges)
        return sinks

    @staticmethod
    def build_levels(
        subtasks: list[SubTask], edges: list[tuple[str, str]] | None
    ) -> list[list[SubTask]]:
        """保留可视化用的拓扑层级；执行时没有层间屏障。"""
        graph, parents, _ = TaskScheduler._plan(subtasks, edges)
        levels = []
        while graph.is_active():
            ready = graph.get_ready()
            batch = [st for st in subtasks if st.id in ready]
            for st in batch:
                st.deps = sorted(parents[st.id])
                st.level = len(levels)
            levels.append(batch)
            graph.done(*ready)
        return levels

    async def run(
        self, query: str, subtasks: list[SubTask], executor: Executor
    ) -> dict[str, str]:
        edges = await self.judge_deps(query, subtasks) if len(subtasks) > 1 else []
        graph, parents, sinks = self._plan(subtasks, edges)
        by_id = {st.id: st for st in subtasks}
        answers: dict[str, str] = {}
        pending: dict[asyncio.Future[str], SubTask] = {}
        try:
            while graph.is_active():
                for node in graph.get_ready():
                    st = by_id[node]
                    st.deps = sorted(parents[node])
                    st.level = max((by_id[p].level + 1 for p in st.deps), default=0)
                    st.key = node in sinks
                    task = asyncio.ensure_future(executor(st, answers.copy()))
                    pending[task] = st

                finished, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in tuple(pending):
                    if task in finished:
                        st = pending.pop(task)
                        st.answer = task.result()
                        st.status = "done"
                        answers[st.id] = st.answer
                        graph.done(st.id)
        finally:
            # 已经发出的同批请求需完成计量，错误发生后不再启动新节点。
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        return {st.id: answers[st.id] for st in subtasks}

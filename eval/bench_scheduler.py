"""Isolate DAG waiting time using fixed node delays and a scripted dependency judge."""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path


CASES = {
    "independent": ("NONE", (40, 40, 40, 40)),
    "straggler": ("s1 -> s3", (20, 100, 80)),
    "chain": ("s1 -> s2\ns2 -> s3", (20, 40, 40)),
}


async def measure(repeats):
    from dot_agent.gateway.stub import StubModelClient
    from dot_agent.orchestrator.scheduler import TaskScheduler
    from dot_agent.types import ModelTier, SubTask

    for name, (edges, delays_ms) in CASES.items():
        judge = StubModelClient(ModelTier.MD, behavior=lambda *_: edges, base_latency_s=0)
        scheduler = TaskScheduler(judge)
        samples = []
        for _ in range(repeats):
            nodes = [SubTask(f"s{i}", "fixed workload") for i in range(1, len(delays_ms) + 1)]
            delays = dict(zip((node.id for node in nodes), delays_ms))

            async def execute(node, answers):
                assert all(parent in answers for parent in node.deps)
                await asyncio.sleep(delays[node.id] / 1000)
                return node.id

            start = time.perf_counter()
            result = await scheduler.run("benchmark", nodes, execute)
            samples.append(1000 * (time.perf_counter() - start))
            assert result == {node.id: node.id for node in nodes}
        print(f"{name:12} median_ms={statistics.median(samples):.2f}  runs={repeats}")


async def measure_ollama(host, model, repeats):
    from dot_agent.gateway.ollama import OllamaClient
    from dot_agent.gateway.stub import StubModelClient
    from dot_agent.orchestrator.scheduler import TaskScheduler
    from dot_agent.types import ModelTier, SubTask

    judge = StubModelClient(ModelTier.MD, behavior=lambda *_: "NONE", base_latency_s=0)
    scheduler = TaskScheduler(judge)
    client = OllamaClient(host=host, model=model, want_logprobs=False)
    operands = [(13, 8), (27, 9), (45, 6), (18, 7)]
    expected = [str(a + b) for a, b in operands]
    samples = []
    for run in range(repeats + 1):  # first pass warms model and prompt caches
        nodes = [SubTask(f"s{i}", f"Compute {a} + {b}. Reply only with the integer.")
                 for i, (a, b) in enumerate(operands, 1)]
        usage = []

        async def execute(node, answers):
            result = await client.generate(node.description, max_tokens=16, temperature=0)
            if result.usage_missing:
                raise RuntimeError("missing Ollama usage")
            usage.append((result.prompt_tokens, result.completion_tokens))
            return result.text.strip()

        start = time.perf_counter()
        result = await scheduler.run("four independent sums", nodes, execute)
        elapsed = 1000 * (time.perf_counter() - start)
        if run:
            outputs = [result[node.id] for node in nodes]
            samples.append({"ms": round(elapsed, 2), "answers": outputs,
                            "correct": sum(a == b for a, b in zip(outputs, expected)),
                            "input_tokens": sum(a for a, _ in usage),
                            "output_tokens": sum(b for _, b in usage)})
    print(json.dumps({"model": model, "median_ms": statistics.median(s["ms"] for s in samples),
                      "runs": samples}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--ollama-model", help="run four real independent sums on this installed model")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(args.checkout.resolve()))
    if args.ollama_model:
        asyncio.run(measure_ollama(args.ollama_host, args.ollama_model, args.repeats))
    else:
        asyncio.run(measure(args.repeats))

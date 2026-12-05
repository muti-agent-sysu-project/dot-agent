"""Paired MMLU-Pro pilot. Install pyarrow and place pinned Parquet files in runtime/mmlu-pro."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dot_agent.gateway.meter import CallMeter
from dot_agent.gateway.metered import MeteredClient, LedgerWriteError
from dot_agent.gateway.openai_compat import OpenAICompatClient
from dot_agent.orchestrator.choices import choice_prompt, probe, reason
from dot_agent.pipeline import AgentPipeline
from dot_agent.types import ModelTier

REV = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
HASHES = {"test": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
          "validation": "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078"}
SUBJECTS = ("business", "economics", "history", "math")


class ForcedLocal(OpenAICompatClient):
    """llama.cpp comparison arm. Constrain decoding to the labels offered on this item."""

    async def generate(self, prompt, *, max_tokens, temperature, caller):
        return await asyncio.to_thread(self._generate, prompt, max_tokens, temperature, caller,
                                       grammar=f"root ::= [A-{self.last_label}]")


def rows(split, limit):
    import pyarrow.parquet as pq
    path = ROOT / "runtime" / "mmlu-pro" / (split + ".parquet")
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[split]:
        raise ValueError("incorrect MMLU-Pro data revision")
    data = pq.read_table(path, columns=["question_id", "question", "options", "answer", "category"]).to_pylist()
    selected = []
    for subject in SUBJECTS:
        group = [r for r in data if r["category"] == subject]
        group.sort(key=lambda r: hashlib.sha256(f"dot-20261130:{r['question_id']}".encode()).digest())
        selected.extend(group[:limit])
    return selected


def cloud_client(file=ROOT / ".env", model_override=None, *, direct=False):
    env = {}
    if file.is_file():
        for line in file.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() in {"CLOUD_MODEL", "CLOUD_API_KEY", "CLOUD_BASE_URL", "DEEPSEEK_API_KEY"}:
                env[key.strip()] = value.strip().strip("'\"")
    for name in ("CLOUD_MODEL", "CLOUD_API_KEY", "CLOUD_BASE_URL", "DEEPSEEK_API_KEY"):
        if name in os.environ:
            env[name] = os.environ[name]
    url = env.get("CLOUD_BASE_URL", "https://api.deepseek.com")
    # Both names may refer to the same provider. A process-level official key
    # takes precedence even when the old file used the generic variable name.
    key = OpenAICompatClient.cloud_key(os.environ, url) or OpenAICompatClient.cloud_key(env, url)
    if (url.rstrip("/") in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}
            and re.fullmatch(r"sk-[A-Za-z0-9_-]+;", key)):
        key = key[:-1]
    if not key:
        raise ValueError("configure CLOUD_API_KEY or an official DEEPSEEK_API_KEY for cloud measurement")
    return OpenAICompatClient(url, key, model_override or env.get("CLOUD_MODEL", "deepseek-flash"),
                              thinking="disabled", direct=direct)


def freeze_threshold(probes, budget=0.30):
    # No ground truth is consulted. Maximize review coverage under the validation call budget.
    values = sorted(p for p in probes if p is not None)
    if not values:
        raise ValueError("local endpoint did not return usable answer-token probabilities")
    candidates = {0., 1., *values}
    allowed = [v for v in candidates if sum(p is None or p < v for p in probes) <= len(probes)*budget]
    if not allowed:
        raise ValueError("invalid probes alone exceed the validation review budget")
    return max(allowed)


async def run(args):
    calibration = args.phase == "calibrate"
    selected = rows("validation" if calibration else "test", 5 if calibration else args.per_subject)
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "calibration.json"
    threshold = None if calibration else json.loads(config.read_text())["threshold"]
    tier = ModelTier.MC if args.phase == "cloud" else ModelTier.MD
    local_class = ForcedLocal if args.phase == "forced" else OpenAICompatClient
    client = cloud_client(args.cloud_env, args.cloud_model, direct=args.cloud_direct) if tier is ModelTier.MC else local_class(
        args.local_url, "", "Qwen3-4B", tier=tier)
    interactive = args.phase in {"live", "hybrid"}
    if interactive:
        os.environ["DOT_CHOICE_THRESHOLD"] = str(threshold)
        expert = cloud_client(args.cloud_env, args.cloud_model, direct=args.cloud_direct) if args.phase == "hybrid" else client
        agent = AgentPipeline(client, expert, run_id="mmlu-pro-" + args.phase)
    metered = MeteredClient(client, CallMeter(), run_id="mmlu-pro-" + args.phase, retries=0)
    if args.phase in {"cloud", "hybrid"}:
        cloud = metered if args.phase == "cloud" else MeteredClient(
            expert, CallMeter(), run_id="mmlu-pro-preflight", retries=0)
        await cloud.generate("Reply with OK.", max_tokens=16)
    probabilities = []
    with (args.out / (args.phase + ".jsonl")).open("x", encoding="utf-8") as out:
        for idx, row in enumerate(selected):
            prompt = choice_prompt(row["question"], row["options"])
            n = len(row["options"])
            actions = ["probe"] if calibration else ["probe", "reason"]
            if idx % 2: actions.reverse()
            if interactive or args.phase in {"cloud", "forced"}: actions = [args.phase]
            for action in actions:
                metered.meter = CallMeter()
                start = time.perf_counter()
                answer, prob, error, path = "", None, None, None
                try:
                    if action in {"probe", "forced"}:
                        if action == "forced":
                            client.last_label = chr(ord("A") + n - 1)
                        p = await probe(metered, prompt, n)
                        answer, prob = p.answer, p.probability
                    elif interactive:
                        agent.reset_meter()
                        r = await agent.run(row["question"], choices=row["options"], allow_cloud=action == "hybrid")
                        answer, error, path = r.answer, r.error, r.path
                    else:
                        answer = await reason(metered, prompt, n)
                except LedgerWriteError:
                    raise
                except RuntimeError as exc:
                    error = str(exc)
                seconds = time.perf_counter() - start
                logs = (agent.meter if interactive else metered.meter).logs
                cloud = [l for l in logs if l.tier is ModelTier.MC]
                rec = dict(id=row["question_id"], subject=row["category"], gold=row["answer"],
                           action=action, model=client.model, answer=answer, probability=prob, error=error,
                           path=path, seconds=seconds, calls=len(logs),
                           tokens_in=sum(l.prompt_tokens for l in logs if not l.usage_missing),
                           tokens_out=sum(l.completion_tokens for l in logs if not l.usage_missing),
                           unknown=sum(l.usage_missing for l in logs),
                           cloud_calls=len(cloud), cloud_in=sum(l.prompt_tokens for l in cloud),
                           cloud_out=sum(l.completion_tokens for l in cloud),
                           cloud_cache_hit=(sum(l.cached_prompt_tokens for l in cloud)
                                            if all(l.cached_prompt_tokens is not None for l in cloud) else None))
                print(json.dumps(rec), file=out, flush=True)
                if action == "probe": probabilities.append(prob if answer else None)
                if error in {"model_http_401", "model_http_402", "model_http_403"}:
                    raise RuntimeError(error)
            if (idx + 1) % 10 == 0: print(f"{args.phase} {idx+1}/{len(selected)}", flush=True)
    if calibration:
        threshold = freeze_threshold(probabilities)
        with config.open("x") as f:
            json.dump(dict(revision=REV, subjects=SUBJECTS, validation_n=len(selected), threshold=threshold,
                           max_validation_deferral=0.30), f, indent=2)
        print("frozen threshold", threshold)


def report(args):
    threshold = json.loads((args.out/"calibration.json").read_text())["threshold"]
    expected = {r["question_id"] for r in rows("test", args.per_subject)}
    actions = {}
    for phase in ("local", "cloud", "live", "hybrid", "forced"):
        file = args.out / (phase+".jsonl")
        if not file.exists(): continue
        for record in map(json.loads, file.read_text().splitlines()):
            group = actions.setdefault(record["action"], {})
            if record["id"] in group: raise ValueError("duplicate trial")
            group[record["id"]] = record
    def stats(records):
        times = sorted(r["seconds"] for r in records)
        return dict(n=len(times), correct=sum(r["answer"] == r["gold"] for r in records),
                    mean_s=statistics.mean(times), median_s=statistics.median(times),
                    p95_s=times[math.ceil(.95*len(times))-1], tokens_in=sum(r["tokens_in"] for r in records),
                    tokens_out=sum(r["tokens_out"] for r in records), unknown=sum(r["unknown"] for r in records),
                    calls=sum(r["calls"] for r in records),
                    cloud_calls=sum(r["cloud_calls"] for r in records),
                    cloud_in=sum(r["cloud_in"] for r in records), cloud_out=sum(r["cloud_out"] for r in records),
                    cloud_cache_hit=(sum(r["cloud_cache_hit"] for r in records)
                                     if all(r["cloud_cache_hit"] is not None for r in records) else None))
    result = {}
    for action, group in actions.items():
        if set(group) == expected:
            result[action] = stats(group.values())
        else:
            print(f"{action}: incomplete coverage {len(group)}/{len(expected)}", file=sys.stderr)
    if "probe" in result:
        direct = actions["probe"]
        defer = {i for i, r in direct.items() if not r["answer"] or r["probability"] is None
                 or r["probability"] < threshold}
        result["deferred"] = len(defer)
        if "cloud" in result:
            remote = actions["cloud"]
            # Counterfactual on identical records; latency excludes queue interactions across tasks.
            result["hybrid_replay"] = dict(
                n=len(expected), cloud_calls=sum(remote[i]["calls"] for i in defer),
                cloud_tokens_in=sum(remote[i]["tokens_in"] for i in defer),
                cloud_tokens_out=sum(remote[i]["tokens_out"] for i in defer),
                unknown=sum(remote[i]["unknown"] for i in defer),
                correct=sum(((remote[i]["answer"] or r["answer"]) if i in defer else r["answer"])
                            == r["gold"] for i, r in direct.items()),
                mean_s=statistics.mean(r["seconds"] + (remote[i]["seconds"] if i in defer else 0)
                                       for i, r in direct.items()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["calibrate", "local", "cloud", "live", "hybrid", "forced", "report"])
    parser.add_argument("--local-url", default="http://127.0.0.1:18141/v1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-subject", type=int, default=24)
    parser.add_argument("--cloud-env", type=Path, default=ROOT / ".env",
                        help="configuration file for cloud measurement")
    parser.add_argument("--cloud-model", help="override the configured cloud model")
    parser.add_argument("--cloud-direct", action="store_true", help="connect without the system HTTP proxy")
    args = parser.parse_args()
    if args.per_subject < 1: parser.error("--per-subject must be positive")
    if args.phase == "report": report(args)
    else: asyncio.run(run(args))

"""Connect research requests to the existing per-attempt SQLite ledger."""
import asyncio
from types import SimpleNamespace

from dot_agent.gateway.meter import CallMeter
from dot_agent.gateway.metered import LedgerWriteError, MeteredClient
from dot_agent.gateway.openai_compat import OpenAICompatClient
from dot_agent.types import Caller, ModelTier
from eval.mmlu_pro import cloud_client


class ResearchGateway:
    @classmethod
    def local_only(cls, db_path, local):
        instance = cls.__new__(cls)
        instance.db_path, instance.clients = db_path, {"local": local}
        return instance

    def __init__(self, db_path, local_url, cloud_env):
        self.db_path = db_path
        self.clients = {
            "local": OpenAICompatClient(local_url, "", "Qwen3-4B", tier=ModelTier.MD),
            "cloud": cloud_client(cloud_env, direct=True),
        }

    def __call__(self, *, messages, tier, role, task_id, run_id, max_tokens, **kwargs):
        client = self.clients[tier]
        meter = CallMeter()
        wrapped = MeteredClient(client, meter, run_id=run_id, retries=0,
                                db_path=self.db_path, task_id=task_id)
        prompt = "\n\n".join(m["content"] for m in messages)
        caller = {"warmup": Caller.WARMUP, "executor": Caller.EXECUTE,
                  "decomposer": Caller.DECOMPOSE, "aggregator": Caller.SUMMARIZE}[role]
        error, text = None, ""
        try:
            text = asyncio.run(wrapped.generate(prompt, max_tokens=max_tokens, caller=caller)).text
        except LedgerWriteError:
            raise
        except RuntimeError as exc:
            error = str(exc)
        log, = meter.logs
        return SimpleNamespace(call_id=wrapped.last_call_id, tier=tier, model=client.name, error=error,
                               text=text, prompt_tokens=log.prompt_tokens,
                               completion_tokens=log.completion_tokens,
                               cache_hit_tokens=log.cached_prompt_tokens, usage_missing=log.usage_missing)

    def preflight(self, tiers):
        for tier in tiers:
            result = self(messages=[{"content": "Reply OK."}], tier=tier, role="warmup",
                          task_id="preflight", run_id="preflight", max_tokens=16)
            if result.error:
                raise RuntimeError(f"{tier} preflight failed: {result.error}")

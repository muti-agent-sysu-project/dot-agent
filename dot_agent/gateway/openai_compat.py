"""OpenAI-compatible local/cloud gateway; no secret-bearing response errors."""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from ..types import Caller, GenerationResult, ModelTier
from .base import ModelClient, require_qwen3_4b


class GenerationError(RuntimeError):
    """A failed answer can still have billable, provider-reported usage."""
    def __init__(self, code: str, result: GenerationResult):
        super().__init__(code)
        self.result = result


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _make_opener(base_url: str, *, direct: bool = False):
    handlers = [_NoRedirect()]
    if direct or urlsplit(base_url).hostname in ("127.0.0.1", "localhost", "::1"):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)


class OpenAICompatClient(ModelClient):
    tier = ModelTier.MC

    def __init__(self, base_url=None, api_key=None, model=None, timeout_s=120.0,
                 *, tier=ModelTier.MC, thinking=None, direct: bool = False):
        self.tier = tier
        self.base_url = (base_url or os.environ.get("CLOUD_BASE_URL", "https://api.deepseek.com")).rstrip("/")
        self.api_key = (self.cloud_key(os.environ, self.base_url) if api_key is None and tier is ModelTier.MC
                        else api_key or "")
        self.model = (require_qwen3_4b(model or "Qwen3-4B") if tier is ModelTier.MD
                      else model or os.environ.get("CLOUD_MODEL", "deepseek-flash"))
        self.timeout_s = timeout_s
        if thinking not in (None, "enabled", "disabled"):
            raise ValueError("thinking must be enabled or disabled")
        self.thinking = thinking
        self.name = f"{'local' if tier is ModelTier.MD else 'cloud'}:{self.model}"
        self.opener = _make_opener(self.base_url, direct=direct)

    @staticmethod
    def cloud_key(env, base_url):
        key = env.get("CLOUD_API_KEY", "")
        if not key and base_url.rstrip("/") in {"https://api.deepseek.com", "https://api.deepseek.com/v1"}:
            key = env.get("DEEPSEEK_API_KEY", "")
        return key

    async def generate(self, prompt, *, max_tokens=512, temperature=0.0,
                       caller=Caller.EXECUTE):
        # Blocking urllib must not serialize the orchestrator's independent tasks.
        return await asyncio.to_thread(self._generate, prompt, max_tokens, temperature, caller)

    def _generate(self, prompt, max_tokens, temperature, caller, *, grammar=None):
        if self.tier is ModelTier.MC and not self.api_key:
            raise RuntimeError("CLOUD_API_KEY is required")
        payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": temperature}
        if grammar is not None:
            payload["grammar"] = grammar
        if self.thinking is not None:
            payload["thinking"] = {"type": self.thinking}
        if caller is Caller.CHOICE_PROBE and self.tier is ModelTier.MD:
            payload["logprobs"] = True
            payload["top_logprobs"] = 1
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(), headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with self.opener.open(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            raise RuntimeError(f"model_http_{code}") from None
        except (urllib.error.URLError, OSError):
            raise RuntimeError("model_connection_error") from None
        except (ValueError, UnicodeError):
            raise RuntimeError("model_invalid_json") from None
        latency = time.perf_counter() - t0
        usage = data.get("usage") if isinstance(data, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
        known = all(type(n) is int and n >= 0 for n in (pt, ct))
        result = GenerationResult(text="", prompt_tokens=pt if known else 0,
            completion_tokens=ct if known else 0, latency_s=latency, usage_missing=not known)
        cached = usage.get("prompt_cache_hit_tokens")
        if cached is None and isinstance(usage.get("prompt_tokens_details"), dict):
            cached = usage["prompt_tokens_details"].get("cached_tokens")
        if known and type(cached) is int and 0 <= cached <= pt:
            result.cached_prompt_tokens = cached
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise GenerationError("model_invalid_response", result) from None
        one_letter = (caller is Caller.CHOICE_PROBE and max_tokens == 1 and finish == "length"
                      and isinstance(text, str) and text.strip() in tuple("ABCDEFGHIJ"))
        if finish not in ("stop", None) and not one_letter:
            raise GenerationError("model_incomplete_answer", result)
        if not isinstance(text, str) or not text.strip():
            raise GenerationError("model_empty_answer", result)
        result.text = text
        if caller is Caller.CHOICE_PROBE:
            details = choice.get("logprobs")
            entries = details.get("content") if isinstance(details, dict) else None
            tokens = [e for e in entries if isinstance(e, dict) and isinstance(e.get("token"), str)
                      and e["token"].strip()] if isinstance(entries, list) else []
            if len(tokens) == 1 and tokens[0].get("token", "").strip() == text.strip():
                logp = tokens[0].get("logprob")
                if isinstance(logp, (float, int)) and math.isfinite(logp) and logp <= 0:
                    result.answer_probability = math.exp(logp)
        return result

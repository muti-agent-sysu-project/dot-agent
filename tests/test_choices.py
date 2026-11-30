import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from dot_agent.gateway.base import require_qwen3_4b
from dot_agent.orchestrator.choices import choice_cascade, letter
from dot_agent.orchestrator.signals import SignalCollector
from dot_agent.types import GenerationResult, ModelTier


def model(*responses):
    client = AsyncMock()
    client.tier = ModelTier.MD
    client.generate.side_effect = list(responses)
    return client


def test_confident_choice_skips_review_and_handles_ten_labels():
    local = model(GenerationResult("J", answer_probability=.94))
    expert = model()
    answer, path, _ = asyncio.run(choice_cascade(local, expert, "Which?", list("0123456789"), .9))
    assert (answer, path) == ("J", "choice_local")
    expert.generate.assert_not_awaited()
    assert letter("I think J", 10) == "" and letter("J", 9) == ""


def test_missing_probability_requests_review_and_invalid_review_keeps_fast_answer():
    local = model(GenerationResult("B"))
    expert = model(GenerationResult("ambiguous"))
    answer, path, _ = asyncio.run(choice_cascade(local, expert, "Question", ["one", "two"], .9))
    assert (answer, path) == ("B", "choice_probe_fallback")
    assert expert.generate.await_count == 1


def test_failed_probe_uses_final_review_line():
    local = model(RuntimeError("model_incomplete_answer"))
    expert = model(GenerationResult("Consider A and B\nFinal: B"))
    answer, _, _ = asyncio.run(choice_cascade(local, expert, "Question", ["one", "two"], .9))
    assert answer == "B"


def test_invalid_local_model_and_early_disagreement():
    with pytest.raises(ValueError):
        require_qwen3_4b("qwen3:8b")
    client = model(GenerationResult("A"), GenerationResult("B"))
    signal, first = asyncio.run(SignalCollector(client).collect("q", unanimous_only=True))
    assert signal.consistency == 0 and first.text == "A" and client.generate.await_count == 2


def test_benchmark_process_key_overrides_saved_key():
    from eval.mmlu_pro import cloud_client

    file = Mock()
    file.is_file.return_value = True
    file.read_text.return_value = "CLOUD_API_KEY=stale-test-key"
    with patch.dict("os.environ", {"CLOUD_API_KEY": "process-test-key"}, clear=True):
        assert cloud_client(file).api_key == "process-test-key"

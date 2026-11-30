"""Short local answer followed by selective, independent reasoning on multiple-choice tasks."""
import math
import re
import string
from dataclasses import dataclass

from ..gateway.metered import LedgerWriteError
from ..types import Caller


DEFAULT_THRESHOLD = 0.804669199370554  # frozen on 20 MMLU-Pro validation questions


def validate_choices(choices):
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 10
            or any(not isinstance(x, str) or not x.strip() for x in choices)):
        raise ValueError("choices must contain 2 to 10 nonempty strings")


def choice_prompt(question, choices):
    validate_choices(choices)
    options = "\n".join(f"{letter}. {opt}" for letter, opt in zip(string.ascii_uppercase, choices))
    return f"{question.strip()}\n\n{options}"


def letter(text, count, *, reasoned=False):
    text = text.strip()
    if reasoned:
        text = re.sub(r"^Final:\s*", "", text.splitlines()[-1].strip(), flags=re.I) if text else ""
    return text if len(text) == 1 and text in string.ascii_uppercase[:count] else ""


@dataclass
class Probe:
    answer: str
    probability: float | None

    def accepted(self, threshold):
        return bool(self.answer and self.probability is not None and self.probability >= threshold)


async def probe(local, prompt, count):
    result = await local.generate(prompt + "\nReply with exactly one option letter. /no_think",
                                  caller=Caller.CHOICE_PROBE, max_tokens=1, temperature=0)
    return Probe(letter(result.text, count), result.answer_probability)


async def reason(client, prompt, count):
    result = await client.generate(
        prompt + "\nReason briefly (at most 45 words). End on a separate line: Final: X"
        " where X is your chosen option letter. /no_think",
        caller=Caller.EXECUTE, max_tokens=192, temperature=0)
    return letter(result.text, count, reasoned=True)


async def choice_cascade(local, expert, question, choices, threshold):
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("choice threshold must be between zero and one")
    prompt = choice_prompt(question, choices)
    try:
        first = await probe(local, prompt, len(choices))
    except LedgerWriteError:
        raise
    except RuntimeError:
        first = Probe("", None)
    if first.accepted(threshold):
        return first.answer, "choice_local", first
    try:
        answer = await reason(expert, prompt, len(choices))
    except LedgerWriteError:
        raise
    except RuntimeError as exc:
        if str(exc) in {"model_http_401", "model_http_402", "model_http_403"} or not first.answer:
            raise
        answer = ""
    if answer:
        return answer, "choice_reason_" + expert.tier.value.lower(), first
    if first.answer:
        return first.answer, "choice_probe_fallback", first
    raise RuntimeError("choice_no_valid_answer")

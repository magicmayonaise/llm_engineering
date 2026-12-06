"""Helpers shared by the course notebooks (the *_inkling.ipynb copies).

    show(response, seconds, tokenizer)  print a chat completion: thinking, answer, tokens, speed
    check_ollama(model)                 say whether Ollama is running and has the model
    add_timeout(module, seconds)        give every requests.get() in a module (Ed's scraper.py) a time limit

The notebooks import them after sys.path.append(".."), the same way as llm_config.
"""

from __future__ import annotations

import re

import requests

import llm_config as cfg

THINK_TAGS = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_thinking(message) -> tuple[str, str]:
    """Return (thinking, answer) from a chat message, whichever server sent it.

    llama-server puts the thinking in message.reasoning_content, current Ollama in
    message.reasoning, and older Ollama inside <think>...</think> in the content.
    The openai library keeps fields it does not know, so getattr finds them.
    """
    answer = message.content or ""
    thinking = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
    if not thinking:
        tags = THINK_TAGS.search(answer)
        if tags:
            thinking, answer = tags.group(1), answer[tags.end():]
    return thinking.strip(), answer.strip()


def hidden_tokens(response, tokenizer) -> int | None:
    """How many output tokens usage counts that the reply does not show, or None if unknown.

    Counting needs the model's own tokenizer, so it only runs for Inkling replies.
    The text is tokenized again on its own, so the count can be off by a token or two.
    """
    usage = response.usage
    if tokenizer is None or usage is None or "inkling" not in (response.model or "").lower():
        return None
    thinking, answer = split_thinking(response.choices[0].message)
    visible = sum(len(tokenizer.encode(text, add_special_tokens=False)) for text in (thinking, answer) if text)
    return max(usage.completion_tokens - visible, 0)


def show(response, seconds: float | None = None, tokenizer=None) -> None:
    """Print a chat completion's thinking, answer and token usage, whichever server sent it.

    seconds:   wall-clock time of the call, to print the speed in tokens per second.
    tokenizer: Inkling's tokenizer (inkling_tok), to count the output tokens you never see.
    """
    thinking, answer = split_thinking(response.choices[0].message)
    if thinking:
        print("🧠 thinking:\n" + thinking + "\n")
    print("💬 answer:\n" + answer)

    usage = response.usage
    if not usage:
        return
    line = f"\n🔢 tokens: {usage.prompt_tokens} in, {usage.completion_tokens} out"
    if seconds:
        line += f", {seconds:.1f} s ({usage.completion_tokens / seconds:.1f} tok/s)"
    print(line)

    hidden = hidden_tokens(response, tokenizer)
    reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None)
    if hidden:
        print(f"🙈 ≈{hidden} of the {usage.completion_tokens} out are not shown: "
              "message markers, plus any thinking the server dropped")
    elif reasoning:
        print(f"🙈 {reasoning} of the {usage.completion_tokens} out are hidden reasoning (reported by the API)")


def check_ollama(model: str) -> bool:
    """Print whether Ollama is running and has `model`. Return True when the notebook can go on."""
    if not cfg.use_local():
        print("USE_LOCAL=0: calls go to OpenAI, no local server needed.")
        return True
    try:
        print(requests.get(cfg.ollama_url(), timeout=5).text)   # Ollama answers on its root URL (no /v1)
        tags = requests.get(cfg.ollama_url() + "/api/tags", timeout=5).json()["models"]
    except requests.exceptions.ConnectionError:
        print("Ollama is not running. Open the Ollama app.")
        return False
    except requests.exceptions.RequestException as e:          # timeouts, bad JSON
        print("Ollama did not answer properly:", e)
        return False

    names = {m["name"] for m in tags}
    found = model in names or model in {n.split(":")[0] for n in names}
    if found:
        print(f"{model} found")
    elif model == "inkling-course":
        print(f"{model} missing: run  ollama create inkling-course -f inkling-course.Modelfile  in the repo root")
    else:
        print(f"{model} missing: run  ollama pull {model}")
    return found


class _RequestsWithTimeout:
    """Stands in for the requests module inside one other module: every get() has a time limit."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def get(self, url, **kwargs):
        kwargs.setdefault("timeout", self.seconds)   # a timeout the caller gave wins
        return requests.get(url, **kwargs)

    def __getattr__(self, name):                     # requests.exceptions and the rest still work
        return getattr(requests, name)


def add_timeout(module, seconds: float = 10) -> None:
    """Give every requests.get() in `module` a time limit, without editing its file.

    Ed's scraper.py calls requests.get(url) with no timeout, so a site that never answers
    hangs the cell forever. This swaps the name `requests` inside that module only:
    the rest of the program keeps the real requests.get. A stalled download now raises
    requests.exceptions.Timeout after `seconds`.
    """
    module.requests = _RequestsWithTimeout(seconds)

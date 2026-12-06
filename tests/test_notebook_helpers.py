"""Tests for notebook_helpers.py: show() and check_ollama()."""

from __future__ import annotations

import pytest
from openai.types.chat import ChatCompletion

import notebook_helpers as nh


def completion(content="Hi Ed!", model="inkling-course", out=10, usage=True, **message_extra):
    """A real openai ChatCompletion, built the way the SDK parses a server's JSON."""
    data = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content, **message_extra},
            }
        ],
    }
    if usage:
        data["usage"] = {"prompt_tokens": 28, "completion_tokens": out, "total_tokens": 28 + out}
    return ChatCompletion.model_validate(data)


class WordTokenizer:
    """Stands in for inkling_tok: one token per word."""

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False, "show() must not add special tokens"
        return text.split()


# split_thinking: where each server puts the thinking


def test_thinking_from_llama_server_reasoning_content():
    msg = completion(content="Hi", reasoning_content="I think").choices[0].message
    assert nh.split_thinking(msg) == ("I think", "Hi")


def test_thinking_from_ollama_reasoning():
    msg = completion(content="Hi", reasoning="I think").choices[0].message
    assert nh.split_thinking(msg) == ("I think", "Hi")


def test_thinking_from_think_tags_in_content():
    msg = completion(content="<think>\nI think\n</think>\n\nHi").choices[0].message
    assert nh.split_thinking(msg) == ("I think", "Hi")


def test_no_thinking_and_no_content():
    msg = completion(content=None).choices[0].message
    assert nh.split_thinking(msg) == ("", "")


# show()


def test_show_prints_thinking_answer_tokens_and_speed(capsys):
    nh.show(completion(content="Hi Ed!", out=20, reasoning="greet him"), seconds=2.0)
    out = capsys.readouterr().out
    assert "🧠 thinking:\ngreet him" in out
    assert "💬 answer:\nHi Ed!" in out
    assert "🔢 tokens: 28 in, 20 out, 2.0 s (10.0 tok/s)" in out


def test_show_without_usage_prints_the_answer_only(capsys):
    nh.show(completion(usage=False))
    out = capsys.readouterr().out
    assert "💬 answer:\nHi Ed!" in out
    assert "🔢" not in out


def test_show_counts_hidden_tokens_for_inkling(capsys):
    # 2 visible words ("Hi Ed!") + 2 words of shown thinking, 10 counted -> 6 not shown
    nh.show(completion(content="Hi Ed!", out=10, reasoning="greet him"), tokenizer=WordTokenizer())
    assert "🙈 ≈6 of the 10 out are not shown" in capsys.readouterr().out


def test_show_skips_the_hidden_count_for_other_models(capsys):
    # Inkling's tokenizer cannot count another model's tokens
    nh.show(completion(model="deepseek-r1:1.5b", out=10), tokenizer=WordTokenizer())
    assert "🙈" not in capsys.readouterr().out


def test_show_skips_the_hidden_count_without_a_tokenizer(capsys):
    nh.show(completion(out=10))
    assert "🙈" not in capsys.readouterr().out


def test_show_reports_reasoning_tokens_from_a_hosted_api(capsys):
    data = completion(model="gpt-6-luna", out=50).model_dump()
    data["usage"]["completion_tokens_details"] = {"reasoning_tokens": 40}
    nh.show(ChatCompletion.model_validate(data))
    assert "🙈 40 of the 50 out are hidden reasoning" in capsys.readouterr().out


# check_ollama()


def test_check_ollama_finds_the_model(fake_ollama, capsys):
    assert nh.check_ollama("inkling-2-mini") is True
    assert "inkling-2-mini found" in capsys.readouterr().out


def test_check_ollama_accepts_a_full_tag(fake_ollama):
    assert nh.check_ollama("inkling-2-mini:latest") is True


def test_check_ollama_missing_inkling_course_says_how_to_create_it(fake_ollama, capsys):
    assert nh.check_ollama("inkling-course") is False
    assert "ollama create inkling-course -f inkling-course.Modelfile" in capsys.readouterr().out


def test_check_ollama_missing_other_model_says_pull(fake_ollama, capsys):
    assert nh.check_ollama("llama3.2") is False
    assert "ollama pull llama3.2" in capsys.readouterr().out


def test_check_ollama_server_down(monkeypatch, capsys):
    monkeypatch.setenv("USE_LOCAL", "1")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens on port 9
    assert nh.check_ollama("inkling-course") is False
    assert "Ollama is not running. Open the Ollama app." in capsys.readouterr().out


def test_check_ollama_cloud_mode_needs_no_server(cloud_mode, capsys):
    assert nh.check_ollama("gpt-6-luna") is True
    assert "USE_LOCAL=0" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["show", "check_ollama", "split_thinking"])
def test_public_names(name):
    assert callable(getattr(nh, name))


# add_timeout(): a time limit for Ed's scraper.py downloads, without editing scraper.py

import importlib.util
import socket
import time
import types
from pathlib import Path

import requests


@pytest.fixture
def scraper():
    """A fresh copy of week1/scraper.py, so a patch in one test never leaks into another."""
    path = Path(__file__).resolve().parent.parent / "week1" / "scraper.py"
    spec = importlib.util.spec_from_file_location("week1_scraper_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def silent_server():
    """A URL that accepts the connection but never answers: a stalled website."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)                     # never accept(): the request waits forever
    yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    sock.close()


def test_add_timeout_stops_a_scraper_download_that_never_answers(scraper, silent_server):
    nh.add_timeout(scraper, seconds=0.5)
    start = time.perf_counter()
    with pytest.raises(requests.exceptions.Timeout):
        scraper.fetch_website_contents(silent_server)
    assert time.perf_counter() - start < 5


def test_add_timeout_keeps_a_timeout_the_caller_gave(silent_server):
    module = types.SimpleNamespace(requests=requests)
    nh.add_timeout(module, seconds=60)
    start = time.perf_counter()
    with pytest.raises(requests.exceptions.Timeout):
        module.requests.get(silent_server, timeout=0.3)
    assert time.perf_counter() - start < 5


def test_add_timeout_still_downloads_normally(scraper, fake_ollama):
    nh.add_timeout(scraper, seconds=5)
    assert scraper.fetch_website_contents(fake_ollama.url).startswith("No title found")


def test_add_timeout_changes_only_that_module(scraper):
    original_get = requests.get
    nh.add_timeout(scraper, seconds=5)
    assert requests.get is original_get                       # other code keeps the real requests.get
    assert scraper.requests.exceptions is requests.exceptions  # requests.exceptions etc. still work

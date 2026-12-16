"""Shared fixtures.

Test texts are real turns copied from the public LoCoMo benchmark
(conversation conv-26, session 1, Maharana et al., ACL 2024).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("CLEAR_NO_APP", "1")

from app.config import load_settings  # noqa: E402
from app.controller import ClearMemory  # noqa: E402
from app.llm import OllamaGateway  # noqa: E402

# LoCoMo conv-26, session 1 (8 May 2023)
T_SUPPORT = "I went to a LGBTQ support group yesterday and it was so powerful."           # D1:3 Caroline
T_ACCEPTED = "The support group has made me feel accepted and given me courage to embrace myself."  # D1:7 Caroline
T_STORIES = "The transgender stories were so inspiring! I was so happy and thankful for all the support."  # D1:5 Caroline
T_PAINT = "Yeah, I painted that lake sunrise last year! It's special to me."              # D1:14 Melanie
T_KIDS = "Hey Caroline! Good to see you! I'm swamped with the kids & work. What's up with you? Anything new?"  # D1:2
T_EDU = "I'm keen on counseling or working in mental health - I'd love to support those with similar issues."  # D1:11 Caroline
OBS_SUPPORT = "Caroline attended an LGBTQ support group recently and found the transgender stories inspiring."
OBS_PAINT = "Melanie painted a lake sunrise last year which holds special meaning to her."
# LoCoMo session_1_summary (first two content sentences + the painting sentence)
SUMMARY = ("Caroline mentioned that she attended an LGBTQ support group and was inspired by the transgender "
           "stories she heard. Melanie praised Caroline's empathy and mentioned that she painted a lake sunrise "
           "last year as a way of expressing herself.")


class RecordingGateway:
    """Test double for the LLM gateway: answers by echoing the evidence it was given.

    Used only to exercise fencing/caching mechanics deterministically; the real
    Ollama gateway is covered by tests marked `llm`.
    """

    def __init__(self):
        self.calls = []
        self.model = "recording"

    def config_id(self):
        return "recording-v1"

    def generate(self, messages, fmt=None):
        self.calls.append(messages)
        return "ECHO:" + messages[-1]["content"]

    async def agenerate(self, messages, fmt=None):
        return self.generate(messages, fmt)

    def available(self):
        return True


def ollama_ready() -> bool:
    try:
        g = OllamaGateway("http://127.0.0.1:11434", "qwen2.5:3b")
        return g.available() and bool(g.digest())
    except Exception:
        return False


@pytest.fixture
def settings(tmp_path):
    return load_settings(db_path=str(tmp_path / "clear.db"), llm_backend="none", hmac_key="test-key")


@pytest.fixture
def mem(settings):
    m = ClearMemory(settings)
    yield m
    m.close()


@pytest.fixture
def make_mem(tmp_path):
    made = []

    def _make(name="clear.db", llm=None, **kw):
        kw.setdefault("llm_backend", "none")
        kw.setdefault("hmac_key", "test-key")
        s = load_settings(db_path=str(tmp_path / name), **kw)
        m = ClearMemory(s, llm=llm)
        made.append(m)
        return m
    yield _make
    for m in made:
        try:
            m.close()
        except Exception:
            pass


def pytest_configure(config):
    config.addinivalue_line("markers", "llm: needs a running Ollama with qwen2.5:3b")


def pytest_collection_modifyitems(config, items):
    if ollama_ready():
        return
    skip = pytest.mark.skip(reason="Ollama/qwen2.5:3b not available")
    for it in items:
        if "llm" in it.keywords:
            it.add_marker(skip)

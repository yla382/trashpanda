"""A component called through generate() is planned with room for the KV cache of that call: its prompt plus `max_new_tokens`,
sized as TrashPandaModel sizes it."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers.stages import Stages  # noqa: E402
from trash_panda.transformers.kv_cache import kv_cache_bytes  # noqa: E402

from .test_stages import Model, isolated, loaded, make_parts, x  # noqa: E402,F401  (isolated is an autouse fixture)

CONFIG = SimpleNamespace(num_hidden_layers=2, num_key_value_heads=2, head_dim=4)     # 128 bytes a token in fp32


def cache(tokens, rows=1):
    return kv_cache_bytes(CONFIG, tokens, batch=rows, dtype=torch.float32)


class Gen(Model):
    def __init__(self):
        super().__init__()
        self.config = CONFIG

    def generate(self, inputs, max_new_tokens=None, **kw):
        return self(inputs)


@pytest.fixture
def parts(tmp_path):
    return make_parts(tmp_path, {"lm": Gen, "other": Model})


@pytest.fixture
def reserves(parts, monkeypatch):
    """The `reserve_vram` that each stage of the Coordinator is opened with (None: none given)."""
    seen = []
    stages = Stages(parts.components, device="cpu")
    original = stages.coordinator.stage

    def spy(name, **kw):
        seen.append((name, kw.get("reserve_vram")))
        return original(name, **kw)

    monkeypatch.setattr(stages.coordinator, "stage", spy)
    parts.stages = stages
    return seen


def test_the_cache_of_the_prompt_and_the_new_tokens_is_reserved(parts, reserves):
    with parts.stages:
        parts.modules["lm"].generate(x(), max_new_tokens=8)           # 3 sequences of 16 + 8 tokens
    assert reserves == [("lm", cache(24, rows=3))]
    assert cache(24, rows=3) == 128 * 24 * 3


def test_the_plan_of_the_stage_has_the_reserve(parts, reserves):
    with parts.stages:
        parts.modules["lm"].generate(x(), max_new_tokens=8)
    assert parts.stages.plans["lm"].reserve_bytes == cache(24, rows=3)


def test_a_call_that_cannot_be_sized_runs_with_no_reserve(parts, reserves):
    with parts.stages:
        parts.modules["lm"].generate(x())                             # no max_new_tokens, no max_length
    assert reserves == [("lm", None)]


def test_a_component_with_no_config_runs_with_no_reserve(parts, reserves):
    parts.modules["lm"].config = None
    with parts.stages:
        parts.modules["lm"].generate(x(), max_new_tokens=8)
    assert reserves == [("lm", None)]


def test_a_forward_call_reserves_nothing(parts, reserves):
    with parts.stages:
        parts.modules["lm"](x())
    assert reserves == [("lm", None)]


def test_a_loaded_component_is_loaded_again_when_the_call_needs_a_bigger_reserve(parts, reserves):
    lm = parts.modules["lm"]
    with parts.stages:
        lm(x())                                                       # loaded by forward: planned with no reserve
        lm.generate(x(), max_new_tokens=8)
    assert reserves == [("lm", None), ("lm", cache(24, rows=3))]
    assert not loaded(lm)                                             # and given back when generate() returned


def test_a_loaded_component_stays_when_the_call_needs_no_reserve(parts, reserves):
    lm = parts.modules["lm"]
    with parts.stages:
        lm(x())
        lm.generate(x())                                              # cannot be sized: nothing bigger than what it has
    assert reserves == [("lm", None)]


def test_every_generate_call_is_planned_for_its_own_cache(parts, reserves):
    lm = parts.modules["lm"]
    with parts.stages:
        lm.generate(x(), max_new_tokens=8)
        lm.generate(x(), max_new_tokens=16)
    assert [r for _, r in reserves] == [cache(24, rows=3), cache(32, rows=3)]

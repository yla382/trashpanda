"""The size of the KV cache from a config, the room kept for it in the plan, and the check on generate()."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from trash_panda.transformers import TrashPandaModel  # noqa: E402
from trash_panda.transformers.kv_cache import kv_cache_bytes  # noqa: E402
from . import fakes  # noqa: E402
from .test_model import CPU, FakeLM, reference, save  # noqa: E402

# Qwen3-8B: 36 layers, 8 KV heads, head dimension 128
QWEN3 = SimpleNamespace(num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128, hidden_size=4096)


@pytest.fixture(autouse=True)
def stand_in(monkeypatch):
    return fakes.install(monkeypatch)


def test_the_size_matches_the_cache_that_was_measured():
    assert kv_cache_bytes(QWEN3, 1, dtype=torch.bfloat16) == 147_456                       # per token
    assert round(kv_cache_bytes(QWEN3, 543) / 1e9, 2) == 0.08                              # kv_cache_check: 543 tokens
    assert kv_cache_bytes(QWEN3, 100, batch=3, dtype=torch.float32) == 3 * 2 * 147_456 * 100


def test_missing_numbers_fall_back_and_a_text_config_is_found():
    plain = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, hidden_size=64)    # no KV heads, no head dimension
    assert kv_cache_bytes(plain, 10, dtype=torch.float16) == 2 * 2 * 4 * 16 * 2 * 10
    assert kv_cache_bytes(SimpleNamespace(text_config=plain), 10, dtype=torch.float16) == kv_cache_bytes(plain, 10, dtype=torch.float16)


def test_layouts_that_are_not_sized_are_refused_and_an_unreadable_config_too():
    for extra, said in (({"layer_types": ["full_attention", "linear_attention"]}, "layer_types: linear_attention"),
                        ({"use_sliding_window": True}, "sliding window"),
                        ({"kv_lora_rank": 512}, "compressed keys")):
        with pytest.raises(NotImplementedError, match="cannot be sized") as refused:
            kv_cache_bytes(SimpleNamespace(**vars(QWEN3), **extra), 10)
        assert said in str(refused.value)
        assert "max_context" not in str(refused.value)                 # the staged path has no such argument
    with pytest.raises(ValueError):
        kv_cache_bytes(SimpleNamespace(), 10)


# 2 KV heads of 4: 2 * 2 * 4 * 2 bytes = 32 bytes a token and layer in bfloat16
SMALL = dict(num_attention_heads=2, num_key_value_heads=2, head_dim=4, hidden_size=8)
PER_TOKEN = 2 * 2 * 4 * 2


def small(layer_types, **extra):
    return SimpleNamespace(num_hidden_layers=len(layer_types), layer_types=layer_types, **SMALL, **extra)


def test_sliding_layers_hold_the_window_and_the_storage_of_the_prompt():
    cfg = small(["sliding_attention"] * 5 + ["full_attention"], sliding_window=512)               # Gemma 3 shape
    assert kv_cache_bytes(cfg, 8192, prompt=100) == PER_TOKEN * (5 * 512 + 8192)                  # steady state: the window
    assert kv_cache_bytes(cfg, 8192, prompt=3000) == PER_TOKEN * (5 * 3000 + 8192)                # the view keeps the prompt
    assert kv_cache_bytes(cfg, 8192) == PER_TOKEN * 6 * 8192                                      # no prompt given: worst case
    assert kv_cache_bytes(cfg, 300, prompt=100) == PER_TOKEN * 6 * 300                            # shorter than the window
    assert kv_cache_bytes(cfg, 8192, prompt=100, batch=3) == 3 * PER_TOKEN * (5 * 512 + 8192)
    assert kv_cache_bytes(cfg, 8192, prompt=99999) == PER_TOKEN * 6 * 8192                        # the prompt cannot pass max_context


def test_a_per_layer_view_of_equal_layers_is_sized_and_one_with_different_shapes_is_not():
    cfg = small(["sliding_attention", "full_attention"], sliding_window=16)
    cfg.per_layer_config = [SimpleNamespace(**vars(cfg)) for _ in range(2)]                  # what transformers 5 gives always
    assert kv_cache_bytes(cfg, 100, prompt=1) == PER_TOKEN * (16 + 100)
    cfg.per_layer_config[1].num_key_value_heads = 1
    with pytest.raises(NotImplementedError, match="different shapes"):
        kv_cache_bytes(cfg, 100)


def test_chunked_layers_use_the_chunk_size_and_dummy_layers_hold_nothing():
    cfg = small(["chunked_attention", "full_attention", "dummy"], attention_chunk_size=64)
    assert kv_cache_bytes(cfg, 1000, prompt=10) == PER_TOKEN * (64 + 1000)


def test_layer_types_are_worked_out_from_the_window_the_way_transformers_does():
    base = dict(num_hidden_layers=3, **SMALL)
    assert kv_cache_bytes(SimpleNamespace(**base, sliding_window=16), 100, prompt=1) == PER_TOKEN * 3 * 16     # Mistral shape
    assert kv_cache_bytes(SimpleNamespace(**base, sliding_window=16, use_sliding_window=False), 100) == PER_TOKEN * 3 * 100  # Qwen2 off
    assert kv_cache_bytes(SimpleNamespace(**base, sliding_window=None), 100) == PER_TOKEN * 3 * 100


def test_a_sliding_layer_without_a_window_and_other_layouts_are_refused():
    for cfg, said in ((small(["sliding_attention", "full_attention"]), "no window size"),
                      (small(["full_attention"], per_layer_config={0: {"head_dim": 8}}), "per_layer_config"),
                      (small(["full_attention", "heavily_compressed_attention"], sliding_window=8), "heavily_compressed_attention"),
                      (SimpleNamespace(num_hidden_layers=3, layer_types=["full_attention"], **SMALL), "3 layers")):
        with pytest.raises(NotImplementedError, match="cannot be sized") as refused:
            kv_cache_bytes(cfg, 10)
        assert said in str(refused.value)


class CacheLM(FakeLM):
    """FakeLM with a config and a generate() that records what it was called with."""

    @classmethod
    def _from_config(cls, config):
        return cls()

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
        self.generation_config = SimpleNamespace(max_new_tokens=None, max_length=20, num_beams=1, num_return_sequences=1)
        self.calls = []

    def generate(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "ok"


def load(tmp_path, **kw):
    return TrashPandaModel.from_pretrained(CacheLM, save(reference(CacheLM), tmp_path), **{**CPU, **kw})


def test_max_context_is_added_to_the_reserve_of_the_plan(tmp_path):
    model = load(tmp_path, max_context=1000, max_batch=2, reserve_vram=500)
    expected = kv_cache_bytes(model.config, 1000, batch=2, dtype=torch.float32) + 500
    assert model.trash_panda.plan.reserve_bytes == expected
    assert (model.trash_panda.max_context, model.trash_panda.max_batch) == (1000, 2)


def test_without_max_context_nothing_is_kept_and_generate_is_not_wrapped(tmp_path):
    model = load(tmp_path)
    assert model.trash_panda.plan.reserve_bytes == 0 and model.trash_panda.max_context is None
    assert "generate" not in vars(model)


def test_generate_runs_inside_the_room_and_refuses_a_call_outside_it(tmp_path):
    model = load(tmp_path, max_context=100)
    ids = torch.zeros(1, 60, dtype=torch.long)
    assert model.generate(input_ids=ids, max_new_tokens=40) == "ok"                       # 100 tokens: exactly full
    with pytest.raises(ValueError, match="max_context"):
        model.generate(input_ids=ids, max_new_tokens=41)
    with pytest.raises(ValueError):
        model.generate(ids, max_length=101)                                                # the prompt as the first argument
    with pytest.raises(ValueError):
        model.generate(input_ids=torch.zeros(2, 60, dtype=torch.long), max_new_tokens=10)  # two of 70 tokens: 140 > 100
    assert model.generate(input_ids=torch.zeros(2, 10, dtype=torch.long), max_new_tokens=5) == "ok"   # 30 tokens in all
    with pytest.raises(ValueError):
        model.generate(input_ids=torch.zeros(1, 10, dtype=torch.long), max_new_tokens=5, num_beams=30)
    assert len(model.calls) == 2                                                           # the refused calls never ran


def test_the_defaults_of_the_generation_config_count_and_an_input_that_is_not_a_tensor_passes(tmp_path):
    model = load(tmp_path, max_context=15)
    ids = torch.zeros(1, 10, dtype=torch.long)
    with pytest.raises(ValueError):
        model.generate(input_ids=ids)                  # max_length 20 from the generation config
    assert model.generate(input_ids=ids, max_new_tokens=5) == "ok"
    assert model.generate("text") == "ok"              # the length cannot be told: it is not checked


def test_max_prompt_sizes_sliding_layers_and_bounds_the_prompt(tmp_path):
    class SlidingLM(CacheLM):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                          layer_types=["sliding_attention", "full_attention"], sliding_window=16)

    def build(**kw):
        return TrashPandaModel.from_pretrained(SlidingLM, save(reference(SlidingLM), tmp_path), **{**CPU, **kw})

    per_token = 2 * 2 * 8 * 4                                                              # one layer, float32
    worst = build(max_context=100).trash_panda.plan.reserve_bytes
    bounded = build(max_context=100, max_prompt=10)
    assert worst == per_token * 2 * 100
    assert bounded.trash_panda.plan.reserve_bytes == per_token * (16 + 100) and bounded.trash_panda.max_prompt == 10
    ids = torch.zeros(1, 10, dtype=torch.long)
    assert bounded.generate(input_ids=ids, max_new_tokens=50) == "ok"
    with pytest.raises(ValueError, match="max_prompt"):
        bounded.generate(input_ids=torch.zeros(1, 11, dtype=torch.long), max_new_tokens=5)
    for bad in ({"max_prompt": 5}, {"max_context": 10, "max_prompt": 11}, {"max_context": 10, "max_prompt": 0}):
        with pytest.raises(ValueError, match="max_prompt"):
            build(**bad)

"""Weights that a model keeps in float32 (`_keep_in_fp32_modules`): which names, by the rule of transformers."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trash_panda.common.meta import fp32_names  # noqa: E402
from trash_panda.common.prepare import prepare_model  # noqa: E402
from trash_panda.offload.formats import fp32_of  # noqa: E402


class Ffn(nn.Module):
    def __init__(self):
        super().__init__()
        self.wi = nn.Linear(2, 2, bias=False)
        self.wo = nn.Linear(2, 2, bias=False)


class Net(nn.Module):
    """The rule of PreTrainedModel._get_dtype_plan() of transformers, on a small model that keeps `wo` and a gate."""

    _keep_in_fp32_modules = ["wo"]
    _keep_in_fp32_modules_strict = ["gate.weight"]

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Ffn() for _ in range(2))
        self.gate = nn.Linear(2, 2, bias=False)
        self.register_buffer("table", torch.zeros(2), persistent=False)

    def _get_dtype_plan(self, dtype):
        plan = {}
        if self._keep_in_fp32_modules is not None and dtype == torch.float16:
            plan.update(dict.fromkeys(self._keep_in_fp32_modules, torch.float32))
        if self._keep_in_fp32_modules_strict is not None and dtype in (torch.float16, torch.bfloat16):
            plan.update(dict.fromkeys(self._keep_in_fp32_modules_strict, torch.float32))
        return plan


def test_the_plain_list_counts_for_float16_only():
    model = Net()
    assert fp32_names(model, torch.float16) == ["gate.weight", "layers.0.wo.weight", "layers.1.wo.weight"]
    assert fp32_names(model, torch.bfloat16) == ["gate.weight"]            # only the strict list
    assert fp32_names(model, torch.float32) == []


def test_a_pattern_is_searched_anywhere_in_a_name_and_star_is_a_wildcard():
    model = Net()
    model._keep_in_fp32_modules_strict = ["layers.*.wi"]
    assert fp32_names(model, torch.bfloat16) == ["layers.0.wi.weight", "layers.1.wi.weight"]


def test_entries_the_file_does_not_hold_are_left_out():
    assert fp32_names(Net(), torch.float16, exclude=["layers.1.wo.weight"]) == ["gate.weight", "layers.0.wo.weight"]


def test_a_model_without_the_rule_keeps_nothing():
    assert fp32_names(nn.Linear(2, 2), torch.float16) == []
    model = Net()
    model._keep_in_fp32_modules = model._keep_in_fp32_modules_strict = None
    assert fp32_names(model, torch.float16) == []


def test_integer_entries_are_not_matched():
    model = Net()
    model.layers[0].wo.register_buffer("wo_index", torch.zeros(2, dtype=torch.long))
    model._keep_in_fp32_modules = ["wo"]
    assert "layers.0.wo.wo_index" not in fp32_names(model, torch.float16)


def test_prepare_model_leaves_the_names_on_the_model(tmp_path):
    model = Net()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp_path / "a.safetensors"))
    prepared = prepare_model(model, tmp_path / "a.safetensors", device=torch.device("cpu"), dtype=torch.float16)
    assert prepared.fp32 == ["gate.weight", "layers.0.wo.weight", "layers.1.wo.weight"]
    assert fp32_of(model) == frozenset(prepared.fp32)
    assert "table" not in prepared.fp32 and prepared.kept == ["table"]


def test_a_model_prepared_in_bfloat16_keeps_the_strict_list_only(tmp_path):
    model = Net()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(tmp_path / "a.safetensors"))
    prepared = prepare_model(model, tmp_path / "a.safetensors", device=torch.device("cpu"), dtype=torch.bfloat16)
    assert prepared.fp32 == ["gate.weight"]
    assert fp32_of(nn.Linear(2, 2)) == frozenset()


# -- the dtype that a model is built under

from trash_panda.common.meta import build_empty, default_dtype  # noqa: E402


class Scaled(nn.Module):
    """A buffer made without a dtype (Gemma2's embed_scale), one that names it (a rotary table) and a weight."""

    def __init__(self, config=None):
        super().__init__()
        self.proj = nn.Linear(2, 2)
        self.register_buffer("scale", torch.tensor(5.65685), persistent=False)
        self.register_buffer("table", torch.arange(4, dtype=torch.float32) / 2, persistent=False)
        self.register_buffer("index", torch.arange(4), persistent=False)

    @classmethod
    def _from_config(cls, config):
        return cls(config)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_buffer_without_a_dtype_comes_out_in_the_compute_dtype(dtype):
    model = build_empty(Scaled, None, dtype)
    assert model.scale.dtype == dtype
    assert model.table.dtype == torch.float32 and model.index.dtype == torch.int64       # these name theirs
    assert model.proj.weight.is_meta and not model.scale.is_meta


def test_without_a_dtype_the_default_of_torch_is_used():
    assert build_empty(Scaled, None).scale.dtype == torch.get_default_dtype()


def test_the_default_dtype_is_put_back_also_after_an_error():
    before = torch.get_default_dtype()
    with pytest.raises(RuntimeError):
        with default_dtype(torch.bfloat16):
            assert torch.get_default_dtype() == torch.bfloat16
            raise RuntimeError
    assert torch.get_default_dtype() == before


def test_a_dtype_that_cannot_be_the_default_changes_nothing():
    before = torch.get_default_dtype()
    for dtype in (None, getattr(torch, "float8_e4m3fn", None)):
        with default_dtype(dtype):
            assert torch.get_default_dtype() == before


class Table(nn.Module):
    """A table that is worked out in the default dtype and kept in float32 by a model that names it (GPT-J)."""

    def __init__(self, config=None):
        super().__init__()
        self.register_buffer("table", (torch.arange(64) / 7.0).float(), persistent=False)

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config)


def test_the_values_are_worked_out_in_float32_and_then_rounded_to_the_dtype():
    model = build_empty(Scaled, None, torch.bfloat16)
    assert torch.equal(model.scale, torch.tensor(5.65685).to(torch.bfloat16))          # rounded once, from float32
    assert torch.equal(build_empty(Table, None, torch.bfloat16).table, (torch.arange(64) / 7.0).float())


def test_a_model_that_cannot_be_built_on_the_meta_device_keeps_its_buffers_and_warns():
    class Odd(Scaled):
        def __init__(self, config=None):
            super().__init__(config)
            if torch.empty(1).is_meta:
                raise RuntimeError("needs real memory")

    with pytest.warns(UserWarning, match="buffer dtypes of Odd"):
        model = build_empty(Odd, None, torch.bfloat16)
    assert model.scale.dtype == torch.float32


# -- a model of diffusers: a list of module names that counts for every dtype

class Wan(nn.Module):
    _keep_in_fp32_modules = ["norm1", "scale_shift_table"]

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Module() for _ in range(2))
        for block in self.blocks:
            block.norm1 = nn.LayerNorm(2)
            block.norm10 = nn.LayerNorm(2)
            block.proj = nn.Linear(2, 2)
            block.scale_shift_table = nn.Parameter(torch.zeros(1, 2))
        self.register_buffer("rope", torch.zeros(2), persistent=False)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_a_diffusers_list_counts_for_every_dtype_and_matches_whole_parts_of_a_name(dtype):
    kept = fp32_names(Wan(), dtype)
    assert kept == sorted(f"blocks.{i}.{n}" for i in range(2) for n in ("norm1.weight", "norm1.bias", "scale_shift_table"))


def test_a_diffusers_name_as_a_string_is_a_list_of_one():
    model = Wan()
    model._keep_in_fp32_modules = "proj"
    assert fp32_names(model, torch.bfloat16) == ["blocks.0.proj.bias", "blocks.0.proj.weight", "blocks.1.proj.bias",
                                                 "blocks.1.proj.weight"]


def test_a_diffusers_buffer_the_file_lacks_is_left_out():
    model = Wan()
    model._keep_in_fp32_modules = ["rope", "norm1"]
    assert "rope" in fp32_names(model, torch.bfloat16) and "rope" not in fp32_names(model, torch.bfloat16, exclude=["rope"])

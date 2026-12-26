"""A diffusers model is built under the dtype it runs in, as `from_pretrained(torch_dtype=...)` builds it."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from trash_panda.diffusers.pipeline import _placeholder  # noqa: E402


class Model(nn.Module):
    """Stands in for a ModelMixin: `load_config` and `from_config`."""

    def __init__(self, size=2):
        super().__init__()
        self.proj = nn.Linear(size, size)
        self.register_buffer("scale", torch.tensor(5.65685), persistent=False)            # no dtype named
        self.register_buffer("table", torch.arange(4, dtype=torch.float32), persistent=False)

    @classmethod
    def load_config(cls, folder):
        return {"size": 2}

    @classmethod
    def from_config(cls, config):
        return cls(**config)


def test_a_buffer_without_a_dtype_is_made_in_the_compute_dtype(tmp_path):
    model = _placeholder(Model, tmp_path, torch.bfloat16)
    assert model.scale.dtype == torch.bfloat16 and model.table.dtype == torch.float32
    assert model.proj.weight.is_meta and not model.eval().training


def test_without_a_dtype_it_is_the_default_of_torch(tmp_path):
    assert _placeholder(Model, tmp_path).scale.dtype == torch.get_default_dtype()


def test_the_default_dtype_of_torch_is_put_back(tmp_path):
    before = torch.get_default_dtype()
    _placeholder(Model, tmp_path, torch.bfloat16)
    assert torch.get_default_dtype() == before

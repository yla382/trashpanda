"""Weights that stay float32 whatever the compute dtype: the loader, the planner and the hooks leave them alone."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trash_panda.offload import Plan, install_offload, plan, stream_load  # noqa: E402
from trash_panda.offload.hardware import Hardware  # noqa: E402

N = 4
ALL = [f"blocks.{i}." for i in range(N)]
KEPT = {f"blocks.{i}.lin2.weight" for i in range(N)} | {"head.weight"}


class Block(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin1 = nn.Linear(d, d * 2, bias=False)
        self.lin2 = nn.Linear(d * 2, d, bias=False)

    def forward(self, x):
        h = torch.relu(self.lin1(self.norm(x)))
        return x + self.lin2(h.to(self.lin2.weight.dtype)).to(x.dtype)       # as T5 does for its `wo`


class Net(nn.Module):
    def __init__(self, d=16):
        super().__init__()
        self.embed = nn.Linear(d, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(N))
        self.head = nn.Linear(d, 4, bias=False)

    def forward(self, x):
        x = self.embed(x.to(self.embed.weight.dtype))
        for block in self.blocks:
            x = block(x)
        return self.head(x.to(self.head.weight.dtype))


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    ref = Net().eval()
    path = tmp_path / "net.safetensors"
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, str(path))
    return ref, path


def empty(keep=KEPT):
    with torch.device("meta"):
        model = Net().eval()
    if keep is not None:
        model._trash_panda_fp32 = frozenset(keep)
    return model


TIERS = [
    pytest.param(dict(resident=ALL), id="resident"),
    pytest.param(dict(streamed=ALL), id="streamed"),
    pytest.param(dict(disk=ALL), id="disk"),
    pytest.param(dict(resident=ALL[:1], streamed=ALL[1:3], disk=ALL[3:]), id="mixed"),
]


def run(model, x):
    """The dtype of every weight at the moment its layer runs, and the output."""
    seen = {}
    def note(module, _inputs, name):
        seen.setdefault(name, module.weight.dtype)                    # a hook that returns something replaces the input

    hooks = [m.register_forward_pre_hook(lambda m, i, n=n: note(m, i, n))
             for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    out = model(x)
    for h in hooks:
        h.remove()
    return seen, out


@pytest.mark.parametrize("tiers", TIERS)
def test_a_kept_weight_runs_in_float32_and_the_others_in_the_compute_dtype(checkpoint, tiers):
    ref, path = checkpoint
    model = empty()
    stream_load(model, path, plan=Plan.manual(compute_dtype="bf16", **tiers), device="cpu")
    handle = install_offload(model)
    x = torch.randn(3, 16)
    for _ in range(2):                                               # a second pass finds the weights put back
        seen, out = run(model, x)
        assert {n: d for n, d in seen.items() if n.endswith("lin2") or n == "head"} == \
            {**{f"blocks.{i}.lin2": torch.float32 for i in range(N)}, "head": torch.float32}
        assert all(d == torch.bfloat16 for n, d in seen.items() if n.endswith("lin1") or n == "embed")
        assert torch.allclose(out.float(), ref(x), atol=0.1)
    handle.remove()


@pytest.mark.parametrize("tiers", TIERS)
def test_without_the_names_everything_runs_in_the_compute_dtype(checkpoint, tiers):
    _ref, path = checkpoint
    model = empty(keep=None)
    stream_load(model, path, plan=Plan.manual(compute_dtype="bf16", **tiers), device="cpu")
    handle = install_offload(model)
    seen, _out = run(model, torch.randn(3, 16))
    assert set(seen.values()) == {torch.bfloat16}
    handle.remove()


def test_a_float32_file_whose_weights_are_kept_matches_the_reference_exactly_where_it_is_kept(checkpoint):
    ref, path = checkpoint
    model = empty(keep=KEPT | {"embed.weight", "embed.bias"} | {f"blocks.{i}.{n}" for i in range(N)
                                                              for n in ("norm.weight", "norm.bias", "lin1.weight")})
    stream_load(model, path, plan=Plan.manual(compute_dtype="bf16", streamed=ALL), device="cpu")
    handle = install_offload(model)
    x = torch.randn(3, 16)
    seen, out = run(model, x)
    assert set(seen.values()) == {torch.float32} and torch.allclose(out, ref(x), atol=1e-6)
    handle.remove()


def test_the_planner_sizes_a_kept_weight_in_float32(checkpoint):
    _ref, path = checkpoint
    hardware = Hardware(vram_total=0, vram_free=0, ram_total=1 << 30, ram_available=1 << 30)
    options = dict(compute_dtype="bf16", hardware=hardware, headroom_vram=0, min_free_ram=0, lookahead=0)
    plain = plan(empty(keep=None), path, **options)
    kept = plan(empty(), path, **options)
    lin2 = 16 * 32                                                   # values of one lin2 weight
    for a, b in zip(plain.blocks, kept.blocks):
        assert b.expanded_bytes - a.expanded_bytes == lin2 * (4 - 2)
        assert b.stored_bytes == a.stored_bytes

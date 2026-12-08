"""The defaults chosen from the low-VRAM measurements (SDXL at 6, 5 and 4 GB free): resident blocks converted once at load
when the dtype takes as many bytes as the compute dtype, the largest blocks kept on the GPU first, the room for streaming
sized by the blocks that stream, no pinned buffers without a look-ahead, the cached VRAM counted as free, and the
allocator's expandable segments."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trash_panda.offload import config, install_offload, loader, stream_load  # noqa: E402
from trash_panda.offload.formats import cast_at_load  # noqa: E402
from trash_panda.offload.hardware import Hardware, detect_hardware  # noqa: E402
from trash_panda.offload.planner import Plan, Tier, plan  # noqa: E402

from .tiny_model import meta_model  # noqa: E402


class VarBlock(nn.Module):
    """A residual block whose hidden width can differ from block to block, so the blocks differ in size."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin1 = nn.Linear(d, hidden, bias=False)
        self.lin2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return x + self.lin2(torch.relu(self.lin1(self.norm(x))))


HIDDEN = (32, 128, 32, 128)                                  # small, big, small, big


class Uneven(nn.Module):
    def __init__(self, d: int = 16):
        super().__init__()
        self.embed = nn.Linear(d, d)
        self.blocks = nn.ModuleList(VarBlock(d, h) for h in HIDDEN)
        self.head = nn.Linear(d, 4)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def meta_uneven():
    with torch.device("meta"):
        return Uneven().eval()


@pytest.fixture
def uneven_checkpoint(tmp_path):
    torch.manual_seed(0)
    ref = Uneven().eval()
    path = tmp_path / "uneven.safetensors"
    save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, str(path))
    return ref, path


@pytest.fixture
def fp16_checkpoint(tmp_path):
    """The tiny model saved in float16, to be run in bfloat16: the SDXL case (fp16 files, bf16 compute)."""
    from .tiny_model import Tiny
    torch.manual_seed(0)
    ref = Tiny().eval()
    path = tmp_path / "tiny_fp16.safetensors"
    save_file({k: v.to(torch.float16).contiguous() for k, v in ref.state_dict().items()}, str(path))
    return ref, path


def gpu(vram_free):
    return Hardware(vram_total=vram_free, vram_free=vram_free, ram_total=10 ** 10, ram_available=10 ** 9)


def uneven_plan(path, vram_free, **kw):
    kw.setdefault("lookahead", 0)
    return plan(meta_uneven(), path, compute_dtype="fp32", hardware=gpu(vram_free), headroom_vram=0, min_free_ram=0, **kw)


def sizes(path):
    p = uneven_plan(path, 10 ** 9)
    return p.other_bytes, [b.stored_bytes for b in p.blocks]


# -- converting at load ---------------------------------------------------------------------------------------------------

def test_cast_at_load_takes_only_floats_of_the_same_size_without_a_scale_or_a_storage_dtype():
    assert cast_at_load(torch.float16, torch.bfloat16, None, False)
    assert cast_at_load(torch.bfloat16, torch.float16, None, False)
    assert not cast_at_load(torch.bfloat16, torch.bfloat16, None, False)          # nothing to convert
    assert not cast_at_load(torch.float16, torch.float32, None, False)            # the stored form is smaller: keep it
    assert not cast_at_load(torch.float32, torch.bfloat16, None, False)           # converting would not save the copy
    assert not cast_at_load(torch.float16, torch.bfloat16, torch.float16, False)  # a storage dtype was asked for
    assert not cast_at_load(torch.float16, torch.bfloat16, None, True)            # scaled
    assert not cast_at_load(torch.float8_e4m3fn, torch.bfloat16, None, False)     # fp8 stays compact
    assert not cast_at_load(torch.int64, torch.bfloat16, None, False)


def test_a_resident_fp16_block_is_converted_to_bf16_at_load_and_a_streamed_one_waits_as_stored(fp16_checkpoint):
    _, path = fp16_checkpoint
    model = meta_model()
    p = Plan.manual(compute_dtype="bf16", resident=["blocks.0.", "blocks.1."], streamed=["blocks.2.", "blocks.3."])
    stream_load(model, path, plan=p, device="cpu")
    assert model.blocks[0].lin1.weight.dtype == torch.bfloat16                    # resident: once, at load
    assert model.blocks[2].lin1.weight.dtype == torch.float16                     # streamed: as stored, converted as it runs


def test_an_asked_for_storage_dtype_keeps_the_resident_block_as_asked(fp16_checkpoint):
    _, path = fp16_checkpoint
    model = meta_model()
    p = Plan.manual(compute_dtype="bf16", storage_dtype="fp16", resident=["blocks.0.", "blocks.1.", "blocks.2.", "blocks.3."])
    stream_load(model, path, plan=p, device="cpu")
    assert model.blocks[0].lin1.weight.dtype == torch.float16


def test_a_model_with_converted_resident_blocks_gives_the_same_output(fp16_checkpoint):
    ref, path = fp16_checkpoint
    model = meta_model()
    p = Plan.manual(compute_dtype="bf16", resident=["blocks.0.", "blocks.1."], streamed=["blocks.2.", "blocks.3."])
    stream_load(model, path, plan=p, device="cpu")
    handle = install_offload(model)
    expected = ref.to(torch.float16).to(torch.bfloat16)
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    assert torch.allclose(model(x).float(), expected(x).float(), atol=2e-2)
    handle.remove()


def test_the_plan_knows_which_blocks_are_converted_as_they_run(fp16_checkpoint):
    _, path = fp16_checkpoint
    p = plan(meta_model(), path, compute_dtype="bf16", hardware=gpu(10 ** 9), headroom_vram=0, min_free_ram=0)
    assert all(b.expands_streamed and not b.expands_on_gpu for b in p.blocks)       # fp16 in, bf16 out: converted at load
    assert all(b.tier == Tier.GPU for b in p.blocks)
    assert p.stream_buffer_bytes == 0 and p.staging_bytes == 0                     # nothing converted as it runs
    same = plan(meta_model(), path, compute_dtype="fp16", hardware=gpu(10 ** 9), headroom_vram=0, min_free_ram=0)
    assert not any(b.expands_streamed or b.expands_on_gpu for b in same.blocks)
    kept = plan(meta_model(), path, compute_dtype="bf16", storage_dtype="fp16", hardware=gpu(10 ** 9), headroom_vram=0,
                min_free_ram=0)
    assert all(b.expands_on_gpu for b in kept.blocks)                              # kept as fp16 on the GPU: converted as it runs
    assert kept.stream_buffer_bytes == int(max(b.expanded_bytes for b in kept.blocks) * config.current().stream_buffer_factor)


# -- which blocks stay on the GPU, and the room for streaming --------------------------------------------------------------

def test_the_largest_blocks_are_kept_on_the_gpu_first(uneven_checkpoint):
    _, path = uneven_checkpoint
    other, (small, big, _, _) = sizes(path)
    assert big > small
    # room for the two big blocks and the copy of a small one while it runs, not for a third block
    p = uneven_plan(path, other + 2 * big + small + 8)
    assert [b.tier for b in p.blocks] == [Tier.RAM, Tier.GPU, Tier.RAM, Tier.GPU]


def test_the_room_for_streaming_is_sized_by_the_blocks_that_stream(uneven_checkpoint):
    _, path = uneven_checkpoint
    other, (small, big, _, _) = sizes(path)
    p = uneven_plan(path, other + 2 * big + small + 8)
    assert p.stream_buffer_bytes == small                          # the copy of a small block, not of a big one


def test_the_reserve_is_the_block_that_needs_most_while_it_runs_and_the_staged_ones():
    from trash_panda.offload.planner import BlockPlan, _reserve
    big, small = BlockPlan("b.", stored_bytes=1000, expanded_bytes=1000), BlockPlan("s.", stored_bytes=100, expanded_bytes=100)
    assert _reserve([big], [small], 2, factor=1.3) == (100, 200)                  # the small copy, two small blocks ahead
    assert _reserve([big, small], [], 2, factor=1.3) == (0, 0)                     # nothing streams, nothing converted
    small.expands_streamed, small.expanded_bytes = True, 200
    assert _reserve([big], [small], 0, factor=1.3) == (260, 0)                     # converted as it runs: 1.3 * 200
    big.expands_on_gpu = True
    assert _reserve([big], [small], 0, factor=1.3) == (1300, 0)                    # a resident one converted as it runs needs more


def test_resident_blocks_still_takes_the_first_blocks(uneven_checkpoint):
    _, path = uneven_checkpoint
    p = uneven_plan(path, 0, resident_blocks=2)
    assert [b.tier for b in p.blocks] == [Tier.GPU, Tier.GPU, Tier.RAM, Tier.RAM]


def test_blocks_of_one_size_are_kept_in_their_order(tiny_checkpoint):
    _, path = tiny_checkpoint
    probe = plan(meta_model(), path, compute_dtype="fp32", hardware=gpu(10 ** 9), headroom_vram=0, min_free_ram=0)
    block = probe.blocks[0].stored_bytes
    p = plan(meta_model(), path, compute_dtype="fp32", hardware=gpu(probe.other_bytes + 3 * block + 8), headroom_vram=0,
             min_free_ram=0, lookahead=0)
    assert [b.tier for b in p.blocks] == [Tier.GPU, Tier.GPU, Tier.RAM, Tier.RAM]


def test_no_pinned_ram_is_kept_back_without_a_lookahead(uneven_checkpoint):
    _, path = uneven_checkpoint
    without = uneven_plan(path, 1, resident_blocks=0, lookahead=0)
    with_two = uneven_plan(path, 1, resident_blocks=0, lookahead=2)
    assert without.ram_budget == 10 ** 9
    assert with_two.ram_budget < 10 ** 9


# -- the VRAM that is free, and the allocator ------------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_free_vram_counts_what_pytorch_holds_cached_and_unused():
    x = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    del x                                                          # back in PyTorch's cache, not given to the driver
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    driver = torch.cuda.mem_get_info()[0]
    assert cached >= 256 << 20
    assert detect_hardware().vram_free >= driver + cached - (64 << 20)    # the driver's figure moves a little between calls
    torch.cuda.empty_cache()


@pytest.fixture
def allocator(monkeypatch):
    calls = []
    monkeypatch.setattr(loader, "_allocator_set", False)
    monkeypatch.setattr(loader.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(loader.torch._C, "_accelerator_setAllocatorSettings", calls.append, raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.setattr(loader.sys, "platform", "linux")
    return calls


def test_expandable_segments_are_turned_on_once(allocator):
    loader._enable_expandable_segments()
    loader._enable_expandable_segments()
    assert allocator == ["expandable_segments:True"]


def test_expandable_segments_leave_a_configured_allocator_alone(allocator, monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")
    loader._enable_expandable_segments()
    assert allocator == []


def test_expandable_segments_can_be_turned_off(allocator, monkeypatch):
    monkeypatch.setenv("TRASH_PANDA_EXPANDABLE_SEGMENTS", "0")
    loader._enable_expandable_segments()
    assert allocator == []


def test_expandable_segments_are_not_used_on_windows(allocator, monkeypatch):
    monkeypatch.setattr(loader.sys, "platform", "win32")
    loader._enable_expandable_segments()
    assert allocator == []

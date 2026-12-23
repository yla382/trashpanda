"""fp8 weights with one scale per 128 x 128 block (`X.weight_scale_inv`): the format, the loader, the planner, the hooks."""

import pytest

torch = pytest.importorskip("torch")
if not hasattr(torch, "float8_e4m3fn"):
    pytest.skip("this torch has no float8", allow_module_level=True)
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trash_panda.common.names import check_supported, scale_key_of, weight_of_scale  # noqa: E402
from trash_panda.offload import Plan, install_offload, stream_load  # noqa: E402
from trash_panda.offload.formats import Kind, classify, expand, expand_fp8_block, is_block_scale  # noqa: E402
from trash_panda.offload.hardware import Hardware  # noqa: E402
from trash_panda.offload.planner import plan  # noqa: E402

B = 128
FP8 = torch.float8_e4m3fn
D, H = 260, 300                                  # neither is a multiple of 128: the last block of each side is cut short
BLOCKS = ["blocks.0.", "blocks.1."]


def block_quantize(w):
    """What an exporter does, written out here and not taken from the library: the scale of a block is its largest value
    over 448 and each value is divided by it. Returns (fp8 data, the scale grid, the dense weight that they expand to)."""
    n, k = w.shape
    grid = torch.empty(-(-n // B), -(-k // B))
    q = torch.empty(n, k, dtype=FP8)
    back = torch.empty(n, k)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            tile = w[i * B:(i + 1) * B, j * B:(j + 1) * B]
            grid[i, j] = tile.abs().max().clamp(min=1e-12) / 448.0
            q[i * B:(i + 1) * B, j * B:(j + 1) * B] = (tile / grid[i, j]).to(FP8)
            back[i * B:(i + 1) * B, j * B:(j + 1) * B] = q[i * B:(i + 1) * B, j * B:(j + 1) * B].float() * grid[i, j]
    return q, grid, back


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(D, H, bias=False)
        self.down = nn.Linear(H, D, bias=False)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x)))


class Wide(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Mlp() for _ in range(2))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def meta_wide():
    with torch.device("meta"):
        return Wide().eval()


def checkpoint(tmp_path, with_scale=True):
    """A block-wise fp8 file of the Wide model, and the dense model that it expands to."""
    torch.manual_seed(0)
    ref = Wide().eval()
    tensors = {}
    for key, value in ref.state_dict().items():
        q, grid, back = block_quantize(value)
        tensors[key] = q
        if with_scale:
            tensors[key + "_scale_inv"] = grid
        value.copy_(back)
    path = tmp_path / "block.safetensors"
    save_file(tensors, str(path))
    return ref, path


@pytest.mark.parametrize("shape, grid, expected", [
    ((300, 260), (3, 3), True), ((256, 384), (2, 3), True), ((300, 100), (3, 1), True),
    ((64, 64), (1, 1), False),            # one block is one scale: the per-weight path does the same
    ((32, 16), (32, 1), False),           # a scale per row
    ((300, 260), (3, 2), False), ((300,), (3,), False),
])
def test_a_block_scale_is_a_grid_of_one_scale_per_128_by_128_block(shape, grid, expected):
    assert is_block_scale(shape, grid) is expected


def test_classify_names_the_block_kind():
    assert classify(FP8, True, None, block=True) == Kind.FP8_BLOCK
    assert classify(FP8, True, None, block=False) == Kind.FP8_SCALED
    assert classify(FP8, False, None, block=False) == Kind.FP8_PLAIN


@pytest.mark.parametrize("shape", [(300, 260), (256, 384), (128, 128), (129, 500), (1000, 130)])
@pytest.mark.parametrize("chunk", [256 << 20, 1])
def test_expanding_multiplies_each_value_by_the_scale_of_its_block(shape, chunk):
    torch.manual_seed(1)
    q, grid, back = block_quantize(torch.randn(*shape))
    out = expand_fp8_block(q, grid, torch.float32, "cpu", chunk_bytes=chunk)       # chunk 1: one band of block rows at a time
    assert out.dtype == torch.float32 and torch.equal(out, back)
    assert torch.equal(expand(q, grid, torch.float32, "cpu"), back)                # expand() takes the block path itself
    assert torch.equal(expand(q, grid, torch.float32, "cpu", fused=True), back)    # and the fused switch leaves it alone


def test_a_grid_of_the_wrong_shape_is_an_error():
    q, grid, _ = block_quantize(torch.randn(300, 260))
    with pytest.raises(ValueError, match="block scale"):
        expand_fp8_block(q, grid[:2], torch.float32, "cpu")


def test_the_scale_of_a_weight_is_found_by_either_name():
    keys = {"a.weight", "a.weight_scale", "b.weight", "b.weight_scale_inv", "c.weight", "c.input_scale"}
    assert scale_key_of("a.weight", keys) == "a.weight_scale"
    assert scale_key_of("b.weight", keys) == "b.weight_scale_inv"
    assert scale_key_of("c.weight", keys) is None
    assert weight_of_scale("b.weight_scale_inv", keys) == "b.weight"
    assert weight_of_scale("a.weight_scale", keys) == "a.weight"
    assert weight_of_scale("c.input_scale", keys) is None


def test_the_check_lets_the_block_wise_format_through_and_refuses_the_rest():
    check_supported(["a.weight", "a.weight_scale_inv"], {"quant_method": "fp8", "weight_block_size": [128, 128]})
    with pytest.raises(NotImplementedError, match="fp8"):
        check_supported([], {"quant_method": "fp8", "weight_block_size": [64, 64]})
    with pytest.raises(NotImplementedError, match="fp8"):
        check_supported([], {"quant_method": "fp8"})
    with pytest.raises(NotImplementedError, match="gptq"):
        check_supported([], {"quant_method": "gptq"})


@pytest.mark.parametrize("tiers", [dict(resident=BLOCKS), dict(streamed=BLOCKS), dict(disk=BLOCKS),
                                   dict(resident=BLOCKS[:1], streamed=BLOCKS[1:])], ids=["all-gpu", "all-ram", "all-disk", "mixed"])
def test_block_wise_weights_stay_compact_and_match_the_dense_model(tmp_path, tiers):
    ref, path = checkpoint(tmp_path)
    model = meta_wide()
    report = stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", **tiers), device="cpu")
    in_memory = 2 - len(tiers.get("disk", []))
    assert report.kinds.get("fp8_block", 0) == 2 * in_memory
    handle = install_offload(model)
    x = torch.randn(3, D)
    assert torch.allclose(model(x), ref(x), atol=1e-4)
    assert torch.allclose(model(x), ref(x), atol=1e-4)                              # a second pass works too
    if "resident" in tiers or "streamed" in tiers:
        first = tiers.get("resident", tiers.get("streamed"))[0].rstrip(".")
        assert model.get_submodule(first).up.weight.dtype == FP8                    # compact again afterwards
        assert model.get_submodule(first).up.weight__scale.shape == (3, 3)
    handle.remove()


def test_a_block_wise_file_has_no_unused_tensors(tmp_path):
    from trash_panda.common.names import pair_names

    _, path = checkpoint(tmp_path)
    from trash_panda.offload.checkpoint import Checkpoint

    ck = Checkpoint(path)
    keys = list(ck.keys())
    pairing = pair_names({n: tuple(p.shape) for n, p in meta_wide().named_parameters()}, {k: tuple(ck.info(k).shape) for k in keys})
    assert pairing.unused == []


def test_the_planner_counts_the_scales_in_the_stored_size_and_expands_streamed(tmp_path):
    _, path = checkpoint(tmp_path)
    hardware = Hardware(vram_total=0, vram_free=0, ram_total=10 ** 9, ram_available=10 ** 9)
    p = plan(meta_wide(), path, compute_dtype="fp32", hardware=hardware, headroom_vram=0, min_free_ram=0, lookahead=0)
    block = p.blocks[0]
    weights = 2 * D * H
    assert block.expanded_bytes == weights * 4                                      # fp8 weights count as fp32 once expanded
    assert block.stored_bytes == weights * 1 + 2 * 9 * 4                            # fp8 data + two grids of 3 x 3 scales
    assert block.expands_streamed

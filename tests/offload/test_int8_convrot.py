"""int8_tensorwise weights (ComfyUI `comfy_quant`), with and without ConvRot: the format, the loader, the planner, the hooks."""

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from .tiny_model import Tiny, meta_model  # noqa: E402
from trash_panda.offload import Plan, install_offload, stream_load  # noqa: E402
from trash_panda.offload.formats import (  # noqa: E402
    Kind,
    QuantInfo,
    classify,
    expand,
    expand_int8,
    expanded_nbytes,
    hadamard,
    parse_comfy_quant,
    quant_info,
)
from trash_panda.offload.hardware import Hardware  # noqa: E402
from trash_panda.offload.planner import plan  # noqa: E402

ALL = [f"blocks.{i}." for i in range(4)]
GROUP = 4                                  # divides every input width of the tiny model (16 and 32)


def _base_hadamard(size):
    """Written out here, not taken from the library: the 4 x 4 base, Kronecker-multiplied, normalized."""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return h / size ** 0.5


def _quantize(w, group):
    """What the exporter does: rotate the input dimension in groups (W @ H), then row-wise symmetric int8."""
    n, k = w.shape
    if group:
        w = (w.reshape(n, k // group, group) @ _base_hadamard(group)).reshape(n, k)
    scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
    q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
    return q, scale


def _reference(q, scale, group):
    """The dense weight, by the formula alone."""
    n, k = q.shape
    w = q.float() * scale
    if group:
        w = (w.reshape(n, k // group, group) @ _base_hadamard(group)).reshape(n, k)
    return w


def _comfy_quant(**conf):
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


# -- the format ---------------------------------------------------------------------------------------------------------


def test_hadamard_is_symmetric_orthogonal_and_matches_the_definition():
    for size in (4, 16, 64):
        h = hadamard(size, "cpu")
        assert torch.allclose(h, h.T)
        assert torch.allclose(h @ h, torch.eye(size), atol=1e-6)            # its own inverse
        assert torch.allclose(h, _base_hadamard(size))


@pytest.mark.parametrize("size", [2, 3, 8, 12, 32])
def test_hadamard_needs_a_power_of_4(size):
    with pytest.raises(ValueError, match="power of 4"):
        hadamard(size, "cpu")


@pytest.mark.parametrize("group", [0, GROUP, 16])
def test_expand_int8_matches_the_formula(group):
    torch.manual_seed(0)
    q = torch.randint(-127, 128, (24, 32), dtype=torch.int8)
    scale = torch.rand(24, 1) + 0.1
    got = expand_int8(q, scale, torch.float32, "cpu", QuantInfo(group))
    assert got.dtype == torch.float32 and got.shape == q.shape
    assert torch.allclose(got, _reference(q, scale, group), atol=1e-5)


def test_expand_int8_gives_the_same_result_in_chunks():
    torch.manual_seed(1)
    q = torch.randint(-127, 128, (50, 32), dtype=torch.int8)
    scale = torch.rand(50, 1) + 0.1
    whole = expand_int8(q, scale, torch.float32, "cpu", QuantInfo(GROUP))
    chunked = expand_int8(q, scale, torch.float32, "cpu", QuantInfo(GROUP), chunk_bytes=32 * 4 * 7)   # 7 rows at a time
    assert torch.equal(whole, chunked)


def test_expand_int8_scalar_scale_and_compute_dtype():
    q = torch.randint(-127, 128, (8, 16), dtype=torch.int8)
    out = expand_int8(q, torch.tensor(0.5), torch.bfloat16, "cpu", QuantInfo(0))
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), q.float() * 0.5, atol=1e-2)


def test_expand_int8_checks_its_input():
    q = torch.zeros(4, 18, dtype=torch.int8)
    with pytest.raises(ValueError, match="multiple"):
        expand_int8(q, torch.ones(4, 1), torch.float32, "cpu", QuantInfo(16))      # 18 is not a multiple of 16
    with pytest.raises(ValueError, match="scale"):
        expand_int8(q, torch.ones(3, 1), torch.float32, "cpu", QuantInfo(0))        # 3 scales for 4 rows
    with pytest.raises(ValueError, match="needs its scale"):
        expand_int8(q, None, torch.float32, "cpu", QuantInfo(0))


def test_quantize_expand_roundtrip_stays_within_the_int8_step():
    torch.manual_seed(2)
    w = torch.randn(64, 64)
    for group in (0, 16):
        q, scale = _quantize(w, group)
        back = expand(q, scale, torch.float32, "cpu", QuantInfo(group))
        assert (back - w).abs().max() < 3 * scale.max()


def test_expand_dispatches_on_quant_and_classify_reports_the_kind():
    q = torch.randint(-127, 128, (4, 16), dtype=torch.int8)
    scale = torch.ones(4, 1)
    assert torch.equal(expand(q, scale, torch.float32, "cpu", QuantInfo(0)), q.float())
    assert classify(torch.int8, True, QuantInfo(0)) == Kind.INT8_SCALED
    assert classify(torch.bfloat16, False) == Kind.CAST                           # unchanged without `quant`


def test_expanded_nbytes_counts_a_quantized_weight_at_the_compute_dtype():
    assert expanded_nbytes((32, 16), torch.int8, torch.bfloat16) == 32 * 16 * 1             # an integer tensor as such
    assert expanded_nbytes((32, 16), torch.int8, torch.bfloat16, quantized=True) == 32 * 16 * 2


def test_comfy_quant_json():
    blob = _comfy_quant(format="int8_tensorwise", convrot=True, convrot_groupsize=256)
    assert parse_comfy_quant(blob) == {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    assert quant_info(parse_comfy_quant(blob)) == QuantInfo(256)
    assert quant_info({"format": "int8_tensorwise"}) == QuantInfo(0)                          # no rotation
    assert quant_info({"format": "int8_tensorwise", "convrot": True}) == QuantInfo(256)       # default group size
    nested = {"format": "int8_tensorwise", "params": {"convrot": True, "convrot_groupsize": 16}}
    assert quant_info(nested) == QuantInfo(16)
    assert quant_info({**nested, "convrot_groupsize": 4}) == QuantInfo(4)                     # the top level wins
    with pytest.raises(ValueError, match="power of 4"):
        quant_info({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 8})


def test_other_comfy_quant_formats_are_refused_by_name():
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quant_info({"format": "nvfp4"}, "blocks.0.lin1.weight")


# -- a checkpoint -------------------------------------------------------------------------------------------------------


def _int8_checkpoint(tmp_path, group=GROUP, fmt="int8_tensorwise", with_scale=True):
    """A tiny-model checkpoint whose block weights are int8 (+ scale + comfy_quant), and the model with the dense weights."""
    torch.manual_seed(3)
    ref = Tiny().eval()
    tensors = {}
    for k, v in ref.state_dict().items():
        if k.startswith("blocks.") and k.endswith(".weight") and v.dim() == 2:
            q, scale = _quantize(v, group)
            tensors[k] = q
            if with_scale:
                tensors[k + "_scale"] = scale
            tensors[k[: -len(".weight")] + ".comfy_quant"] = _comfy_quant(
                format=fmt, convrot=bool(group), convrot_groupsize=group or 256
            )
            v.copy_(_reference(q, scale, group))
        else:
            tensors[k] = v.clone()
    path = tmp_path / "int8.safetensors"
    save_file(tensors, str(path))
    return ref, path


@pytest.mark.parametrize("group", [GROUP, 0], ids=["convrot", "plain"])
@pytest.mark.parametrize(
    "tiers",
    [dict(resident=ALL), dict(streamed=ALL), dict(disk=ALL), dict(resident=ALL[:1], streamed=ALL[1:3], disk=ALL[3:])],
    ids=["all-gpu", "all-ram", "all-disk", "mixed"],
)
def test_int8_blocks_stay_compact_and_match_the_dense_model(tmp_path, tiers, group):
    ref, path = _int8_checkpoint(tmp_path, group)
    model = meta_model()
    report = stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", **tiers), device="cpu")
    in_memory = 4 - len(tiers.get("disk", []))                               # a disk block is not read at load time
    assert report.kinds.get("int8_scaled", 0) == 2 * in_memory               # 2 linear weights per block
    handle = install_offload(model)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-4)
    assert torch.allclose(model(x), ref(x), atol=1e-4)                       # a second pass works too
    if "resident" in tiers or "streamed" in tiers:
        first = tiers.get("resident", tiers.get("streamed"))[0]
        assert model.get_submodule(first.rstrip(".")).lin1.weight.dtype == torch.int8      # compact again afterwards
    handle.remove()


def test_int8_blocks_are_one_byte_per_weight_while_they_wait(tmp_path):
    _, path = _int8_checkpoint(tmp_path)
    model = meta_model()
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")
    weight = model.blocks[0].lin1.weight
    assert weight.dtype == torch.int8 and weight.shape == (32, 16)
    assert model.blocks[0].lin1.weight__scale.shape == (32, 1)


def test_int8_weight_outside_a_block_is_expanded_at_load(tmp_path):
    torch.manual_seed(4)
    ref = Tiny().eval()
    tensors = {k: v.clone() for k, v in ref.state_dict().items()}
    q, scale = _quantize(ref.head.weight.data.new_empty(4, 16).normal_(), GROUP)
    tensors["head.weight"], tensors["head.weight_scale"] = q, scale
    tensors["head.comfy_quant"] = _comfy_quant(format="int8_tensorwise", convrot=True, convrot_groupsize=GROUP)
    ref.head.weight.data = _reference(q, scale, GROUP)
    path = tmp_path / "head.safetensors"
    save_file(tensors, str(path))
    model = meta_model()
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")
    assert model.head.weight.dtype == torch.float32                          # outside any block: expanded when loaded
    assert torch.allclose(model.head.weight, ref.head.weight, atol=1e-5)


def test_an_unsupported_comfy_quant_format_is_refused_when_loading(tmp_path):
    _, path = _int8_checkpoint(tmp_path, fmt="nvfp4")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        stream_load(meta_model(), path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")


def test_an_int8_weight_without_a_scale_is_an_error(tmp_path):
    _, path = _int8_checkpoint(tmp_path, with_scale=False)
    with pytest.raises(RuntimeError, match="scale"):
        stream_load(meta_model(), path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")


def test_the_planner_sizes_int8_blocks_at_the_compute_dtype(tmp_path):
    _, path = _int8_checkpoint(tmp_path)
    hardware = Hardware(vram_total=0, vram_free=0, ram_total=10 ** 9, ram_available=10 ** 9)
    p = plan(meta_model(), path, compute_dtype="fp32", hardware=hardware, headroom_vram=0, min_free_ram=0, lookahead=0)
    block = p.blocks[0]
    weights = 2 * 32 * 16                                                    # lin1 + lin2
    norm = 2 * 16 * 4                                                        # the LayerNorm weight and bias, float32
    assert block.expanded_bytes == weights * 4 + norm                        # int8 weights count as fp32 once expanded
    blob = _comfy_quant(format="int8_tensorwise", convrot=True, convrot_groupsize=GROUP).numel()
    # int8 data + the two row-scale tensors + the norm + the two comfy_quant jsons (counted as tensors of the block)
    assert block.stored_bytes == weights * 1 + (32 + 16) * 4 + norm + 2 * blob
    assert block.expands_streamed

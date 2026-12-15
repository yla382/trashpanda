"""fused_matmul: an nn.Linear with a scaled fp8 weight multiplies straight from fp8 when one token is decoded.

The wiring is tested on the CPU with a stand-in for the Triton kernel; the kernel itself is tested where there is a GPU."""

import warnings

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from .test_offload import _fp8_checkpoint, needs_fp8  # noqa: E402
from .tiny_model import meta_model  # noqa: E402
from trash_panda.offload import Plan, config, fp8_matmul, install_offload, stream_load  # noqa: E402
from trash_panda.offload.formats import expand, quantize_fp8  # noqa: E402

ALL = [f"blocks.{i}." for i in range(4)]
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel needs a CUDA device")
pytestmark = needs_fp8


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.delenv("TRASH_PANDA_FUSED_MATMUL", raising=False)
    monkeypatch.setitem(fp8_matmul._state, "usable", None)
    monkeypatch.setitem(fp8_matmul._state, "warned", False)
    monkeypatch.setitem(fp8_matmul._state, "launched", False)
    monkeypatch.setitem(fp8_matmul._state, "launched_rows", False)
    monkeypatch.setattr(fp8_matmul, "_kernel", None)
    monkeypatch.setattr(fp8_matmul, "_kernel_rows", None)


@pytest.fixture
def fake_kernel(monkeypatch):
    """Usable kernels that are plain PyTorch: a list of the weights the one-row kernel was called with, and in its attribute
    `rows` a list of (weight shape, number of rows) for the kernel that takes several rows."""
    class Calls(list):
        rows = None

    calls = Calls()
    calls.rows = []

    def gemv(x, w, scale, dtype):
        assert x.dim() == 1
        calls.append(tuple(w.shape))
        return (x.float() @ (w.float() * scale.float()).t()).to(dtype)

    def gemm_rows(x, w, scale, dtype):
        assert x.dim() == 2
        calls.rows.append((tuple(w.shape), x.shape[0]))
        return (x.float() @ (w.float() * scale.float()).t()).to(dtype)

    monkeypatch.setitem(fp8_matmul._state, "usable", True)
    monkeypatch.setattr(fp8_matmul, "_kernel", gemv)
    monkeypatch.setattr(fp8_matmul, "_kernel_rows", gemm_rows)
    return calls


def loaded(tmp_path, **install):
    ref, path = _fp8_checkpoint(tmp_path, with_scale=True)
    model = meta_model()
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")
    handle = install_offload(model, **install)
    return ref, model, handle


def no_patched_forward(model):
    return not any("forward" in m.__dict__ and getattr(m.__dict__["forward"], "_trash_panda_fp8", False) for m in model.modules())


def test_the_setting_is_off_unless_it_is_asked_for(monkeypatch):
    assert config.DEFAULTS.fused_matmul is False and config.current().fused_matmul is False
    monkeypatch.setenv("TRASH_PANDA_FUSED_MATMUL", "1")
    assert config.current().fused_matmul is True


def test_one_token_goes_through_the_kernel_for_every_block_weight_and_gives_the_reference_output(tmp_path, fake_kernel):
    ref, model, handle = loaded(tmp_path, fused_matmul=True)
    x = torch.randn(1, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-5)
    assert sorted(fake_kernel) == sorted([(32, 16), (16, 32)] * 4)             # lin1 and lin2 of the four blocks
    handle.remove()


def test_without_the_flag_the_kernel_is_not_used(tmp_path, fake_kernel):
    ref, model, handle = loaded(tmp_path)
    x = torch.randn(1, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-5) and fake_kernel == []
    handle.remove()


def test_a_few_rows_of_float32_input_expand_the_weight_as_before(tmp_path, fake_kernel):
    ref, model, handle = loaded(tmp_path, fused_matmul=True)                   # the model of these tests computes in float32
    x = torch.randn(3, 16)                                                     # three sequences, one token each
    assert torch.allclose(model(x), ref(x), atol=1e-5)
    assert fake_kernel == [] and fake_kernel.rows == []                        # the kernel for rows is for 16-bit input only
    handle.remove()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a_few_rows_of_16_bit_input_go_through_the_kernel_for_several_rows(fake_kernel, dtype):
    layer = nn.Linear(16, 8, bias=False)
    q, scale = quantize_fp8(layer.weight.data)
    fp8_matmul.patch(layer, q, scale, dtype, fused_expand=False)
    x = torch.randn(3, 16).to(dtype)
    got = layer(x)
    assert got.shape == (3, 8) and fake_kernel == [] and fake_kernel.rows == [((8, 16), 3)]
    assert layer(torch.randn(fp8_matmul.MAX_ROWS + 1, 16).to(dtype)).shape == (fp8_matmul.MAX_ROWS + 1, 8)
    assert fake_kernel.rows == [((8, 16), 3)]                                  # more rows than the kernel takes: expanded


def test_more_rows_than_the_kernel_takes_expand_the_weight_as_before(tmp_path, fake_kernel):
    ref, model, handle = loaded(tmp_path, fused_matmul=True)
    x = torch.randn(fp8_matmul.MAX_ROWS + 1, 16)                               # a prompt, not tokens
    assert torch.allclose(model(x), ref(x), atol=1e-5)
    assert fake_kernel == [] and fake_kernel.rows == []
    handle.remove()


def test_the_layers_get_their_own_forward_and_their_compact_weights_back_after_the_block_runs(tmp_path, fake_kernel):
    ref, model, handle = loaded(tmp_path, fused_matmul=True)
    model(torch.randn(1, 16))
    assert no_patched_forward(model)
    assert model.blocks[0].lin1.weight.dtype == torch.float8_e4m3fn            # compact again
    handle.remove()


def test_the_final_pass_and_removing_the_handle_leave_no_patched_forward(tmp_path, fake_kernel):
    ref, model, handle = loaded(tmp_path, fused_matmul=True)
    handle.final_pass()
    model(torch.randn(1, 16))
    assert no_patched_forward(model)
    handle.remove()
    assert no_patched_forward(model)


def test_a_kernel_that_fails_warns_once_gives_the_right_output_and_is_not_tried_again(tmp_path, monkeypatch):
    calls = []

    def broken(x, w, scale, dtype):
        calls.append(1)
        raise RuntimeError("no C compiler found")

    monkeypatch.setitem(fp8_matmul._state, "usable", True)
    monkeypatch.setattr(fp8_matmul, "_kernel", broken)
    ref, model, handle = loaded(tmp_path, fused_matmul=True)
    x = torch.randn(1, 16)
    with pytest.warns(UserWarning, match="fp8 kernel could not be used .*no C compiler found"):
        out = model(x)
    assert torch.allclose(out, ref(x), atol=1e-5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.allclose(model(x), ref(x), atol=1e-5)                     # said once: a second warning would fail here
    assert len(calls) == 1 and fp8_matmul._state["usable"] is False
    handle.remove()


def test_a_machine_that_cannot_run_the_kernel_expands_as_usual_without_a_warning(tmp_path, monkeypatch):
    monkeypatch.setitem(fp8_matmul._state, "usable", False)
    ref, model, handle = loaded(tmp_path, fused_matmul=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = torch.randn(1, 16)
        assert torch.allclose(model(x), ref(x), atol=1e-5)
    handle.remove()


def test_the_bias_is_added_to_the_product(fake_kernel, monkeypatch):
    torch.manual_seed(0)
    layer = nn.Linear(16, 8, bias=True)
    q, scale = quantize_fp8(layer.weight.data)
    fp8_matmul.patch(layer, q, scale, torch.float32, fused_expand=False)
    x = torch.randn(1, 16)
    expected = F.linear(x, expand(q, scale, torch.float32, "cpu"), layer.bias)
    assert torch.allclose(layer(x), expected, atol=1e-5) and fake_kernel == [(8, 16)]
    assert layer(torch.randn(2, 5, 16)).shape == (2, 5, 8)                    # other shapes still work (expanded: float32 input)
    assert layer(torch.randn(4, 9, 16)).shape == (4, 9, 8)
    fp8_matmul.unpatch(layer)
    assert "forward" not in layer.__dict__


def test_a_token_of_a_batch_keeps_its_shape(fake_kernel):
    layer = nn.Linear(16, 8, bias=False)
    q, scale = quantize_fp8(layer.weight.data)
    fp8_matmul.patch(layer, q, scale, torch.float32, fused_expand=False)
    assert layer(torch.randn(1, 1, 16)).shape == (1, 1, 8) and layer(torch.randn(16)).shape == (8,)
    assert layer(torch.randn(1, 3, 16)).shape == (1, 3, 8) and fake_kernel == [(8, 16)] * 2
    assert fake_kernel.rows == []                                                                       # three rows of float32: expanded


def test_which_weights_are_handled(monkeypatch):
    monkeypatch.setitem(fp8_matmul._state, "usable", True)
    q, scale = quantize_fp8(torch.randn(8, 16))
    lin = nn.Linear(16, 8)
    assert fp8_matmul.wants(lin, "weight", True, q, scale, None)
    assert not fp8_matmul.wants(lin, "weight", True, q, None, None)                         # fp8 without a scale
    assert not fp8_matmul.wants(lin, "bias", True, q, scale, None)
    assert not fp8_matmul.wants(lin, "weight", True, q, scale, object())                    # an int8 weight
    assert not fp8_matmul.wants(lin, "weight", True, q.to(torch.float32), scale, None)      # not fp8
    assert not fp8_matmul.wants(nn.Embedding(8, 16), "weight", True, q, scale, None)        # not a Linear
    assert not fp8_matmul.wants(lin, "weight", True, q, scale.repeat(8), None)              # a scale for each row
    assert not fp8_matmul.wants(lin, "weight", False, q, scale, None)                       # a buffer
    monkeypatch.setitem(fp8_matmul._state, "usable", False)
    assert not fp8_matmul.wants(lin, "weight", True, q, scale, None)


@needs_cuda
@pytest.mark.filterwarnings("ignore:TRITON_DEFAULT_FP_FUSION")                   # Triton's own notice, from calling the kernel directly
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(64, 128), (1001, 4096), (4096, 1000), (1024, 12288)])
def test_the_real_kernel_matches_a_float32_product(shape, dtype):
    from trash_panda.offload.fp8_kernel import gemv

    torch.manual_seed(0)
    n, k = shape
    q, scale = quantize_fp8(torch.randn(n, k, device="cuda") * 0.02)
    scale = scale.float().reshape(1).cuda()
    x = torch.randn(k, device="cuda", dtype=dtype)
    got = gemv(x, q, scale, dtype).float()
    ref = x.float() @ (q.float() * scale).t()
    assert got.shape == (n,)
    assert ((got - ref).abs() / ref.abs().max()).max() < 1e-2                  # the rounding of the output dtype and nothing more


@needs_cuda
def test_the_real_kernel_runs_a_patched_layer_and_agrees_with_the_expanded_path():
    torch.manual_seed(1)
    layer = nn.Linear(4096, 1024, bias=True).cuda().to(torch.bfloat16)
    q, scale = quantize_fp8(layer.weight.data.float())
    fp8_matmul._state["usable"] = None
    assert fp8_matmul.available()
    fp8_matmul.patch(layer, q, scale, torch.bfloat16, fused_expand=False)
    x = torch.randn(1, 4096, device="cuda", dtype=torch.bfloat16)
    fused = layer(x).float()
    expanded = F.linear(x, expand(q, scale, torch.bfloat16, "cuda"), layer.bias).float()
    assert fp8_matmul._state["usable"] is True                                 # the kernel ran: this was not the fallback
    assert ((fused - expanded).abs() / expanded.abs().max()).max() < 1e-2


@needs_cuda
@pytest.mark.filterwarnings("ignore:TRITON_DEFAULT_FP_FUSION")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 2, 3, 8, 16])
@pytest.mark.parametrize("shape", [(64, 128), (1001, 4096), (4096, 1000), (1024, 12288)])
def test_the_real_kernel_for_several_rows_matches_a_float32_product(shape, rows, dtype):
    from trash_panda.offload.fp8_kernel import gemm_rows

    torch.manual_seed(0)
    n, k = shape
    q, scale = quantize_fp8(torch.randn(n, k, device="cuda") * 0.02)
    scale = scale.float().reshape(1).cuda()
    x = torch.randn(rows, k, device="cuda", dtype=dtype)
    got = gemm_rows(x, q, scale, dtype).float()
    ref = x.float() @ (q.float() * scale).t()
    assert got.shape == (rows, n)
    assert ((got - ref).abs() / ref.abs().max()).max() < 1e-2


@needs_cuda
def test_the_real_kernel_runs_a_patched_layer_on_a_batch_of_tokens_like_the_expanded_path():
    torch.manual_seed(2)
    layer = nn.Linear(4096, 1024, bias=True).cuda().to(torch.bfloat16)
    q, scale = quantize_fp8(layer.weight.data.float())
    fp8_matmul._state["usable"] = None
    assert fp8_matmul.available()
    fp8_matmul.patch(layer, q, scale, torch.bfloat16, fused_expand=False)
    x = torch.randn(5, 1, 4096, device="cuda", dtype=torch.bfloat16)            # five sequences, one token each
    fused = layer(x).float()
    expanded = F.linear(x, expand(q, scale, torch.bfloat16, "cuda"), layer.bias).float()
    assert fused.shape == (5, 1, 1024) and fp8_matmul._state["usable"] is True
    assert ((fused - expanded).abs() / expanded.abs().max()).max() < 1e-2

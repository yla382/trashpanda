"""fused_expand: scaled fp8 weights expanded in one GPU kernel, and what happens where that cannot be done."""

import pytest

torch = pytest.importorskip("torch")

from .test_offload import _fp8_checkpoint, needs_fp8  # noqa: E402
from .tiny_model import meta_model  # noqa: E402
from trash_panda.offload import Plan, config, formats, install_offload, stream_load  # noqa: E402

ALL = [f"blocks.{i}." for i in range(4)]
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernel needs a CUDA device")
pytestmark = needs_fp8


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.delenv("TRASH_PANDA_FUSED_EXPAND", raising=False)
    monkeypatch.setattr(formats, "_fused_fns", {})
    monkeypatch.setattr(formats, "_fused_warned", False)
    monkeypatch.setattr(formats, "_fused_seen", set())


def weight():
    torch.manual_seed(0)
    q, scale = formats.quantize_fp8(torch.randn(64, 32) * 0.02)
    return q, scale


def test_the_setting_is_off_unless_it_is_asked_for(monkeypatch):
    assert config.DEFAULTS.fused_expand is False and config.current().fused_expand is False
    monkeypatch.setenv("TRASH_PANDA_FUSED_EXPAND", "1")
    assert config.current().fused_expand is True


def test_on_the_cpu_fused_changes_nothing():
    q, scale = weight()
    plain = formats.expand(q, scale, torch.bfloat16, "cpu")
    assert torch.equal(formats.expand(q, scale, torch.bfloat16, "cpu", fused=True), plain)


def test_other_weights_are_not_touched_by_fused():
    w = torch.randn(8, 8)
    assert torch.equal(formats.expand(w, None, torch.bfloat16, "cpu", fused=True), w.to(torch.bfloat16))
    q, _ = weight()
    assert torch.equal(formats.expand(q, None, torch.bfloat16, "cpu", fused=True), q.to(torch.bfloat16))     # fp8 without a scale


def test_without_a_compiler_the_two_pass_expansion_is_used_with_one_warning(monkeypatch):
    monkeypatch.setattr(formats, "_fused_function", lambda dtype: None)
    q, scale = weight()
    plain = formats.expand(q, scale, torch.bfloat16, "cpu")
    with pytest.warns(UserWarning, match="fused_expand is on, but this machine cannot compile it"):
        out = formats.expand_fp8_fused(q, scale, torch.bfloat16)
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert ((out.float() - plain.float()).abs() / (plain.float().abs() + 1e-6)).max() < 1e-2     # the rounding of bf16, no more
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        formats.expand_fp8_fused(q, scale, torch.bfloat16)                                       # said once: a second warning would fail here


def test_a_compile_that_fails_when_it_is_used_falls_back_once_and_is_not_tried_again(monkeypatch):
    calls = []

    def broken(raw, scale):
        calls.append(1)
        raise RuntimeError("no C compiler found")

    monkeypatch.setattr(formats, "_fused_fns", {torch.bfloat16: broken})
    q, scale = weight()
    with pytest.warns(UserWarning, match="compiling it failed .*no C compiler found"):
        formats.expand_fp8_fused(q, scale, torch.bfloat16)
    formats.expand_fp8_fused(q, scale, torch.bfloat16)
    assert len(calls) == 1 and formats._fused_fns[torch.bfloat16] is None


def test_no_cuda_means_no_compiled_function(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert formats._fused_function(torch.bfloat16) is None


def test_the_fused_flag_reaches_the_expansion_of_every_block(tmp_path, monkeypatch):
    ref, path = _fp8_checkpoint(tmp_path, with_scale=True)
    seen = []
    from trash_panda.offload import hooks
    real = hooks.expand
    monkeypatch.setattr(hooks, "expand", lambda *args: seen.append(args[-1]) or real(*args))
    model = meta_model()
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")
    install_offload(model, fused_expand=True)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-5)
    assert seen and set(seen) == {True}
    seen.clear()
    model2 = meta_model()
    stream_load(model2, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu")
    install_offload(model2)
    model2(x)
    assert seen and set(seen) == {False}


@needs_cuda
def test_on_a_gpu_the_compiled_kernel_gives_exactly_the_plain_values():
    q, scale = weight()
    q, scale = q.cuda(), scale.cuda()
    plain = formats.expand(q, scale, torch.bfloat16, "cuda")
    fused = formats.expand(q, scale, torch.bfloat16, "cuda", fused=True)
    assert formats._fused_fns[torch.bfloat16] is not None                    # it compiled: this was not the fallback
    assert torch.equal(fused, plain)
    scale_rows = (torch.rand(64, 1) + 0.5).cuda()                            # a scale for each row, another shape
    assert torch.equal(formats.expand(q, scale_rows, torch.bfloat16, "cuda", fused=True),
                       formats.expand(q, scale_rows, torch.bfloat16, "cuda"))

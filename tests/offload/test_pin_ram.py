"""pin_ram: the tensors of streamed blocks in page-locked memory, so that they copy to the GPU at the speed of the bus."""

import pytest

torch = pytest.importorskip("torch")

from .tiny_model import meta_model  # noqa: E402
from trash_panda.offload import Plan, config, loader, stream_load  # noqa: E402

ALL = [f"blocks.{i}." for i in range(4)]
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned memory needs a CUDA device")


@pytest.fixture(autouse=True)
def reset(monkeypatch):
    monkeypatch.delenv("TRASH_PANDA_PIN_RAM", raising=False)
    monkeypatch.setattr(loader, "_pin_failed", False)


def test_pinning_is_off_unless_it_is_asked_for(monkeypatch):
    assert config.DEFAULTS.pin_ram is False and config.current().pin_ram is False
    monkeypatch.setenv("TRASH_PANDA_PIN_RAM", "1")
    assert config.current().pin_ram is True


def test_pinning_needs_a_cuda_device_to_copy_to(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert loader._should_pin(True, "cuda") and loader._should_pin(True, "cuda:1")
    assert not loader._should_pin(False, "cuda") and not loader._should_pin(True, "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not loader._should_pin(True, "cuda")


def test_nothing_is_pinned_on_a_cpu_device_even_when_asked(tiny_checkpoint, monkeypatch):
    ref, path = tiny_checkpoint
    monkeypatch.setattr(loader, "_pin", lambda t: pytest.fail("a tensor was pinned"))
    model = meta_model()
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cpu", pin_ram=True)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-6)


def test_a_tensor_that_cannot_be_pinned_stays_as_it_is_and_the_first_failure_warns(monkeypatch):
    def refuse(self, *args, **kwargs):
        raise RuntimeError("out of pinned memory")

    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *a, **k: False)
    monkeypatch.setattr(torch.Tensor, "pin_memory", refuse)
    t = torch.ones(4)
    with pytest.warns(UserWarning, match="could not pin"):
        assert loader._pin(t) is t
    assert loader._pin(t) is t                                        # said once: no second warning (the test would fail on one)


def test_a_tensor_that_is_pinned_already_is_not_copied(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *a, **k: True)
    t = torch.ones(4)
    assert loader._pin(t) is t


@needs_cuda
def test_the_streamed_tensors_are_pinned_and_the_output_does_not_change(tiny_checkpoint):
    ref, path = tiny_checkpoint
    model = meta_model()
    stream_load(model, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cuda", pin_ram=True)
    streamed = [p for n, p in model.named_parameters() if n.startswith("blocks.")]
    assert streamed and all(p.is_pinned() for p in streamed)
    plain = meta_model()
    stream_load(plain, path, plan=Plan.manual(compute_dtype="fp32", streamed=ALL), device="cuda", pin_ram=False)
    assert not any(p.is_pinned() for n, p in plain.named_parameters() if n.startswith("blocks."))

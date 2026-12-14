"""TrashPandaModel hands pin_ram to stream_load."""

import pytest

torch = pytest.importorskip("torch")

from trash_panda.transformers import TrashPandaModel, model as model_module  # noqa: E402
from . import fakes  # noqa: E402
from .test_model import CPU, FakeLM, reference, save  # noqa: E402


@pytest.fixture(autouse=True)
def stand_in(monkeypatch):
    return fakes.install(monkeypatch)


def passed_to_stream_load(monkeypatch, tmp_path, **kw):
    seen = {}
    real = model_module.stream_load

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(model_module, "stream_load", spy)
    TrashPandaModel.from_pretrained(FakeLM, save(reference(FakeLM), tmp_path), **{**CPU, **kw})
    return seen


def test_pin_ram_goes_to_stream_load(monkeypatch, tmp_path):
    assert passed_to_stream_load(monkeypatch, tmp_path, pin_ram=True)["pin_ram"] is True


def test_without_it_stream_load_gets_none_and_so_the_setting_decides(monkeypatch, tmp_path):
    assert passed_to_stream_load(monkeypatch, tmp_path)["pin_ram"] is None


def test_fused_expand_goes_to_install_offload(monkeypatch, tmp_path):
    seen = {}
    real = model_module.install_offload

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(model_module, "install_offload", spy)
    TrashPandaModel.from_pretrained(FakeLM, save(reference(FakeLM), tmp_path), **{**CPU, "fused_expand": True})
    assert seen["fused_expand"] is True

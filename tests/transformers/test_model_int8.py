"""ComfyUI int8_tensorwise files (with and without ConvRot) are read by TrashPandaModel and by the staged components of a
diffusers pipeline: the refusal of `.comfy_quant` is gone, the extra tensors of an int8 weight are not reported, and the
output is that of the dense model that the file expands to."""

import json
import sys

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from ..offload.tiny_model import Tiny  # noqa: E402
from . import fakes  # noqa: E402
from .test_model import CPU, FakeLM  # noqa: E402
from trash_panda.transformers import TrashPandaModel  # noqa: E402

GROUP = 4                                  # divides every input width of the tiny model (16 and 32)


@pytest.fixture(autouse=True)
def stand_in(monkeypatch):
    return fakes.install(monkeypatch)


def _hadamard(size):
    """Written out here, not taken from the library: the 4 x 4 base, Kronecker-multiplied, normalized."""
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return h / size ** 0.5


def _quantize(w, group):
    """What an exporter does: rotate the input dimension in groups (W @ H), then symmetric int8 with a scale per row.
    Returns (int8 data, scale, the dense weight that they expand to)."""
    n, k = w.shape
    r = (w.reshape(n, k // group, group) @ _hadamard(group)).reshape(n, k) if group else w
    scale = (r.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
    q = torch.round(r / scale).clamp(-127, 127).to(torch.int8)
    back = q.float() * scale
    if group:
        back = (back.reshape(n, k // group, group) @ _hadamard(group)).reshape(n, k)
    return q, scale, back


def _json(**conf):
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


def int8_folder(folder, group=GROUP, rename=lambda key: key, fmt="int8_tensorwise", nested=False):
    """A FakeLM folder whose block linears are int8 (+ scale + comfy_quant). Returns the dense model that it expands to."""
    torch.manual_seed(0)
    ref = FakeLM().eval()
    conf = {"format": fmt, "params": {"convrot": bool(group), "convrot_groupsize": group or 256}} if nested else \
        {"format": fmt, "convrot": bool(group), "convrot_groupsize": group or 256}
    tensors = {}
    for key, value in ref.state_dict().items():
        if ".blocks." in key and key.endswith(".weight") and value.dim() == 2:
            q, scale, back = _quantize(value, group)
            tensors[rename(key)], tensors[rename(key) + "_scale"] = q, scale
            tensors[rename(key[: -len(".weight")]) + ".comfy_quant"] = _json(**conf)
            value.copy_(back)
        else:
            tensors[rename(key)] = value.clone().contiguous()
    save_file(tensors, str(folder / "model.safetensors"))
    return ref


@pytest.mark.parametrize("group", [GROUP, 0], ids=["convrot", "plain"])
def test_an_int8_file_gives_the_output_of_the_dense_model_and_reports_nothing_unused(tmp_path, group):
    ref = int8_folder(tmp_path, group)
    model = TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-4)
    assert torch.allclose(model(x), ref(x), atol=1e-4)                       # a second pass
    assert model.trash_panda.report.kinds.get("int8_scaled", 0) > 0
    assert model.trash_panda.pairing.unused == []
    assert "fill nothing" not in model.trash_panda.pairing.summary()


def test_the_options_in_a_nested_params_object_are_read(tmp_path):
    ref = int8_folder(tmp_path, nested=True)
    model = TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-4)


def test_an_int8_file_under_a_prefix_that_the_library_takes_off_is_paired(tmp_path, monkeypatch):
    fakes.install(monkeypatch, rules=[fakes.Renaming("text_model.", "")])
    ref = int8_folder(tmp_path, rename=lambda key: "text_model." + key)
    model = TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-4)
    assert model.trash_panda.pairing.unused == []


def test_an_int8_file_streams_with_the_blocks_in_ram(tmp_path):
    ref = int8_folder(tmp_path)
    model = TrashPandaModel.from_pretrained(FakeLM, tmp_path, **{**CPU, "resident_blocks": 0})
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-4)
    first = model.net.blocks[0].lin1
    assert first.weight.dtype == torch.int8 and first.weight__scale.shape == (32, 1)      # compact again after the pass


def test_another_comfy_format_is_still_refused_by_name(tmp_path):
    int8_folder(tmp_path, fmt="nvfp4")
    with pytest.raises(NotImplementedError, match="nvfp4"):
        TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)


def test_a_pipeline_prepares_an_int8_component_without_refusing_it(tmp_path):
    from trash_panda.diffusers.pipeline import staged_components

    sys.modules["transformers"].FakeLM = FakeLM                                      # the class that model_index.json names
    (tmp_path / "text_encoder").mkdir()
    int8_folder(tmp_path / "text_encoder")
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "Pipe", "text_encoder": ["transformers", "FakeLM"]}))

    class Pipe:
        model_cpu_offload_seq = "text_encoder"

    component = staged_components(Pipe, tmp_path, device="cpu", compute_dtype="fp32")["text_encoder"]
    assert all(p.is_meta for p in component.module.parameters())                         # nothing was loaded
    assert component.path == tmp_path / "text_encoder" / "model.safetensors"

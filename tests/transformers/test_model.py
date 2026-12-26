"""TrashPandaModel with a stand-in for transformers: a model that is built from a config, its weights read from a folder."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from ..offload.tiny_model import Block, Tiny  # noqa: E402
from . import fakes  # noqa: E402
from trash_panda.offload.hardware import Hardware  # noqa: E402
from trash_panda.transformers import TrashPandaModel  # noqa: E402
from trash_panda.common.names import NameMismatch  # noqa: E402

HARDWARE = Hardware(vram_total=0, vram_free=0, ram_total=16 * 10 ** 9, ram_available=10 ** 10)
CPU = dict(compute_dtype="fp32", device="cpu", hardware=HARDWARE, min_free_ram=0, max_vram="1GB", max_ram="1GB",
           resident_blocks=2)


class FakeLM(nn.Module):
    """Tiny plus a buffer that is worked out when the model is built and is never in a file (a rotary table)."""

    base_model_prefix = ""

    @classmethod
    def _from_config(cls, config):
        return cls()

    def __init__(self):
        super().__init__()
        self.net = Tiny()
        self.register_buffer("scale", torch.full((1,), 2.0), persistent=False)

    def forward(self, x):
        return self.net(x) * self.scale


class FakeTied(nn.Module):
    """An embedding that the output layer shares, with blocks between them, as in a language model."""

    base_model_prefix = ""

    @classmethod
    def _from_config(cls, config):
        return cls()

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 16)
        self.blocks = nn.ModuleList(Block(16) for _ in range(3))
        self.head = nn.Linear(16, 10, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


@pytest.fixture(autouse=True)
def stand_in(monkeypatch):
    return fakes.install(monkeypatch)


def reference(cls, seed=0):
    torch.manual_seed(seed)
    return cls().eval()


def save(model, folder, rename=lambda key: key, drop=()):
    state = {rename(k): v.clone().contiguous() for k, v in model.state_dict().items() if k not in drop}   # a tied weight twice
    save_file(state, str(folder / "model.safetensors"))
    return folder


def test_a_model_with_the_names_of_its_file_gives_the_reference_output_and_gives_its_memory_back(tmp_path, capsys):
    ref = reference(FakeLM)
    model = TrashPandaModel.from_pretrained(FakeLM, save(ref, tmp_path), **CPU)
    x = torch.randn(3, 16)
    assert isinstance(model, FakeLM) and torch.allclose(model(x), ref(x), atol=1e-5)
    assert torch.allclose(model(x), ref(x), atol=1e-5)                       # and again
    assert model.dtype == torch.float32 and model.device == torch.device("cpu")
    assert model.trash_panda.pairing.renamed == {} and "tensors paired" not in capsys.readouterr().out
    model.trash_panda.release()
    assert all(p.is_meta for p in model.parameters())


def test_a_buffer_that_the_file_does_not_have_keeps_the_value_that_the_model_made(tmp_path):
    model = TrashPandaModel.from_pretrained(FakeLM, save(reference(FakeLM), tmp_path), **CPU)
    assert torch.equal(model.scale, torch.full((1,), 2.0)) and not model.scale.is_meta


def test_a_file_with_a_prefix_that_the_library_takes_off_is_paired_and_the_renames_are_said(tmp_path, monkeypatch, capsys):
    fakes.install(monkeypatch, rules=[fakes.Renaming("text_model.", "")])
    ref = reference(FakeLM)
    model = TrashPandaModel.from_pretrained(FakeLM, save(ref, tmp_path, rename=lambda k: "text_model." + k), **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-5)
    assert len(model.trash_panda.pairing.renamed) == len(ref.state_dict())
    assert "FakeLM:" in capsys.readouterr().out


def test_a_file_with_a_prefix_is_paired_without_the_rules_of_the_library_too(tmp_path):
    ref = reference(FakeLM)
    model = TrashPandaModel.from_pretrained(FakeLM, save(ref, tmp_path, rename=lambda k: "text_model." + k), **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-5)


def test_the_callers_key_map_pairs_names_that_nothing_else_can(tmp_path):
    ref = reference(FakeLM)
    save(ref, tmp_path, rename=lambda k: k.replace("lin1", "fc1"))
    with pytest.raises(NameMismatch, match="not in the file"):
        TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)
    model = TrashPandaModel.from_pretrained(FakeLM, tmp_path, key_map=lambda key: key.replace("fc1", "lin1"), **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(model(x), ref(x), atol=1e-5)


def test_a_tensor_of_another_shape_is_refused_before_anything_is_loaded(tmp_path):
    ref = reference(FakeLM)
    ref.net.embed.weight.data = torch.zeros(16, 3)
    with pytest.raises(NameMismatch, match="another shape"):
        TrashPandaModel.from_pretrained(FakeLM, save(ref, tmp_path), **CPU)


def test_a_tensor_that_the_library_would_convert_with_an_operation_that_is_not_applied_is_refused(tmp_path, monkeypatch):
    fakes.install(monkeypatch, rules=[fakes.Converter("net.qkv.", "net.embed.")])        # as when a layer is saved fused
    saved = save(reference(FakeLM), tmp_path, rename=lambda key: key.replace("net.embed.", "net.qkv."))
    with pytest.raises(NotImplementedError, match=r"'net\.embed\.(weight|bias)' is made by a conversion.*PermuteForRope"):
        TrashPandaModel.from_pretrained(FakeLM, saved, **CPU)


def test_a_quantized_model_is_refused_with_a_message(tmp_path, monkeypatch):
    fakes.install(monkeypatch, quantization_config={"quant_method": "gptq"})
    with pytest.raises(NotImplementedError, match="gptq"):
        TrashPandaModel.from_pretrained(FakeLM, save(reference(FakeLM), tmp_path), **CPU)


def test_weights_in_a_format_that_is_not_read_are_refused(tmp_path):
    save_file({"net.embed.weight": torch.zeros(16, 16), "net.embed.qweight": torch.zeros(1)},
              str(tmp_path / "model.safetensors"))
    with pytest.raises(NotImplementedError, match="qweight"):
        TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)


# -- tied weights

def test_a_tied_weight_that_the_file_holds_once_fills_both_names(tmp_path):
    ref = reference(FakeTied)
    model = TrashPandaModel.from_pretrained(FakeTied, save(ref, tmp_path, drop=("head.weight",)), **CPU)
    ids = torch.tensor([[1, 2, 3]])
    assert model.head.weight is model.embed.weight and not model.embed.weight.is_meta
    assert torch.allclose(model(ids), ref(ids), atol=1e-5)


def test_a_tied_weight_that_the_file_holds_under_the_other_name_only_is_found(tmp_path):
    ref = reference(FakeTied)
    save_file({("head.weight" if k == "embed.weight" else k): v.contiguous() for k, v in ref.state_dict().items()
               if k != "head.weight"}, str(tmp_path / "model.safetensors"))
    model = TrashPandaModel.from_pretrained(FakeTied, tmp_path, **CPU)
    ids = torch.tensor([[1, 2, 3]])
    assert torch.allclose(model(ids), ref(ids), atol=1e-5)
    assert model.trash_panda.pairing.renamed == {"head.weight": "embed.weight"}


def test_a_tied_weight_that_the_file_holds_twice_is_used_once(tmp_path):
    ref = reference(FakeTied)
    model = TrashPandaModel.from_pretrained(FakeTied, save(ref, tmp_path), **CPU)
    ids = torch.tensor([[1, 2, 3]])
    assert torch.allclose(model(ids), ref(ids), atol=1e-5) and model.trash_panda.pairing.unused == ["head.weight"]


# -- the source and the options

def test_a_folder_without_weights_is_an_error_that_says_what_was_looked_for(tmp_path):
    with pytest.raises(FileNotFoundError, match="model"):
        TrashPandaModel.from_pretrained(FakeLM, tmp_path, **CPU)



# -- the two phases

def test_prepare_builds_and_pairs_without_reading_weights_and_load_reads_them(tmp_path):
    ref = reference(FakeLM)
    prepared = TrashPandaModel.prepare(FakeLM, save(ref, tmp_path), compute_dtype="fp32", device="cpu")
    assert all(p.is_meta for p in prepared.model.parameters())                         # nothing was read
    assert prepared.kept == ["scale"] and prepared.key_map is None and prepared.pairing.renamed == {}
    assert prepared.dtype == torch.float32 and prepared.model.device == torch.device("cpu")
    options = {k: v for k, v in CPU.items() if k not in ("compute_dtype", "device")}
    model = TrashPandaModel.load(prepared, **options)
    x = torch.randn(3, 16)
    assert model is prepared.model and torch.allclose(model(x), ref(x), atol=1e-5)


def test_prepare_takes_the_weight_file_that_the_caller_found(tmp_path):
    ref = reference(FakeLM)
    save(ref, tmp_path)
    (tmp_path / "other").mkdir()
    save_file({k: v.clone().contiguous() for k, v in ref.state_dict().items()}, str(tmp_path / "other" / "weights.safetensors"))
    prepared = TrashPandaModel.prepare(FakeLM, tmp_path, weights=tmp_path / "other" / "weights.safetensors",
                                       compute_dtype="fp32", device="cpu")
    assert prepared.path == tmp_path / "other" / "weights.safetensors"


def test_a_pipeline_prepares_its_transformers_components_with_the_wrapper_and_loads_them_itself(tmp_path, monkeypatch):
    import json
    import sys

    from trash_panda.diffusers.pipeline import staged_components

    sys.modules["transformers"].FakeLM = FakeLM                                      # the class that model_index.json names
    ref = reference(FakeLM)
    (tmp_path / "text_encoder").mkdir()
    save(ref, tmp_path / "text_encoder", rename=lambda key: "text_model." + key)         # as an older version saved it
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "Pipe", "text_encoder": ["transformers", "FakeLM"]}))

    class Pipe:
        model_cpu_offload_seq = "text_encoder"

    components = staged_components(Pipe, tmp_path, device="cpu", compute_dtype="fp32")
    component = components["text_encoder"]
    assert all(p.is_meta for p in component.module.parameters())                         # nothing was loaded
    assert component.kept == ["scale"] and component.ties == []
    assert component.key_map and all(key.startswith("text_model.") for key in component.key_map)
    assert component.module.device == torch.device("cpu") and component.module.dtype == torch.float32

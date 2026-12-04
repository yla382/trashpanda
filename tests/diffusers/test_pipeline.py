"""TrashPandaPipeline with a stand-in for a diffusers pipeline and for the libraries it loads its components from."""

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from .models import Model  # noqa: E402
from trash_panda.diffusers import TrashPandaPipeline  # noqa: E402
from trash_panda.diffusers import hub as hub_module  # noqa: E402
from trash_panda.diffusers.pipeline import StagedPipelineMixin, staged_components  # noqa: E402
from trash_panda.offload.hardware import Hardware  # noqa: E402

stage_module = importlib.import_module("trash_panda.offload.stage")

HARDWARE = Hardware(vram_total=0, vram_free=0, ram_total=16 * 10 ** 9, ram_available=10 ** 10)
PLAN = dict(hardware=HARDWARE, min_free_ram=0, max_vram="1GB", max_ram="1GB", resident_blocks=2)
STAGED = ("text_encoder", "unet", "vae")
CPU = dict(compute_dtype="fp32", device="cpu")


def _cuda(available):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available), nn=torch.nn)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Run on the CPU whatever the machine has, with no CUDA seen by stage(), and nothing remembered at the start."""
    real = stage_module.stream_load
    monkeypatch.setattr(stage_module, "stream_load", lambda model, path, plan, **kw: real(model, path, plan=plan, device="cpu", **kw))
    monkeypatch.setattr(stage_module, "torch", _cuda(False))
    monkeypatch.setattr(stage_module, "_activations", {})


# -- the stand-ins: a library with a diffusers style model, a transformers style model and parts that are not models

def _config(folder):
    return json.loads((Path(folder) / "config.json").read_text())


class Unet(Model):
    @classmethod
    def load_config(cls, folder):
        return _config(folder)

    @classmethod
    def from_config(cls, config):
        module = cls()
        module.config = SimpleNamespace(**config)
        return module


Vae = type("Vae", (Unet,), {})


class TextEncoder(Model):
    class config_class:
        @staticmethod
        def from_pretrained(folder):
            return SimpleNamespace(**_config(folder))

    @classmethod
    def _from_config(cls, config):
        module = cls()
        module.config = config
        return module


class Scheduler:
    pass


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))


def run(text_encoder, unet, vae, x):
    """The three models in turn. Each gives 4 numbers for 16 in, so what one gives the next is its mean."""
    a = text_encoder(x)
    b = unet(x + a.mean())
    return vae.decode(x + b.mean())


class FakePipeline:
    """What the tests need of a diffusers pipeline: from_pretrained() that uses the components it is given, components,
    a call that runs them in turn, and a to()."""

    model_cpu_offload_seq = "text_encoder->unet->vae"

    def __init__(self, text_encoder, unet, vae, scheduler, image_encoder):
        self.text_encoder, self.unet, self.vae, self.scheduler, self.image_encoder = text_encoder, unet, vae, scheduler, image_encoder
        self.scale = vae.config.scale                       # read when the pipeline is made, as vae_scale_factor is

    @classmethod
    def from_pretrained(cls, folder, **kwargs):
        index = json.loads((Path(folder) / "model_index.json").read_text())
        parts, loaded = {}, []
        for name, entry in index.items():
            if name.startswith("_"):
                continue
            if name in kwargs:
                parts[name] = kwargs.pop(name)
            else:
                klass = getattr(sys.modules["tplib"], entry[1])
                assert not issubclass(klass, Model), f"{name} should have been staged, not loaded the normal way"
                parts[name] = klass()
                loaded.append(name)
        pipe = cls(**parts)
        pipe.loaded_normally, pipe.arguments = loaded, kwargs
        return pipe

    @property
    def components(self):
        return {n: getattr(self, n) for n in ("text_encoder", "unet", "vae", "scheduler", "image_encoder")}

    def __call__(self, x):
        return run(self.text_encoder, self.unet, self.vae, x)

    def to(self, *args, **kwargs):
        raise AssertionError("the pipeline's own to() must not be reached")


class NoSequence(FakePipeline):
    model_cpu_offload_seq = None


@pytest.fixture(autouse=True)
def library(monkeypatch):
    module = types.ModuleType("tplib")
    for cls in (Unet, Vae, TextEncoder, Scheduler, Small):
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, "tplib", module)


def _save(model, path):
    save_file({k: v.contiguous() for k, v in model.state_dict().items() if k != "ids"}, str(path))


@pytest.fixture
def folder(tmp_path):
    """A pipeline folder: a transformers style text encoder, a diffusers style unet and VAE (the VAE with an fp16 variant
    that holds other weights), a scheduler and a small image encoder that stays out of the sequence. Its reference models
    are in `refs`; `refs["vae16"]` is the fp16 variant of the VAE."""
    refs = {}
    for i, (name, cls, stem) in enumerate([("text_encoder", TextEncoder, "model"), ("unet", Unet, "diffusion_pytorch_model"),
                                           ("vae", Vae, "diffusion_pytorch_model"), ("vae16", Vae, None)]):
        torch.manual_seed(i)
        refs[name] = cls().eval()
        if name == "vae16":
            _save(refs[name], tmp_path / "vae" / "diffusion_pytorch_model.fp16.safetensors")
            continue
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps({"scale": 8}))
        _save(refs[name], tmp_path / name / f"{stem}.safetensors")
    for name in ("scheduler", "image_encoder"):
        (tmp_path / name).mkdir()
    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "FakePipeline", "_diffusers_version": "0.0",
        "text_encoder": ["tplib", "TextEncoder"], "unet": ["tplib", "Unet"], "vae": ["tplib", "Vae"],
        "scheduler": ["tplib", "Scheduler"], "image_encoder": ["tplib", "Small"],
    }))
    return SimpleNamespace(path=tmp_path, refs=refs)


def plans(**more):
    return {name: dict(PLAN, **more.get(name, {})) for name in STAGED}


def loaded(module):
    return any(not p.is_meta for p in module.parameters())


# -- which components are staged, and in which order ---------------------------------------------------------------------

def test_the_models_that_the_sequence_names_are_staged_in_its_order(folder):
    components = staged_components(FakePipeline, folder.path, plans=plans(), **CPU)
    assert list(components) == ["text_encoder", "unet", "vae"]                # not the image encoder, which it does not name
    for component in components.values():
        assert all(p.is_meta for p in component.module.parameters())
        assert not component.module.rotary.inv_freq.is_meta                    # the buffers hold their values


def test_each_placeholder_says_the_dtype_it_runs_in_and_where_it_runs(folder):
    components = staged_components(FakePipeline, folder.path, compute_dtype="bf16", device="cpu")
    assert components["unet"].module.dtype == torch.bfloat16 and components["unet"].module.device == torch.device("cpu")
    components = staged_components(FakePipeline, folder.path, plans={"unet": {"compute_dtype": "fp16"}}, device="cpu")
    assert components["unet"].module.dtype == torch.float16 and components["vae"].module.dtype == torch.bfloat16


def test_the_config_of_each_component_is_read_with_the_api_of_its_kind(folder):
    components = staged_components(FakePipeline, folder.path, **CPU)
    assert components["unet"].module.config.scale == 8                         # diffusers style: load_config, from_config
    assert components["text_encoder"].module.config.scale == 8                 # transformers style: config_class, _from_config


def test_order_replaces_the_sequence(folder):
    components = staged_components(FakePipeline, folder.path, order=["vae", "unet", "text_encoder"], **CPU)
    assert list(components) == ["vae", "unet", "text_encoder"]


def test_offload_chooses_the_components_and_they_run_in_the_order_of_the_sequence(folder):
    assert list(staged_components(FakePipeline, folder.path, offload=["vae", "unet"], **CPU)) == ["unet", "vae"]
    assert list(staged_components(NoSequence, folder.path, offload=["vae", "unet"], **CPU)) == ["vae", "unet"]


def test_something_that_is_not_a_model_cannot_be_staged(folder):
    with pytest.raises(ValueError, match=r"\['scheduler'\] cannot be staged"):
        staged_components(FakePipeline, folder.path, offload=["scheduler"], **CPU)


def test_names_that_are_not_components_are_errors_and_say_what_the_components_are(folder):
    for argument in ("order", "offload"):
        with pytest.raises(ValueError, match=rf"{argument} names \['nope'\].*'unet'"):
            staged_components(FakePipeline, folder.path, **{argument: ["nope"]}, **CPU)
    with pytest.raises(ValueError, match=r"plans names \['nope'\]"):
        staged_components(FakePipeline, folder.path, plans={"nope": {}}, **CPU)


def test_a_pipeline_without_a_sequence_needs_an_order(folder):
    with pytest.raises(ValueError, match="pass order"):
        staged_components(NoSequence, folder.path, **CPU)
    assert list(staged_components(NoSequence, folder.path, order=["unet", "vae"], **CPU)) == ["unet", "vae"]


def test_a_model_without_safetensors_weights_is_left_to_the_normal_loading_with_a_warning(folder):
    (folder.path / "unet" / "diffusion_pytorch_model.safetensors").unlink()
    with pytest.warns(UserWarning, match="unet is left to the normal loading"):
        components = staged_components(FakePipeline, folder.path, **CPU)
    assert list(components) == ["text_encoder", "vae"]
    with pytest.raises(FileNotFoundError):                                     # asked for by name: an error
        staged_components(FakePipeline, folder.path, offload=["unet"], **CPU)


def test_nothing_to_stage_is_an_error(folder):
    with pytest.raises(ValueError, match="no component"):
        staged_components(NoSequence, folder.path, order=["scheduler"], **CPU)


def test_only_a_local_folder_is_read(tmp_path):
    with pytest.raises(ValueError, match="only local pipeline folders"):
        staged_components(FakePipeline, tmp_path / "nowhere", **CPU)


def test_a_variant_picks_the_variant_weights_and_a_component_without_one_gets_its_plain_weights(folder):
    components = staged_components(FakePipeline, folder.path, variant="fp16", **CPU)
    assert components["vae"].path.name == "diffusion_pytorch_model.fp16.safetensors"
    assert components["unet"].path.name == "diffusion_pytorch_model.safetensors"
    assert components["text_encoder"].path.name == "model.safetensors"


# -- names in the file that are not the model's names -------------------------------------------------------------------

def test_a_file_whose_names_agree_with_the_model_needs_no_map(tmp_path):
    from trash_panda.diffusers.pipeline import _key_map_for

    save_file({"proj.weight": torch.zeros(2, 2)}, str(tmp_path / "a.safetensors"))
    module = nn.Module()
    module.proj = nn.Linear(2, 2, bias=False)
    assert _key_map_for(module, tmp_path / "a.safetensors") is None


def test_a_prefix_that_the_file_has_and_the_model_does_not_is_taken_off(tmp_path):
    from trash_panda.diffusers.pipeline import _key_map_for

    save_file({"text_model.proj.weight": torch.zeros(2, 2), "text_projection.weight": torch.zeros(2, 2)},
              str(tmp_path / "a.safetensors"))
    module = nn.Module()
    module.proj = nn.Linear(2, 2, bias=False)
    module.text_projection = nn.Linear(2, 2, bias=False)
    rename = _key_map_for(module, tmp_path / "a.safetensors")
    assert rename("text_model.proj.weight") == "proj.weight"
    assert rename("text_projection.weight") == "text_projection.weight"          # already the model's name
    assert rename("something.else") == "something.else"                          # not known: left as it is


def test_a_prefix_that_the_model_has_and_the_file_does_not_is_put_on(tmp_path):
    from trash_panda.diffusers.pipeline import _key_map_for

    save_file({"proj.weight": torch.zeros(2, 2)}, str(tmp_path / "b.safetensors"))
    module = nn.Module()
    module.text_model = nn.Module()
    module.text_model.proj = nn.Linear(2, 2, bias=False)
    assert _key_map_for(module, tmp_path / "b.safetensors")("proj.weight") == "text_model.proj.weight"


class OldAttention(nn.Module):
    """A model of diffusers with the hook of its base class in a short form: the file of an older version names the
    weight `attn.query.weight`. `calls` counts the times the hook runs, on whichever copy."""

    calls = []

    def __init__(self, target="attn.to_q.weight"):
        super().__init__()
        self.target = target
        self.attn = nn.Module()
        self.attn.to_q = nn.Linear(2, 2, bias=False)
        self.norm = nn.Linear(2, 2, bias=False)

    def _fix_state_dict_keys_on_load(self, state_dict):
        OldAttention.calls.append(1)
        if "attn.query.weight" in state_dict:
            state_dict[self.target] = state_dict.pop("attn.query.weight")


def test_a_rename_that_the_models_own_hook_gives_is_used(tmp_path):
    from trash_panda.diffusers.pipeline import _key_map_for

    save_file({"attn.query.weight": torch.zeros(2, 2), "norm.weight": torch.zeros(2, 2)}, str(tmp_path / "a.safetensors"))
    rename = _key_map_for(OldAttention(), tmp_path / "a.safetensors")
    assert rename("attn.query.weight") == "attn.to_q.weight"
    assert rename("norm.weight") == "norm.weight"


def test_a_rename_of_the_hook_to_a_name_that_the_model_does_not_have_is_not_used(tmp_path):
    from trash_panda.diffusers.pipeline import _key_map_for

    save_file({"attn.query.weight": torch.zeros(2, 2), "norm.weight": torch.zeros(2, 2)}, str(tmp_path / "a.safetensors"))
    rename = _key_map_for(OldAttention(target="nowhere.weight"), tmp_path / "a.safetensors")
    assert rename("attn.query.weight") == "attn.query.weight"


def test_the_hook_is_not_called_when_the_file_has_every_weight_of_the_model(tmp_path):
    from trash_panda.diffusers.pipeline import _key_map_for

    OldAttention.calls.clear()
    save_file({"attn.to_q.weight": torch.zeros(2, 2), "norm.weight": torch.zeros(2, 2)}, str(tmp_path / "a.safetensors"))
    assert _key_map_for(OldAttention(), tmp_path / "a.safetensors") is None
    assert OldAttention.calls == []


def test_a_pipeline_whose_text_encoder_file_has_an_older_prefix_still_gives_the_reference_output(folder):
    state = {"text_model." + k: v.contiguous() for k, v in folder.refs["text_encoder"].state_dict().items() if k != "ids"}
    save_file(state, str(folder.path / "text_encoder" / "model.safetensors"))             # as an older transformers saved it
    pipe = make(folder)
    x = torch.randn(3, 16)
    assert torch.allclose(pipe(x), reference(folder, x), atol=1e-5)
    components = pipe.stages.components
    assert components["text_encoder"].key_map is not None and components["unet"].key_map is None


# -- the pipeline -------------------------------------------------------------------------------------------------------

def make(folder, **options):
    return TrashPandaPipeline.from_pretrained(FakePipeline, folder.path, plans=plans(), **CPU, **options)


def reference(folder, x, vae="vae"):
    refs = folder.refs
    return run(refs["text_encoder"], refs["unet"], SimpleNamespace(decode=refs[vae].decode), x)


def test_the_pipeline_gives_the_reference_output_and_gives_everything_back_when_the_call_ends(folder):
    pipe = make(folder)
    x = torch.randn(3, 16)
    assert torch.allclose(pipe(x), reference(folder, x), atol=1e-5)
    assert pipe.stages.active is None
    assert not any(loaded(pipe.components[name]) for name in STAGED)


def test_the_pipeline_can_be_called_again(folder):
    pipe = make(folder)
    for _ in range(3):
        x = torch.randn(3, 16)
        assert torch.allclose(pipe(x), reference(folder, x), atol=1e-5)


def test_the_pipeline_is_still_a_pipeline_of_its_class_with_the_same_name(folder):
    pipe = make(folder)
    cls = type(pipe)
    assert isinstance(pipe, FakePipeline) and isinstance(pipe, StagedPipelineMixin)
    assert cls.__name__ == "FakePipeline" and cls.__module__ == FakePipeline.__module__ and cls is not FakePipeline
    assert type(make(folder)) is cls                                           # the class is made once


def test_the_pipeline_was_made_with_the_placeholders_so_what_it_reads_when_it_is_made_is_right(folder):
    pipe = make(folder)
    assert pipe.scale == 8                                                     # vae.config.scale, read in __init__


def test_the_other_components_load_the_normal_way(folder):
    pipe = make(folder)
    assert pipe.loaded_normally == ["scheduler", "image_encoder"]


def test_variant_is_given_to_the_pipeline_as_well_and_the_vae_uses_its_variant_weights(folder):
    pipe = make(folder, variant="fp16")
    x = torch.randn(3, 16)
    assert pipe.arguments == {"variant": "fp16", "low_cpu_mem_usage": False}
    assert torch.allclose(pipe(x), reference(folder, x, vae="vae16"), atol=1e-5)


def test_other_arguments_go_to_the_pipelines_from_pretrained(folder):
    pipe = make(folder, torch_dtype=torch.float16, use_safetensors=True)
    assert pipe.arguments == {"torch_dtype": torch.float16, "use_safetensors": True, "low_cpu_mem_usage": False}


def test_low_cpu_mem_usage_is_off_unless_it_is_asked_for(folder):
    assert make(folder).arguments == {"low_cpu_mem_usage": False}
    assert make(folder, low_cpu_mem_usage=True).arguments == {"low_cpu_mem_usage": True}


def test_a_component_given_as_an_argument_and_staged_is_an_error(folder):
    with pytest.raises(ValueError, match=r"\['unet'\] are given as arguments"):
        make(folder, unet=Unet())


def test_a_failed_call_still_gives_everything_back(folder):
    pipe = make(folder)
    with pytest.raises(RuntimeError):
        pipe(torch.randn(3, 5))                                                # the wrong size reaches the first layer
    assert pipe.stages.active is None and not any(loaded(pipe.components[n]) for n in STAGED)


def test_a_component_called_outside_a_call_stays_loaded_until_release(folder):
    pipe = make(folder)
    x = torch.randn(3, 16)
    out = pipe.text_encoder(x)
    assert torch.allclose(out, folder.refs["text_encoder"](x), atol=1e-5)
    assert pipe.stages.active == "text_encoder" and loaded(pipe.text_encoder)
    pipe.release()
    assert pipe.stages.active is None and not loaded(pipe.text_encoder)


def test_the_plans_of_the_components_reach_their_stages(folder):
    pipe = TrashPandaPipeline.from_pretrained(FakePipeline, folder.path, plans=plans(unet={"resident_blocks": 1}), **CPU)
    pipe(torch.randn(3, 16))
    assert len(pipe.stages.plans["unet"].resident) == 1 and len(pipe.stages.plans["vae"].resident) == 2


def test_preload_defaults_to_the_vram_only_and_takes_ram_and_vram(folder):
    assert make(folder).stages._flags == dict(ram_preload=False, vram_preload=True)
    assert make(folder, preload={"ram": True, "vram": False}).stages._flags == dict(ram_preload=True, vram_preload=False)
    assert make(folder, preload={"ram": True}).stages._flags == dict(ram_preload=True, vram_preload=True)
    with pytest.raises(ValueError, match=r"preload has \['both'\]"):
        make(folder, preload={"both": True})


@pytest.mark.parametrize("preload", [{}, {"ram": True}, {"ram": True, "vram": False}, {"ram": False, "vram": False}])
def test_every_preload_setting_gives_the_reference_output(folder, preload):
    pipe = make(folder, preload=preload)
    x = torch.randn(3, 16)
    assert torch.allclose(pipe(x), reference(folder, x), atol=1e-5)


# -- the source: a folder or a repo of the Hub ------------------------------------------------------------------------------

class FakeHub:
    """Stands in for the Hub: lists the files of the prepared folder, and 'downloads' by giving that folder back."""

    def __init__(self, folder):
        self.folder, self.calls = folder, []
        self.files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())

    def list_files(self, repo_id, revision, token):
        self.calls.append(("list", repo_id, revision, token))
        return self.files

    def download(self, repo_id, files, revision, token, cache_dir, local_files_only):
        self.calls.append(("download", repo_id, files, revision, token, cache_dir, local_files_only))
        return str(self.folder)


def test_a_repo_id_gives_the_same_pipeline_as_the_folder_it_is_fetched_to(folder, monkeypatch):
    client = FakeHub(folder.path)
    monkeypatch.setattr(hub_module, "_default_client", lambda: client)
    pipe = TrashPandaPipeline.from_pretrained(FakePipeline, "owner/pipe", plans=plans(), revision="v1", token="t", **CPU)
    x = torch.randn(3, 16)
    assert torch.allclose(pipe(x), reference(folder, x), atol=1e-5)
    assert [call[0] for call in client.calls] == ["list", "download"] and client.calls[0][1:] == ("owner/pipe", "v1", "t")
    assert "vae/diffusion_pytorch_model.fp16.safetensors" not in client.calls[1][2]        # not the variant that was not asked for


def test_the_variant_picks_the_files_that_are_fetched_and_the_ones_that_are_staged(folder, monkeypatch):
    client = FakeHub(folder.path)
    monkeypatch.setattr(hub_module, "_default_client", lambda: client)
    pipe = TrashPandaPipeline.from_pretrained(FakePipeline, "owner/pipe", plans=plans(), variant="fp16", **CPU)
    x = torch.randn(3, 16)
    assert "vae/diffusion_pytorch_model.fp16.safetensors" in client.calls[1][2]
    assert "vae/diffusion_pytorch_model.safetensors" not in client.calls[1][2]
    assert torch.allclose(pipe(x), reference(folder, x, vae="vae16"), atol=1e-5)


def test_a_folder_does_not_touch_the_hub_even_when_a_client_would_answer(folder, monkeypatch):
    def forbidden():
        raise AssertionError("the Hub must not be used for a folder")

    monkeypatch.setattr(hub_module, "_default_client", forbidden)
    pipe = make(folder)
    assert isinstance(pipe, FakePipeline)


def test_hub_false_refuses_a_repo_id_before_anything_is_built(folder):
    with pytest.raises(ValueError, match="not a folder"):
        TrashPandaPipeline.from_pretrained(FakePipeline, "owner/pipe", hub=False, **CPU)


def test_the_arguments_for_the_hub_are_not_passed_on_to_the_pipelines_from_pretrained(folder, monkeypatch):
    monkeypatch.setattr(hub_module, "_default_client", lambda: FakeHub(folder.path))
    pipe = TrashPandaPipeline.from_pretrained(FakePipeline, "owner/pipe", plans=plans(), token="t", cache_dir=folder.path,
                                              local_files_only=False, **CPU)
    assert pipe.arguments == {"low_cpu_mem_usage": False}                  # nothing of the Hub's arguments, only our default


# -- what the pipeline would do that fights the stages -----------------------------------------------------------------

def test_to_moves_only_the_components_that_are_not_staged_and_says_so(folder):
    pipe = make(folder)
    with pytest.warns(UserWarning, match="moved only the components that are not staged"):
        assert pipe.to(torch.float64) is pipe
    assert pipe.image_encoder.weight.dtype == torch.float64
    assert pipe.unet.dtype == torch.float32 and all(p.is_meta for p in pipe.unet.parameters())    # untouched


def test_to_accepts_the_argument_diffusers_adds(folder):
    pipe = make(folder)
    with pytest.warns(UserWarning):
        pipe.to(torch.float64, silence_dtype_warnings=True)


def test_the_offloading_of_diffusers_is_refused(folder):
    pipe = make(folder)
    with pytest.raises(RuntimeError, match="offloads its large components already"):
        pipe.enable_model_cpu_offload()
    with pytest.raises(RuntimeError, match="offloads its large components already"):
        pipe.enable_sequential_cpu_offload()

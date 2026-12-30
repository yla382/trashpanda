"""A list of ControlNets in `staged=`: one staged model for each folder (`controlnet_0`, `controlnet_1`, ...), all in the group of the
denoiser, given to the pipeline as one list that it wraps itself (a `MultiControlNetModel`)."""

import json
import sys

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from trash_panda.diffusers import TrashPandaDiffusionPipeline  # noqa: E402
from trash_panda.diffusers import pipeline as pipeline_module  # noqa: E402
from trash_panda.diffusers.pipeline import default_groups, expand_staged, staged_components  # noqa: E402

from .test_group import ControlNet, ControlPipeline, count_groups  # noqa: E402,F401
from .test_pipeline import CPU, PLAN, STAGED, _save, folder, library  # noqa: E402,F401
from .test_stages import isolated, loaded  # noqa: E402,F401  (isolated: autouse)


class SumNets(nn.Module):
    """What the pipeline makes of a list of ControlNets: it calls each one and adds what they give, in the order of the list."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        total = None
        for net in self.nets:
            out = net(x)
            total = out if total is None else total + out
        return total


class ListPipeline(ControlPipeline):
    """ControlPipeline that wraps a list of ControlNets, as the pipelines of diffusers do."""

    @classmethod
    def from_pretrained(cls, folder, **kwargs):
        if isinstance(kwargs.get("controlnet"), (list, tuple)):
            kwargs["controlnet"] = SumNets(kwargs["controlnet"])
        return super().from_pretrained(folder, **kwargs)


def reference(folder, inputs, steps=ListPipeline.steps):
    refs = folder.refs
    a = refs["text_encoder"](inputs)
    latent = inputs
    for _ in range(steps):
        control = folder.nets[0](latent) + folder.nets[1](latent)
        latent = latent + refs["unet"](latent + control.mean() + a.mean()).mean()
    return refs["vae"].decode(latent)


@pytest.fixture
def two_nets(folder, tmp_path_factory, monkeypatch):
    """`folder` and two folders with a ControlNet each (different weights): `folder.nets` and `folder.net_paths`."""
    folder.nets, folder.net_paths = [], []
    for seed in (7, 8):
        path = tmp_path_factory.mktemp(f"controlnet{seed}")
        torch.manual_seed(seed)
        net = ControlNet().eval()
        (path / "config.json").write_text(json.dumps({"_class_name": "ControlNet", "scale": 8}))
        _save(net, path / "diffusion_pytorch_model.safetensors")
        folder.nets.append(net)
        folder.net_paths.append(path)
    setattr(sys.modules["tplib"], "ControlNet", ControlNet)
    monkeypatch.setattr(pipeline_module, "named_class", lambda library, name, **kw: getattr(sys.modules["tplib"], name))
    return folder


def make(folder, staged=None, **kwargs):
    staged = {"controlnet": folder.net_paths} if staged is None else staged
    kwargs.setdefault("plans", {name: dict(PLAN) for name in STAGED + ("controlnet_0", "controlnet_1")})
    return TrashPandaDiffusionPipeline.from_pretrained(ListPipeline, folder.path, staged=staged, **CPU, **kwargs)


# -- expand_staged ----------------------------------------------------------------------------------------------------------

def test_a_folder_is_one_component_and_a_list_is_one_for_each_folder(tmp_path):
    folders, lists = expand_staged({"controlnet": [tmp_path / "a", str(tmp_path / "b")], "adapter": tmp_path / "c"})
    assert list(folders) == ["controlnet_0", "controlnet_1", "adapter"]
    assert folders["controlnet_1"] == tmp_path / "b" and folders["adapter"] == tmp_path / "c"
    assert lists == {"controlnet": ["controlnet_0", "controlnet_1"]}


def test_nothing_staged_expands_to_nothing():
    assert expand_staged(None) == ({}, {}) and expand_staged({}) == ({}, {})


def test_a_list_of_one_is_still_a_list(tmp_path):
    folders, lists = expand_staged({"controlnet": [tmp_path]})
    assert list(folders) == ["controlnet_0"] and lists == {"controlnet": ["controlnet_0"]}


def test_an_empty_list_and_names_given_twice_are_refused(tmp_path):
    with pytest.raises(ValueError, match="empty list"):
        expand_staged({"controlnet": []})
    with pytest.raises(ValueError, match="twice"):
        expand_staged({"controlnet": [tmp_path, tmp_path], "controlnet_1": tmp_path})


# -- the components -----------------------------------------------------------------------------------------------------------

def test_the_nets_are_components_that_run_in_the_order_of_the_list_before_the_denoiser(two_nets):
    components = staged_components(ListPipeline, two_nets.path, extra={"controlnet": two_nets.net_paths}, **CPU)
    assert list(components) == ["text_encoder", "controlnet_0", "controlnet_1", "unet", "vae"]
    assert all(isinstance(components[n].module, ControlNet) for n in ("controlnet_0", "controlnet_1"))


def test_the_default_group_has_the_denoiser_and_every_net_of_the_list():
    names = dict.fromkeys(["text_encoder", "controlnet_0", "controlnet_1", "unet", "vae"])
    assert default_groups(names) == [["unet", "controlnet_0", "controlnet_1"]]


# -- the pipeline ----------------------------------------------------------------------------------------------------------

def test_the_pipeline_gets_the_list_and_gives_the_reference_output(two_nets):
    pipe = make(two_nets)
    inputs = torch.randn(3, 16)
    assert torch.allclose(pipe(inputs), reference(two_nets, inputs), atol=1e-5)
    assert isinstance(pipe.controlnet, SumNets)
    assert list(pipe.controlnet.nets) == [pipe.stages.components["controlnet_0"].module,
                                          pipe.stages.components["controlnet_1"].module]


def test_the_nets_and_the_unet_load_once_for_all_the_steps(two_nets, monkeypatch):
    pipe = make(two_nets)
    groups, singles = count_groups(pipe.stages, monkeypatch)
    pipe(torch.randn(3, 16))
    assert groups == [("unet", "controlnet_0", "controlnet_1")] and singles == ["text_encoder", "vae"]
    assert not any(loaded(m) for m in (*pipe.controlnet.nets, pipe.unet, pipe.vae, pipe.text_encoder))


def test_every_net_has_a_plan_of_its_own(two_nets):
    options = {name: dict(PLAN) for name in STAGED + ("controlnet_0", "controlnet_1")}
    options["controlnet_1"]["resident_blocks"] = 0
    pipe = make(two_nets, plans=options)
    pipe(torch.randn(3, 16))
    plans = pipe.stages.plans
    assert len(plans["controlnet_1"].resident) == 0 and len(plans["controlnet_0"].resident) == 2


def test_a_plan_cannot_name_the_argument_of_a_list(two_nets):
    with pytest.raises(ValueError, match="'controlnet'"):
        make(two_nets, plans={"controlnet": dict(PLAN)})


def test_a_single_folder_is_still_one_component_called_controlnet(two_nets):
    pipe = make(two_nets, staged={"controlnet": two_nets.net_paths[0]},
                plans={name: dict(PLAN) for name in STAGED + ("controlnet",)})
    assert list(pipe.stages.components) == ["text_encoder", "controlnet", "unet", "vae"]


def test_to_leaves_the_wrapper_of_the_nets_alone(two_nets):
    pipe = make(two_nets)
    with pytest.warns(UserWarning, match="moved only the components that are not staged"):
        assert pipe.to("cpu") is pipe
    inputs = torch.randn(3, 16)
    assert torch.allclose(pipe(inputs), reference(two_nets, inputs), atol=1e-5)


def test_the_pipeline_can_be_called_again(two_nets):
    pipe = make(two_nets)
    for _ in range(2):
        inputs = torch.randn(3, 16)
        assert torch.allclose(pipe(inputs), reference(two_nets, inputs), atol=1e-5)


# -- what is refused ----------------------------------------------------------------------------------------------------------

def test_a_list_for_a_component_of_the_folder_is_refused(two_nets):
    with pytest.raises(ValueError, match="which is a component of"):
        staged_components(ListPipeline, two_nets.path, extra={"unet": two_nets.net_paths}, **CPU)


def test_a_list_that_is_given_as_an_argument_as_well_is_an_error(two_nets):
    with pytest.raises(ValueError, match="staged as well"):
        make(two_nets, controlnet=two_nets.nets)


def test_a_list_for_an_argument_the_pipeline_does_not_take_is_refused(two_nets):
    with pytest.raises(ValueError, match="does not take as arguments"):
        make(two_nets, staged={"adapter": two_nets.net_paths})


def test_a_net_without_weights_is_refused_by_name(two_nets, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "config.json").write_text(json.dumps({"_class_name": "ControlNet", "scale": 8}))
    with pytest.warns(UserWarning, match="controlnet_1 is left to the normal loading"):
        with pytest.raises(ValueError, match=r"staged 'controlnet': \['controlnet_1'\] have no safetensors weights"):
            make(two_nets, staged={"controlnet": [two_nets.net_paths[0], empty]})


# -- a Hub repo id in staged= -----------------------------------------------------------------------------------------------

class NetHub:
    """Stands in for the Hub: every repo is `snapshot`, and what was asked is kept."""

    def __init__(self, snapshot):
        self.snapshot, self.calls = snapshot, []

    def list_files(self, repo_id, revision, token):
        self.calls.append(("list", repo_id, revision, token))
        return ["README.md", "config.json", "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"]

    def download(self, repo_id, files, revision, token, cache_dir, local_files_only):
        self.calls.append(("download", repo_id, files, revision, local_files_only))
        return str(self.snapshot)


def test_a_repo_id_and_a_folder_in_one_list_give_the_reference_output(two_nets, monkeypatch):
    from trash_panda.diffusers import hub
    hub_client = NetHub(two_nets.net_paths[0])
    monkeypatch.setattr(hub, "_default_client", lambda: hub_client)
    pipe = make(two_nets, staged={"controlnet": ["owner/canny", {"source": two_nets.net_paths[1]}]}, revision="pipeline-branch")
    inputs = torch.randn(3, 16)
    assert torch.allclose(pipe(inputs), reference(two_nets, inputs), atol=1e-5)
    assert [call[0] for call in hub_client.calls] == ["list", "download"]
    assert hub_client.calls[1][2] == ["config.json", "diffusion_pytorch_model.safetensors"]
    assert hub_client.calls[0][2] is None                                         # the pipeline's revision does not reach it


def test_a_repo_id_that_cannot_be_got_names_the_staged_model(two_nets, monkeypatch):
    from trash_panda.diffusers import hub

    class Down(NetHub):
        def list_files(self, repo_id, revision, token):
            raise RuntimeError("offline")
    monkeypatch.setattr(hub, "_default_client", lambda: Down(two_nets.net_paths[0]))
    with pytest.raises(OSError, match="staged 'controlnet_0': could not get owner/canny"):
        make(two_nets, staged={"controlnet": ["owner/canny", two_nets.net_paths[1]]})

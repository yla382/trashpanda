"""Components that are loaded together: Coordinator.stage_group(), the groups of Stages, and the `staged=` and `groups=`
arguments of TrashPandaDiffusionPipeline (a ControlNet that takes turns with the denoiser at every step)."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers import TrashPandaDiffusionPipeline  # noqa: E402
from trash_panda.diffusers import pipeline as pipeline_module  # noqa: E402
from trash_panda.diffusers.pipeline import default_groups, staged_components  # noqa: E402
from trash_panda.diffusers.stages import Stages  # noqa: E402
from trash_panda.offload import coordinator as coordinator_module  # noqa: E402
from trash_panda.offload.coordinator import Coordinator, Step  # noqa: E402
from trash_panda.offload.planner import parse_bytes  # noqa: E402

from .test_pipeline import CPU, PLAN, FakePipeline, STAGED, Unet, _save, folder, library  # noqa: E402,F401
from .test_stages import Model, Outer, isolated, loaded, make_parts, x  # noqa: E402,F401  (isolated: autouse)


# -- Coordinator.stage_group ----------------------------------------------------------------------------------------------

@pytest.fixture
def spy(monkeypatch):
    """open_stage() of the Coordinator replaced by one that records what it was given and when it was left."""
    seen = SimpleNamespace(opened=[], left=[], fail=None)

    @contextmanager
    def fake(build, path, **options):
        if seen.fail == path:
            raise MemoryError(f"{path} did not fit")
        seen.opened.append((path, options))
        try:
            yield f"model-{path}", f"plan-{path}", f"handle-{path}"
        finally:
            seen.left.append(path)

    monkeypatch.setattr(coordinator_module, "open_stage", fake)
    return seen


def steps(**options):
    return [Step(name, None, name, **options.get(name, {})) for name in ("a", "b", "c")]


def test_a_group_gives_every_member_and_leaves_them_in_reverse(spy):
    co = Coordinator(*steps())
    with co:
        with co.stage_group(["a", "b"]) as members:
            assert members == {"a": ("model-a", "plan-a", "handle-a"), "b": ("model-b", "plan-b", "handle-b")}
            assert [path for path, _ in spy.opened] == ["a", "b"] and spy.left == []
        assert spy.left == ["b", "a"]


def test_the_members_share_the_pool_and_do_not_remember_their_peaks(spy):
    co = Coordinator(*steps())
    with co:
        with co.stage_group(["a", "b"]):
            pass
        assert all(options["pool"] is co.pool and options["remember"] is False for _, options in spy.opened)


def test_every_member_is_planned_with_the_largest_headroom_of_the_group(spy):
    co = Coordinator(*steps(a={"headroom_vram": "2GB"}, b={"headroom_vram": "3GB"}))
    with co:
        with co.stage_group(["a", "b", "c"]):
            pass
    assert [options["headroom_vram"] for _, options in spy.opened] == [parse_bytes("3GB")] * 3


def test_a_member_with_a_measured_activation_keeps_it(spy):
    co = Coordinator(*steps(a={"headroom_vram": "3GB"}, b={"activation_vram": "1GB"}))
    with co:
        with co.stage_group(["a", "b"]):
            pass
    options = dict(spy.opened)
    assert options["b"]["activation_vram"] == "1GB" and "headroom_vram" not in options["b"]
    assert options["a"]["headroom_vram"] == parse_bytes("3GB")


def test_reserve_vram_goes_to_the_member_it_names_on_top_of_its_own(spy):
    co = Coordinator(*steps(a={"reserve_vram": "1MB"}))
    with co:
        with co.stage_group(["a", "b"], reserve_vram={"a": "2MB"}):
            pass
    options = dict(spy.opened)
    assert options["a"]["reserve_vram"] == parse_bytes("1MB") + parse_bytes("2MB")
    assert "reserve_vram" not in options["b"]


def test_a_member_that_does_not_load_gives_back_the_ones_that_did(spy):
    co = Coordinator(*steps())
    spy.fail = "b"
    with co:
        with pytest.raises(MemoryError, match="did not fit"):
            with co.stage_group(["a", "b"]):
                pass                                                  # never reached
        assert spy.left == ["a"]
        with co.stage_group(["a"]):                                   # the Coordinator is free again
            pass


def test_an_error_in_the_block_gives_every_member_back(spy):
    co = Coordinator(*steps())
    with co:
        with pytest.raises(ValueError, match="inside"):
            with co.stage_group(["a", "b"]):
                raise ValueError("inside")
        assert spy.left == ["b", "a"]


@pytest.mark.parametrize("names, error, match", [
    ([], ValueError, "at least one"),
    (["a", "a"], ValueError, "must be different"),
    (["a", "z"], KeyError, "no step named 'z'"),
])
def test_a_group_with_bad_names_is_refused_before_anything_is_loaded(spy, names, error, match):
    co = Coordinator(*steps())
    with co:
        with pytest.raises(error, match=match):
            with co.stage_group(names):
                pass
    assert spy.opened == []


def test_reserve_vram_for_a_name_outside_the_group_is_refused(spy):
    co = Coordinator(*steps())
    with co:
        with pytest.raises(KeyError, match="not in the group"):
            with co.stage_group(["a", "b"], reserve_vram={"c": "1MB"}):
                pass


def test_a_group_and_a_stage_cannot_be_open_together(spy):
    co = Coordinator(*steps())
    with co:
        with co.stage_group(["a", "b"]):
            with pytest.raises(RuntimeError, match="is running"):
                with co.stage_group(["c"]):
                    pass
            with pytest.raises(RuntimeError, match="is running"):
                with co.stage("c"):
                    pass


def test_a_group_needs_the_coordinator_in_a_with_block(spy):
    with pytest.raises(RuntimeError, match="with"):
        with Coordinator(*steps()).stage_group(["a"]):
            pass


# -- the groups of Stages -------------------------------------------------------------------------------------------------

@pytest.fixture
def parts(tmp_path):
    return make_parts(tmp_path, {"a": Model, "b": Model, "c": Model})


def count_groups(stages, monkeypatch):
    """The names that were loaded as a group, one entry per load, and those loaded alone."""
    groups, singles = [], []
    group, single = stages.coordinator.stage_group, stages.coordinator.stage

    def counting_group(names, **kw):
        groups.append(tuple(names))
        return group(names, **kw)

    def counting_single(name, **kw):
        singles.append(name)
        return single(name, **kw)

    monkeypatch.setattr(stages.coordinator, "stage_group", counting_group)
    monkeypatch.setattr(stages.coordinator, "stage", counting_single)
    return groups, singles


def test_a_group_loads_once_and_its_members_take_turns_without_loading_again(parts, monkeypatch):
    stages = Stages(parts.components, device="cpu", groups=[["a", "b"]])
    groups, singles = count_groups(stages, monkeypatch)
    a, b, inputs = parts.modules["a"], parts.modules["b"], x()
    with stages:
        assert not loaded(a) and not loaded(b) and stages.loaded == ()
        for _ in range(4):
            assert torch.allclose(a(inputs), parts.refs["a"](inputs), atol=1e-6)
            assert torch.allclose(b(inputs), parts.refs["b"](inputs), atol=1e-6)
        assert loaded(a) and loaded(b) and stages.loaded == ("a", "b") and stages.active == "b"
    assert groups == [("a", "b")] and singles == []
    assert not loaded(a) and not loaded(b) and stages.loaded == ()


def test_calling_the_first_member_loads_the_whole_group_and_each_has_a_plan(parts):
    stages = Stages(parts.components, device="cpu", groups=[["a", "b"]])
    with stages:
        parts.modules["b"](x())
        assert loaded(parts.modules["a"]) and set(stages.plans) == {"a", "b"}


def test_a_component_outside_the_group_gives_the_whole_group_back(parts, monkeypatch):
    stages = Stages(parts.components, device="cpu", groups=[["a", "b"]])
    groups, singles = count_groups(stages, monkeypatch)
    a, b, c, inputs = parts.modules["a"], parts.modules["b"], parts.modules["c"], x()
    with stages:
        a(inputs)
        assert torch.allclose(c(inputs), parts.refs["c"](inputs), atol=1e-6)
        assert not loaded(a) and not loaded(b) and loaded(c) and stages.loaded == ("c",)
        assert torch.allclose(b(inputs), parts.refs["b"](inputs), atol=1e-6)         # the group loads again, with its buffers
        assert not loaded(c) and loaded(a) and loaded(b)
    assert groups == [("a", "b"), ("a", "b")] and singles == ["c"]


def test_a_member_can_call_another_one_while_it_runs(tmp_path):
    parts = make_parts(tmp_path, {"outer": Outer, "inner": Model})
    outer, inner = parts.modules["outer"], parts.modules["inner"]
    outer.peers.append(inner)
    parts.refs["outer"].peers.append(parts.refs["inner"])
    stages = Stages(parts.components, device="cpu", groups=[["outer", "inner"]])
    inputs = x()
    with stages:
        assert torch.allclose(outer(inputs), parts.refs["outer"](inputs), atol=1e-6)
        assert loaded(outer) and loaded(inner)
    assert not loaded(outer) and not loaded(inner)


def test_a_component_outside_the_group_called_while_a_member_runs_is_still_refused(tmp_path):
    parts = make_parts(tmp_path, {"outer": Outer, "inner": Model, "other": Model})
    outer = parts.modules["outer"]
    outer.peers.append(parts.modules["other"])
    stages = Stages(parts.components, device="cpu", groups=[["outer", "inner"]])
    with stages:
        with pytest.raises(RuntimeError, match="'other' was called while 'outer' was running"):
            outer(x())
        assert loaded(outer)                                          # nothing was given back


def test_a_group_member_given_back_by_a_failed_call_is_still_a_whole_group(parts):
    stages = Stages(parts.components, device="cpu", groups=[["a", "b"]])
    with pytest.raises(ValueError, match="inside"):
        with stages:
            parts.modules["a"](x())
            raise ValueError("inside")
    assert not loaded(parts.modules["a"]) and not loaded(parts.modules["b"]) and stages.loaded == ()


def test_the_stages_run_again_after_they_were_closed(parts):
    stages = Stages(parts.components, device="cpu", groups=[["a", "b"]])
    inputs = x()
    for _ in range(2):
        with stages:
            for name in ("a", "b", "c", "a", "b"):
                assert torch.allclose(parts.modules[name](inputs), parts.refs[name](inputs), atol=1e-6)
        assert not any(loaded(m) for m in parts.modules.values())


@pytest.mark.parametrize("groups, match", [
    ([["a", "z"]], "not components"),
    ([["a", "a"]], "must be different"),
    ([["a", "b"], ["b", "c"]], "in two groups"),
])
def test_bad_groups_are_refused(parts, groups, match):
    with pytest.raises(ValueError, match=match):
        Stages(parts.components, device="cpu", groups=groups)


def test_a_group_of_one_is_a_plain_component(parts, monkeypatch):
    stages = Stages(parts.components, device="cpu", groups=[["a"]])
    groups, singles = count_groups(stages, monkeypatch)
    with stages:
        parts.modules["a"](x())
    assert groups == [] and singles == ["a"]


# -- the pipeline: a ControlNet that is not in model_index.json ----------------------------------------------------------

class ControlNet(Unet):
    """A model the pipeline calls at every step before the UNet, as a ControlNet is."""


class ControlPipeline(FakePipeline):
    """FakePipeline with a ControlNet, given as an argument and called at every step before the UNet."""

    steps = 3

    def __init__(self, text_encoder, unet, vae, scheduler, image_encoder, controlnet=None):
        super().__init__(text_encoder, unet, vae, scheduler, image_encoder)
        self.controlnet = controlnet

    @classmethod
    def from_pretrained(cls, folder, **kwargs):
        controlnet = kwargs.pop("controlnet")
        pipe = super().from_pretrained(folder, **kwargs)
        pipe.controlnet = controlnet
        return pipe

    def __call__(self, x):
        a = self.text_encoder(x)
        latent = x
        for _ in range(self.steps):
            c = self.controlnet(latent)
            latent = latent + self.unet(latent + c.mean() + a.mean()).mean()
        return self.vae.decode(latent)


def control_reference(folder, inputs, steps=ControlPipeline.steps):
    refs = folder.refs
    a = refs["text_encoder"](inputs)
    latent = inputs
    for _ in range(steps):
        latent = latent + refs["unet"](latent + folder.control(latent).mean() + a.mean()).mean()
    return refs["vae"].decode(latent)


@pytest.fixture
def control_folder(folder, tmp_path_factory, monkeypatch):
    """`folder` and a separate folder with a ControlNet (config.json that names its class, and weights)."""
    path = tmp_path_factory.mktemp("controlnet")
    torch.manual_seed(7)
    control = ControlNet().eval()
    (path / "config.json").write_text(json.dumps({"_class_name": "ControlNet", "scale": 8}))
    _save(control, path / "diffusion_pytorch_model.safetensors")
    setattr(sys.modules["tplib"], "ControlNet", ControlNet)
    monkeypatch.setattr(pipeline_module, "named_class",
                        lambda library, name, **kw: getattr(sys.modules["tplib"], name))      # the stand-in library
    folder.control, folder.control_path = control, path
    return folder


def make_control(folder, **kwargs):
    kwargs.setdefault("plans", control_plans_for(folder))
    return TrashPandaDiffusionPipeline.from_pretrained(ControlPipeline, folder.path, staged={"controlnet": folder.control_path},
                                                       **CPU, **kwargs)


def control_plans_for(folder):
    return {name: dict(PLAN) for name in STAGED + ("controlnet",)}


def count_loads(pipe, monkeypatch):
    groups, singles = count_groups(pipe.stages, monkeypatch)
    return groups, singles


def test_default_groups_put_the_controlnets_with_the_denoiser_first():
    names = ["text_encoder", "controlnet_1", "unet", "controlnet", "vae"]
    assert default_groups(dict.fromkeys(names)) == [["unet", "controlnet_1", "controlnet"]]
    assert default_groups(dict.fromkeys(["text_encoder", "transformer", "controlnet"])) == [["transformer", "controlnet"]]


def test_there_is_no_default_group_without_a_controlnet_or_without_a_denoiser():
    assert default_groups(dict.fromkeys(["text_encoder", "unet", "vae"])) == []
    assert default_groups(dict.fromkeys(["text_encoder", "controlnet", "vae"])) == []


def test_a_staged_model_is_built_from_its_config_and_runs_just_before_the_denoiser(control_folder):
    components = staged_components(ControlPipeline, control_folder.path, extra={"controlnet": control_folder.control_path},
                                   **CPU)
    assert list(components) == ["text_encoder", "controlnet", "unet", "vae"]
    assert isinstance(components["controlnet"].module, ControlNet)
    assert next(components["controlnet"].module.parameters()).is_meta


def test_the_pipeline_with_a_staged_controlnet_gives_the_reference_output(control_folder):
    pipe = make_control(control_folder)
    inputs = torch.randn(3, 16)
    assert torch.allclose(pipe(inputs), control_reference(control_folder, inputs), atol=1e-5)
    assert list(pipe.stages.components) == ["text_encoder", "controlnet", "unet", "vae"]
    assert pipe.controlnet is pipe.stages.components["controlnet"].module           # given to the pipeline as `controlnet=`


def test_the_controlnet_and_the_unet_load_once_for_all_the_steps(control_folder, monkeypatch):
    pipe = make_control(control_folder)
    groups, singles = count_loads(pipe, monkeypatch)
    pipe(torch.randn(3, 16))
    assert groups == [("unet", "controlnet")] and singles == ["text_encoder", "vae"]
    assert not any(loaded(m) for m in (pipe.controlnet, pipe.unet, pipe.vae, pipe.text_encoder))


def test_without_a_group_the_controlnet_and_the_unet_take_turns_and_load_at_every_step(control_folder, monkeypatch):
    pipe = make_control(control_folder, groups=[])
    groups, singles = count_loads(pipe, monkeypatch)
    inputs = torch.randn(3, 16)
    assert torch.allclose(pipe(inputs), control_reference(control_folder, inputs), atol=1e-5)
    assert groups == [] and singles == ["text_encoder"] + ["controlnet", "unet"] * 3 + ["vae"]


def test_groups_can_be_given(control_folder, monkeypatch):
    pipe = make_control(control_folder, groups=[["text_encoder", "unet", "controlnet"]])
    groups, singles = count_loads(pipe, monkeypatch)
    inputs = torch.randn(3, 16)
    assert torch.allclose(pipe(inputs), control_reference(control_folder, inputs), atol=1e-5)
    assert groups == [("text_encoder", "unet", "controlnet")] and singles == ["vae"]


def test_the_pipeline_can_be_called_again_with_a_staged_controlnet(control_folder):
    pipe = make_control(control_folder)
    for _ in range(2):
        inputs = torch.randn(3, 16)
        assert torch.allclose(pipe(inputs), control_reference(control_folder, inputs), atol=1e-5)


def test_the_plan_of_the_controlnet_can_be_chosen(control_folder):
    options = control_plans_for(control_folder)
    options["controlnet"]["resident_blocks"] = 0
    pipe = make_control(control_folder, plans=options)
    pipe(torch.randn(3, 16))
    assert len(pipe.stages.plans["controlnet"].resident) == 0 and len(pipe.stages.plans["unet"].resident) == 2


def test_staged_needs_a_folder_with_a_config(control_folder, tmp_path):
    with pytest.raises(ValueError, match="is not a folder"):
        staged_components(ControlPipeline, control_folder.path, extra={"controlnet": tmp_path / "nothing"}, **CPU)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no config.json"):
        staged_components(ControlPipeline, control_folder.path, extra={"controlnet": tmp_path / "empty"}, **CPU)


def test_staged_cannot_be_a_component_of_the_folder_and_must_be_an_argument_of_the_pipeline(control_folder):
    with pytest.raises(ValueError, match="which is a component of"):
        staged_components(ControlPipeline, control_folder.path, extra={"unet": control_folder.control_path}, **CPU)
    with pytest.raises(ValueError, match="does not take as arguments"):
        TrashPandaDiffusionPipeline.from_pretrained(ControlPipeline, control_folder.path,
                                                    staged={"adapter": control_folder.control_path}, **CPU)


def test_a_staged_model_given_as_an_argument_as_well_is_an_error(control_folder):
    with pytest.raises(ValueError, match="staged as well"):
        TrashPandaDiffusionPipeline.from_pretrained(ControlPipeline, control_folder.path,
                                                    staged={"controlnet": control_folder.control_path},
                                                    controlnet=control_folder.control, **CPU)


def test_plans_and_order_can_name_a_staged_model(control_folder):
    with pytest.raises(ValueError, match="'nothing'"):
        make_control(control_folder, plans={**control_plans_for(control_folder), "nothing": {}})
    pipe = make_control(control_folder, order=["controlnet", "text_encoder", "unet", "vae"])
    assert list(pipe.stages.components) == ["controlnet", "text_encoder", "unet", "vae"]

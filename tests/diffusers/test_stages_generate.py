"""A staged component that is called through generate() is loaded for the whole call and released after it."""

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers.stages import Stages  # noqa: E402

from .test_stages import Model, isolated, loaded, make_parts, x  # noqa: E402,F401  (isolated is an autouse fixture)


class Gen(Model):
    """A model with a generate() as a language model has: it looks at the model first (device, parameters, as generate()
    does before its first forward), then calls the model once per new token. `log` is what it saw."""

    def __init__(self):
        super().__init__()
        self.log = []

    def generate(self, inputs, steps=3):
        self.log.append(("start", loaded(self)))
        out = None
        for _ in range(steps):
            out = self(inputs)
            self.log.append(("step", loaded(self)))
        return out


class Failing(Gen):
    def generate(self, inputs, steps=3):
        self(inputs)
        raise ValueError("generate failed")


class Calls(Gen):
    """A generate() that calls another component, which the stages refuse."""

    def __init__(self):
        super().__init__()
        self.peers = []

    def generate(self, inputs, steps=3):
        return self.peers[0](inputs)


@pytest.fixture
def parts(tmp_path):
    return make_parts(tmp_path, {"lm": Gen, "other": Model})


def count_stages(stages, monkeypatch):
    """The number of times a component was loaded: the calls of stage() on the Coordinator."""
    opened = []
    original = stages.coordinator.stage

    def counting(name, **kw):
        opened.append(name)
        return original(name, **kw)

    monkeypatch.setattr(stages.coordinator, "stage", counting)
    return opened


# -- loaded before it starts ---------------------------------------------------------------------------------------------

def test_the_component_is_loaded_before_generate_starts(parts):
    lm, inputs = parts.modules["lm"], x()
    with Stages(parts.components, device="cpu"):
        lm.generate(inputs)
    assert lm.log[0] == ("start", True)                            # not on the meta device when generate() first looks
    assert all(seen for _, seen in lm.log)


def test_generate_gives_the_output_of_the_reference_model(parts):
    lm, ref, inputs = parts.modules["lm"], parts.refs["lm"], x()
    with Stages(parts.components, device="cpu"):
        assert torch.allclose(lm.generate(inputs), ref.generate(inputs), atol=1e-5)


def test_the_arguments_of_generate_reach_it(parts):
    lm, ref, inputs = parts.modules["lm"], parts.refs["lm"], x()
    with Stages(parts.components, device="cpu"):
        assert torch.allclose(lm.generate(inputs, steps=5), ref.generate(inputs, steps=5), atol=1e-5)
    assert len(lm.log) == 1 + 5


# -- loaded once, for the whole call --------------------------------------------------------------------------------------

def test_the_forward_calls_inside_generate_do_not_load_it_again(parts, monkeypatch):
    stages = Stages(parts.components, device="cpu")
    opened = count_stages(stages, monkeypatch)
    with stages:
        parts.modules["lm"].generate(x(), steps=4)
    assert opened == ["lm"]


# -- released after it -----------------------------------------------------------------------------------------------------

def test_the_component_is_given_back_when_generate_returns(parts):
    stages = Stages(parts.components, device="cpu")
    lm = parts.modules["lm"]
    with stages:
        lm.generate(x())
        assert stages.active is None and not loaded(lm)          # inside the block: it did not wait for the next component


def test_the_next_component_loads_normally_after_generate(parts):
    stages = Stages(parts.components, device="cpu")
    other, inputs = parts.modules["other"], x()
    with stages:
        parts.modules["lm"].generate(inputs)
        assert torch.allclose(other(inputs), parts.refs["other"](inputs), atol=1e-6)
        assert stages.active == "other" and loaded(other)


def test_the_component_loads_again_for_a_second_generate_and_for_a_forward(parts, monkeypatch):
    stages = Stages(parts.components, device="cpu")
    opened = count_stages(stages, monkeypatch)
    lm, ref, inputs = parts.modules["lm"], parts.refs["lm"], x()
    with stages:
        lm.generate(inputs)
        lm.generate(inputs)
        assert torch.allclose(lm(inputs), ref(inputs), atol=1e-6)
        assert stages.active == "lm"                              # a plain forward() stays loaded, as before
    assert opened == ["lm", "lm", "lm"]


def test_a_component_that_was_loaded_by_forward_is_given_back_after_generate_too(parts):
    stages = Stages(parts.components, device="cpu")
    lm, inputs = parts.modules["lm"], x()
    with stages:
        lm(inputs)
        assert stages.active == "lm"
        lm.generate(inputs)
        assert stages.active is None and not loaded(lm)


def test_an_error_in_generate_still_gives_the_component_back(tmp_path):
    parts = make_parts(tmp_path, {"lm": Failing, "other": Model})
    stages = Stages(parts.components, device="cpu")
    with stages:
        with pytest.raises(ValueError, match="generate failed"):
            parts.modules["lm"].generate(x())
        assert stages.active is None and not loaded(parts.modules["lm"])
        inputs = x()
        assert torch.allclose(parts.modules["other"](inputs), parts.refs["other"](inputs), atol=1e-6)


def test_leaving_the_block_after_generate_leaves_nothing_loaded(parts):
    with Stages(parts.components, device="cpu"):
        parts.modules["lm"].generate(x())
    assert not any(loaded(m) for m in parts.modules.values())


# -- the rest of the rules still hold ------------------------------------------------------------------------------------

def test_a_component_called_inside_generate_is_refused(tmp_path):
    parts = make_parts(tmp_path, {"lm": Calls, "other": Model})
    parts.modules["lm"].peers.append(parts.modules["other"])
    stages = Stages(parts.components, device="cpu")
    with stages:
        with pytest.raises(RuntimeError, match="'other' was called while 'lm' was running"):
            parts.modules["lm"].generate(x())


def test_a_call_outside_a_with_block_opens_the_stages_and_generate_releases_the_component(parts):
    stages = Stages(parts.components, device="cpu")
    lm = parts.modules["lm"]
    try:
        lm.generate(x())
        assert stages.active is None and not loaded(lm)
    finally:
        stages.close()


# -- which components get it ------------------------------------------------------------------------------------------------

def test_only_components_that_have_generate_get_it(parts):
    Stages(parts.components, device="cpu")
    assert "generate" in parts.modules["lm"].__dict__
    assert "generate" not in parts.modules["other"].__dict__


def test_generate_can_be_left_out_with_methods(parts):
    parts.components["lm"].methods = ("forward",)
    stages = Stages(parts.components, device="cpu")
    assert "generate" not in parts.modules["lm"].__dict__
    with stages:
        parts.modules["lm"].generate(x())                           # the placeholder's own generate: it runs inside forward()
    assert parts.modules["lm"].log[0] == ("start", False)


def test_detach_takes_generate_off(parts):
    stages = Stages(parts.components, device="cpu")
    stages.detach()
    assert "generate" not in parts.modules["lm"].__dict__
    assert type(parts.modules["lm"]).generate == Gen.generate

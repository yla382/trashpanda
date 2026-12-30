"""`to(dtype)` of a staged component: a pipeline that changes the dtype of a model in the middle of a call (diffusers upcasts an
fp16 SDXL VAE with `vae.to(torch.float32)` before it decodes) changes the dtype of its next load."""

import warnings

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers.stages import Stages  # noqa: E402

from .test_stages import Model, isolated, loaded, make_parts, x  # noqa: E402,F401  (isolated: autouse)


@pytest.fixture
def parts(tmp_path):
    return make_parts(tmp_path, {"a": Model, "b": Model})


def dtypes(module):
    """The dtype that the loaded component runs in: that of a weight outside its blocks (the blocks keep the file's dtype and
    are expanded as they run)."""
    return {module.net.embed.weight.dtype}


def test_a_dtype_given_to_to_is_the_dtype_of_the_next_load(parts):
    stages = Stages(parts.components, device="cpu")
    a = parts.modules["a"]
    with stages:
        with pytest.warns(UserWarning, match="a is asked to run in torch.bfloat16, not torch.float32"):
            assert a.to(torch.bfloat16) is a
        assert a.decode(x().to(torch.bfloat16)).dtype == torch.bfloat16
        assert dtypes(a) == {torch.bfloat16}


def test_the_placeholder_follows_so_that_its_dtype_can_be_read(parts):
    stages = Stages(parts.components, device="cpu")
    a = parts.modules["a"]
    assert next(a.parameters()).dtype == torch.float32
    with pytest.warns(UserWarning):
        a.to(dtype=torch.bfloat16)
    assert next(a.parameters()).dtype == torch.bfloat16 and stages.components["a"].options["compute_dtype"] == torch.bfloat16


def test_the_same_dtype_changes_nothing(parts):
    stages = Stages(parts.components, device="cpu")
    a = parts.modules["a"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a.to(torch.float32)
        a.to(dtype=torch.float32)
    assert stages.components["a"].options["compute_dtype"] == "fp32"


def test_the_other_components_keep_their_dtype(parts):
    stages = Stages(parts.components, device="cpu")
    with pytest.warns(UserWarning):
        parts.modules["a"].to(torch.bfloat16)
    with stages:
        parts.modules["b"].decode(x())
        assert dtypes(parts.modules["b"]) == {torch.float32}


def test_a_component_that_is_loaded_loads_again_in_the_new_dtype(parts):
    stages = Stages(parts.components, device="cpu")
    a = parts.modules["a"]
    with stages:
        a.decode(x())
        assert dtypes(a) == {torch.float32}
        with pytest.warns(UserWarning):
            assert a.to(torch.bfloat16) is a
        assert dtypes(a) == {torch.float32}                   # the weights in use are left alone
        assert a.decode(x().to(torch.bfloat16)).dtype == torch.bfloat16
        assert dtypes(a) == {torch.bfloat16}


def test_detach_gives_to_back(parts):
    stages = Stages(parts.components, device="cpu")
    a = parts.modules["a"]
    assert "to" in a.__dict__
    stages.detach()
    assert "to" not in a.__dict__
    a.to(torch.bfloat16)                                      # the module's own to(): no warning, no change in the stages
    assert stages.components["a"].options["compute_dtype"] == "fp32"


def test_the_warning_is_said_once_per_component(parts):
    stages = Stages(parts.components, device="cpu")
    a, b = parts.modules["a"], parts.modules["b"]
    with pytest.warns(UserWarning) as first:
        a.to(torch.bfloat16)
    assert len(first) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")                        # an SDXL VAE goes up and back down at every call
        a.to(torch.float32)
        a.to(torch.bfloat16)
    assert stages.components["a"].options["compute_dtype"] == torch.bfloat16     # still followed, only not said again
    with pytest.warns(UserWarning):
        b.to(torch.bfloat16)                                  # another component says its own

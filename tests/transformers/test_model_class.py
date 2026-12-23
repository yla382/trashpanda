"""TrashPandaModel with the class left out: it is the one that `architectures` in the config names."""

import sys

import pytest

torch = pytest.importorskip("torch")

from trash_panda.transformers import TrashPandaModel  # noqa: E402

from .test_model import CPU, FakeLM, reference, save, stand_in  # noqa: E402,F401  (stand_in is an autouse fixture)


@pytest.fixture
def config(stand_in, monkeypatch):
    """The config that AutoConfig answers, naming FakeLM, with FakeLM in the stand-in for transformers."""
    monkeypatch.setattr(sys.modules["transformers"], "FakeLM", FakeLM, raising=False)
    monkeypatch.setattr(sys.modules["transformers"], "NotAClass", 3, raising=False)
    stand_in.architectures = ["FakeLM", "Other"]
    return stand_in


def test_the_class_that_the_config_names_is_built(config, tmp_path):
    ref = reference(FakeLM)
    model = TrashPandaModel.from_pretrained(save(ref, tmp_path), **CPU)
    x = torch.randn(3, 16)
    assert isinstance(model, FakeLM) and torch.allclose(model(x), ref(x), atol=1e-5)


def test_the_source_can_be_given_by_keyword_and_prepare_does_the_same(config, tmp_path):
    save(reference(FakeLM), tmp_path)
    assert isinstance(TrashPandaModel.from_pretrained(source=tmp_path, **CPU), FakeLM)
    assert isinstance(TrashPandaModel.prepare(tmp_path, compute_dtype="fp32", device="cpu").model, FakeLM)


def test_a_class_that_is_given_is_used_as_it_is_whatever_the_config_names(config, tmp_path):
    class Mine(FakeLM):
        pass

    config.architectures = ["NotThere"]
    model = TrashPandaModel.from_pretrained(Mine, save(reference(FakeLM), tmp_path), **CPU)
    assert isinstance(model, Mine)


@pytest.mark.parametrize("architectures, said", [(None, "config.json .*names no class, so pass the class"),
                                                 ([], "names no class"),
                                                 (["NotThere"], "names 'NotThere', and transformers has no class"),
                                                 (["NotAClass"], "names 'NotAClass', and transformers has no class")])
def test_a_config_that_names_no_usable_class_is_refused_before_anything_is_read(config, tmp_path, architectures, said):
    config.architectures = architectures
    save(reference(FakeLM), tmp_path)
    with pytest.raises(ValueError, match=said):
        TrashPandaModel.from_pretrained(tmp_path, **CPU)


def test_a_source_that_follows_something_that_is_not_a_class_is_refused(config, tmp_path):
    with pytest.raises(TypeError, match="is not a class"):
        TrashPandaModel.from_pretrained(str(tmp_path), str(tmp_path), **CPU)

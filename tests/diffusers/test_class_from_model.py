"""TrashPandaDiffusionPipeline with the class left out: it is the one that `_class_name` in model_index.json names."""

import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers import TrashPandaDiffusionPipeline  # noqa: E402

from .test_pipeline import CPU, FakePipeline, folder, isolated, library, plans, reference  # noqa: E402,F401  (fixtures)


@pytest.fixture
def diffusers_has(monkeypatch):
    """A `diffusers` that has FakePipeline (and something that is not a class), whatever is installed."""
    module = types.ModuleType("diffusers")
    module.FakePipeline, module.NotAClass = FakePipeline, 3
    monkeypatch.setitem(sys.modules, "diffusers", module)


def name_class(folder, name):
    path = folder.path / "model_index.json"
    index = json.loads(path.read_text())
    index.pop("_class_name", None)
    if name is not None:
        index["_class_name"] = name
    path.write_text(json.dumps(index))


def test_the_class_that_model_index_names_is_built(folder, diffusers_has):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(folder.path, plans=plans(), **CPU)
    x = torch.randn(3, 16)
    assert isinstance(pipe, FakePipeline) and type(pipe).__name__ == "FakePipeline"
    assert torch.allclose(pipe(x), reference(folder, x), atol=1e-5)


def test_the_source_can_be_given_by_keyword(folder, diffusers_has):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(source=folder.path, plans=plans(), **CPU)
    assert isinstance(pipe, FakePipeline)


def test_a_class_that_is_given_is_used_as_it_is_whatever_the_folder_names(folder, diffusers_has):
    class Other(FakePipeline):
        pass

    name_class(folder, "NotThere")
    pipe = TrashPandaDiffusionPipeline.from_pretrained(Other, folder.path, plans=plans(), **CPU)
    assert isinstance(pipe, Other) and type(pipe).__name__ == "Other"


@pytest.mark.parametrize("name, said", [(None, "model_index.json names no class, so pass the class"),
                                        ("NotThere", "names 'NotThere', and diffusers has no class of that name"),
                                        ("NotAClass", "names 'NotAClass', and diffusers has no class of that name")])
def test_a_folder_that_names_no_usable_class_is_refused_before_anything_is_staged(folder, diffusers_has, name, said):
    name_class(folder, name)
    with pytest.raises(ValueError, match=said):
        TrashPandaDiffusionPipeline.from_pretrained(folder.path, plans=plans(), **CPU)


def test_a_source_that_follows_something_that_is_not_a_class_is_refused(folder, diffusers_has):
    with pytest.raises(TypeError, match="is not a class"):
        TrashPandaDiffusionPipeline.from_pretrained(str(folder.path), str(folder.path), **CPU)

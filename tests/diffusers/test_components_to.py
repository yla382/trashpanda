"""A transformers component of a staged pipeline keeps its own to() and the device it was given: only a model that goes back to the caller is guarded."""

import pytest

torch = pytest.importorskip("torch")

from trash_panda.diffusers.pipeline import staged_components  # noqa: E402

from .test_pipeline import CPU, FakePipeline, folder, isolated, library  # noqa: E402,F401  (fixtures)


def test_the_components_of_a_pipeline_are_not_guarded(folder):
    components = staged_components(FakePipeline, folder.path, **CPU)
    for name, component in components.items():
        assert "to" not in type(component.module).__dict__, name
        assert component.module.device == torch.device("cpu")

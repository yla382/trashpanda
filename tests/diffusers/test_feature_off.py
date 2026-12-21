"""A pipeline whose optional generate() feature diffusers turns on by default is called with the feature off, unless the call
says otherwise. The pipelines here are small stand-ins: the real ones need weights."""

import pytest

pytest.importorskip("torch")

from trash_panda.diffusers.pipeline import FEATURE_OFF, StagedPipelineMixin, _feature_off, _staged_class  # noqa: E402


class Stages:
    """What the mixin's `__call__` needs of the stages: a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False


def make(module, call):
    """A pipeline class in `module` with the `__call__` given, staged, and one instance with stand-in stages."""
    cls = type("Pipe", (), {"__call__": call, "__module__": module})
    pipe = _staged_class(cls).__new__(_staged_class(cls))
    pipe._trash_panda_stages = Stages()
    return cls, pipe


LONGCAT = "diffusers.pipelines.longcat_image.pipeline_longcat_image"
ERNIE = "diffusers.pipelines.ernie_image.pipeline_ernie_image"


def longcat_call(self, prompt=None, height=None, enable_prompt_rewrite=True):
    return {"prompt": prompt, "enable_prompt_rewrite": enable_prompt_rewrite}


def ernie_call(self, prompt=None, *, use_pe=True):
    return {"prompt": prompt, "use_pe": use_pe}


def test_feature_is_switched_off_by_default():
    _, pipe = make(LONGCAT, longcat_call)
    with pytest.warns(UserWarning, match="enable_prompt_rewrite"):
        assert pipe("a raccoon")["enable_prompt_rewrite"] is False


def test_keyword_only_argument():
    _, pipe = make(ERNIE, ernie_call)
    with pytest.warns(UserWarning, match="use_pe"):
        assert pipe("a raccoon")["use_pe"] is False


def test_argument_given_by_keyword_is_kept(recwarn):
    _, pipe = make(LONGCAT, longcat_call)
    assert pipe("a raccoon", enable_prompt_rewrite=True)["enable_prompt_rewrite"] is True
    assert not [w for w in recwarn if "enable_prompt_rewrite" in str(w.message)]


def test_argument_given_by_position_is_kept(recwarn):
    _, pipe = make(LONGCAT, longcat_call)
    assert pipe("a raccoon", 512, True)["enable_prompt_rewrite"] is True
    assert not [w for w in recwarn if "enable_prompt_rewrite" in str(w.message)]


def test_positional_arguments_before_the_flag_do_not_count_as_giving_it():
    _, pipe = make(LONGCAT, longcat_call)
    with pytest.warns(UserWarning):
        assert pipe("a raccoon", 512)["enable_prompt_rewrite"] is False


def test_pipeline_without_the_argument_is_left_alone(recwarn):
    """A diffusers version whose `__call__` has no such argument gets nothing injected (it would be a TypeError)."""
    def call(self, prompt=None):
        return {"prompt": prompt}

    cls, pipe = make(LONGCAT, call)
    assert _feature_off(cls) == {}
    assert pipe("a raccoon") == {"prompt": "a raccoon"}
    assert not recwarn.list


def test_pipeline_that_is_not_listed_is_left_alone(recwarn):
    def call(self, prompt=None, enable_prompt_enhancement=False):
        return {"enable_prompt_enhancement": enable_prompt_enhancement}

    cls, pipe = make("diffusers.pipelines.ltx2.pipeline_ltx2", call)
    assert _feature_off(cls) == {}
    assert pipe("a raccoon")["enable_prompt_enhancement"] is False
    assert not recwarn.list


def test_argument_that_is_var_keyword_is_not_injected():
    """`**kwargs` is not an argument by name: the flag is not there to turn off."""
    def call(self, prompt=None, **kwargs):
        return kwargs

    cls, _ = make(LONGCAT, call)
    assert _feature_off(cls) == {}


def test_class_that_has_no_module_path_is_left_alone():
    class Plain:
        def __call__(self, prompt=None, use_pe=True):
            return use_pe

    Plain.__module__ = ""
    assert _feature_off(Plain) == {}


def test_decorated_call_is_read_through_the_decorator():
    """diffusers puts `@torch.no_grad()` on `__call__`: the signature is that of the function under it."""
    import functools

    def decorate(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            return function(*args, **kwargs)
        return wrapper

    cls, pipe = make(ERNIE, decorate(ernie_call))
    assert _feature_off(cls) == {"use_pe": (1, False)}
    with pytest.warns(UserWarning):
        assert pipe("a raccoon")["use_pe"] is False


def test_the_map_names_the_two_pipelines_and_their_off_values():
    assert FEATURE_OFF == {"longcat_image": {"enable_prompt_rewrite": False}, "ernie_image": {"use_pe": False}}


def test_mixin_alone_has_nothing_to_switch_off():
    assert StagedPipelineMixin._trash_panda_feature_off == {}

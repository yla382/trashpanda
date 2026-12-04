"""The renames that a diffusers model's own hook gives to the keys of an older file."""

import pytest

from trash_panda.diffusers.renames import diffusers_renames


class WithHook:
    """A model with the hook of diffusers' base class in a short form: an old attention block under `path`."""

    def __init__(self, path="mid.attn"):
        self.path = path
        self.touched = False

    def _fix_state_dict_keys_on_load(self, state_dict):
        self.touched = True
        for old, new in (("query", "to_q"), ("proj_attn", "to_out.0")):
            for kind in ("weight", "bias"):
                if f"{self.path}.{old}.{kind}" in state_dict:
                    state_dict[f"{self.path}.{new}.{kind}"] = state_dict.pop(f"{self.path}.{old}.{kind}")
        return state_dict


OLD = ["mid.attn.query.weight", "mid.attn.query.bias", "mid.attn.proj_attn.weight", "mid.norm.weight"]


def test_a_model_without_the_hook_has_no_renames():
    assert diffusers_renames(object(), OLD) == {}


def test_the_keys_that_the_hook_renames_are_returned_with_their_new_names_and_the_others_are_left_out():
    assert diffusers_renames(WithHook(), OLD) == {
        "mid.attn.query.weight": "mid.attn.to_q.weight",
        "mid.attn.query.bias": "mid.attn.to_q.bias",
        "mid.attn.proj_attn.weight": "mid.attn.to_out.0.weight",
    }


def test_a_file_that_is_already_in_the_new_layout_has_no_renames():
    assert diffusers_renames(WithHook(), ["mid.attn.to_q.weight", "mid.attn.to_out.0.weight", "mid.norm.weight"]) == {}


def test_the_model_and_the_given_keys_are_not_changed():
    model, keys = WithHook(), list(OLD)
    diffusers_renames(model, keys)
    assert model.touched is False                              # the hook ran on a copy
    assert keys == OLD


def test_the_keys_can_be_given_as_any_iterable_once():
    assert diffusers_renames(WithHook(), (key for key in OLD)) == diffusers_renames(WithHook(), OLD)


def test_a_hook_that_drops_a_key_or_puts_something_else_in_its_place_adds_no_rename():
    class Odd:
        def _fix_state_dict_keys_on_load(self, state_dict):
            state_dict.pop("a")
            state_dict["c"] = 42                                # a value that is not one of the keys
            state_dict["b2"] = state_dict.pop("b")

    assert diffusers_renames(Odd(), ["a", "b"]) == {"b": "b2"}


def test_a_hook_that_fails_gives_a_warning_and_no_renames():
    class Broken:
        def _fix_state_dict_keys_on_load(self, state_dict):
            raise RuntimeError("changed in another version")

    with pytest.warns(UserWarning, match="Broken.*changed in another version"):
        assert diffusers_renames(Broken(), OLD) == {}


def test_a_model_that_cannot_be_copied_gives_a_warning_and_no_renames():
    class NoCopy(WithHook):
        def __deepcopy__(self, memo):
            raise TypeError("cannot copy")

    with pytest.warns(UserWarning, match="NoCopy.*cannot copy"):
        assert diffusers_renames(NoCopy(), OLD) == {}


def test_a_model_that_changes_itself_in_the_hook_is_not_changed():
    class Disables:
        def __init__(self):
            self.encoder = "on"

        def _fix_state_dict_keys_on_load(self, state_dict):
            if not any(key.startswith("encoder.") for key in state_dict):
                self.encoder = None                              # as the VAE of Cosmos 3 audio does

    model = Disables()
    assert diffusers_renames(model, ["decoder.w"]) == {}
    assert model.encoder == "on"

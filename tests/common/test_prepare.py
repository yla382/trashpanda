"""Getting a model ready to load: the checked pairing of names, the kept buffers, the ties and the shim."""

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from trash_panda.common.meta import empty_weights  # noqa: E402
from trash_panda.common.names import NameMismatch  # noqa: E402
from trash_panda.common.prepare import prepare_model  # noqa: E402
from trash_panda.diffusers.renames import diffusers_renames  # noqa: E402

CPU = dict(device=torch.device("cpu"), dtype=torch.float32)


def hook_renamer(model, keys):
    """What the pipeline gives for a diffusers component: the renames of the model's own hook, and no conversions."""
    return diffusers_renames(model, keys), {}


def write(folder, state, name="a.safetensors"):
    save_file(state, str(folder / name))
    return folder / name


def linear(*names):
    module = nn.Module()
    for name in names:
        setattr(module, name, nn.Linear(2, 2, bias=False))
    return module


def test_a_file_whose_names_agree_with_the_model_needs_no_map(tmp_path):
    prepared = prepare_model(linear("proj"), write(tmp_path, {"proj.weight": torch.zeros(2, 2)}), **CPU)
    assert prepared.key_map is None and prepared.pairing.renamed == {} and prepared.kept == []


def test_a_complete_file_is_not_paired_at_all_when_it_does_not_have_to_be(tmp_path):
    prepared = prepare_model(linear("proj"), write(tmp_path, {"proj.weight": torch.zeros(2, 2)}), always_pair=False, **CPU)
    assert prepared.key_map is None and prepared.pairing is None


def test_the_renamer_is_not_called_for_a_complete_file(tmp_path):
    calls = []
    prepare_model(linear("proj"), write(tmp_path, {"proj.weight": torch.zeros(2, 2)}), always_pair=False,
                  renamer=lambda m, k: calls.append(1) or ({}, {}), **CPU)
    assert calls == []


def test_a_prefix_that_the_file_has_and_the_model_does_not_is_taken_off(tmp_path):
    path = write(tmp_path, {"text_model.proj.weight": torch.zeros(2, 2), "text_projection.weight": torch.zeros(2, 2)})
    prepared = prepare_model(linear("proj", "text_projection"), path, always_pair=False, **CPU)
    assert prepared.key_map == {"text_model.proj.weight": "proj.weight"}               # the other is the model's own name


def test_a_prefix_that_the_model_has_and_the_file_does_not_is_put_on(tmp_path):
    module = nn.Module()
    module.text_model = linear("proj")
    prepared = prepare_model(module, write(tmp_path, {"proj.weight": torch.zeros(2, 2)}), always_pair=False, **CPU)
    assert prepared.key_map == {"proj.weight": "text_model.proj.weight"}


def test_a_file_that_lacks_a_weight_of_the_model_is_refused_with_a_list_before_anything_loads(tmp_path):
    path = write(tmp_path, {"proj.weight": torch.zeros(2, 2)})
    with pytest.raises(NameMismatch, match=r"1 model weights are not in the file, e\.g\. other\.weight"):
        prepare_model(linear("proj", "other"), path, always_pair=False, **CPU)


def test_a_tensor_of_another_shape_is_refused_before_anything_loads(tmp_path):
    path = write(tmp_path, {"text_model.proj.weight": torch.zeros(3, 3)})
    with pytest.raises(NameMismatch, match="another shape"):
        prepare_model(linear("proj"), path, always_pair=False, **CPU)


def test_the_callers_key_map_goes_first_and_is_not_skipped_for_a_complete_file(tmp_path):
    path = write(tmp_path, {"proj.weight": torch.zeros(2, 2), "old.weight": torch.ones(2, 2)})
    prepared = prepare_model(linear("proj"), path, always_pair=False, key_map={"old.weight": "proj.weight", "proj.weight": "x"},
                             **CPU)
    assert prepared.key_map == {"old.weight": "proj.weight"} and prepared.pairing.unused == ["proj.weight"]


# -- the hook of a diffusers model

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


OLD_FILE = {"attn.query.weight": torch.zeros(2, 2), "norm.weight": torch.zeros(2, 2)}


def test_a_rename_that_the_models_own_hook_gives_is_used(tmp_path):
    prepared = prepare_model(OldAttention(), write(tmp_path, OLD_FILE), renamer=hook_renamer, always_pair=False, **CPU)
    assert prepared.key_map == {"attn.query.weight": "attn.to_q.weight"}


def test_a_rename_of_the_hook_to_a_name_that_the_model_does_not_have_is_not_used_and_the_weight_stays_missing(tmp_path):
    with pytest.raises(NameMismatch, match=r"attn\.to_q\.weight"):
        prepare_model(OldAttention(target="nowhere.weight"), write(tmp_path, OLD_FILE), renamer=hook_renamer,
                      always_pair=False, **CPU)


def test_the_hook_is_used_only_when_a_renamer_asks_for_it(tmp_path):
    with pytest.raises(NameMismatch):
        prepare_model(OldAttention(), write(tmp_path, OLD_FILE), always_pair=False, **CPU)       # no renamer: no hook


def test_the_hook_is_not_called_when_the_file_has_every_weight_of_the_model(tmp_path):
    OldAttention.calls.clear()
    path = write(tmp_path, {"attn.to_q.weight": torch.zeros(2, 2), "norm.weight": torch.zeros(2, 2)})
    assert prepare_model(OldAttention(), path, renamer=hook_renamer, always_pair=False, **CPU).key_map is None
    assert OldAttention.calls == []


# -- buffers, ties, the shim

class WithBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)
        self.register_buffer("table", torch.arange(4.0), persistent=False)


class Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(5, 2)
        self.head = nn.Linear(2, 5, bias=False)
        self.head.weight = self.embed.weight


def test_the_buffers_that_the_file_has_nothing_for_are_found_and_the_ties_too(tmp_path):
    with empty_weights():
        model = WithBuffer()
    prepared = prepare_model(model, write(tmp_path, {"proj.weight": torch.zeros(2, 2)}), **CPU)
    assert prepared.kept == ["table"] and prepared.ties == [] and prepared.pairing.optional == ["table"]
    with empty_weights():
        tied = Tied()
    prepared = prepare_model(tied, write(tmp_path, {"embed.weight": torch.zeros(5, 2)}, "b.safetensors"), **CPU)
    assert prepared.ties == [["embed.weight", "head.weight"]]


def test_the_model_says_the_dtype_and_the_device_it_runs_in(tmp_path):
    with empty_weights():
        model = WithBuffer()
    prepared = prepare_model(model, write(tmp_path, {"proj.weight": torch.zeros(2, 2)}), device=torch.device("cpu"),
                             dtype=torch.bfloat16)
    assert prepared.model is model and model.dtype == torch.bfloat16 and model.device == torch.device("cpu")
    assert prepared.device == torch.device("cpu") and prepared.dtype == torch.bfloat16

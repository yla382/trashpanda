"""Pairing the names of a file with the names of a model, and refusing what cannot be paired exactly."""

import pytest

from ..transformers.fakes import Converter, Renaming, library
from trash_panda.common.from_transformers import library_renames
from trash_panda.common.names import NameMismatch, check_supported, pair_names

S = (2, 2)


def shapes(*names, shape=S):
    return {name: shape for name in names}


# -- pair_names: which tensor fills which weight

def test_a_file_with_the_models_own_names_needs_no_rename():
    pairing = pair_names(shapes("a.w", "b.w"), shapes("a.w", "b.w"))
    assert pairing.names == {"a.w": "a.w", "b.w": "b.w"} and pairing.renamed == {} and pairing.key_map() is None


def test_a_rename_that_the_library_gives_is_used():
    pairing = pair_names(shapes("a.w"), shapes("text_model.a.w"), renames={"text_model.a.w": "a.w"})
    assert pairing.renamed == {"text_model.a.w": "a.w"} and pairing.key_map() == {"text_model.a.w": "a.w"}


def test_without_the_library_a_first_part_that_the_file_has_and_the_model_does_not_is_taken_off():
    assert pair_names(shapes("a.w"), shapes("text_model.a.w")).renamed == {"text_model.a.w": "a.w"}


def test_without_the_library_a_first_part_that_the_model_has_and_the_file_does_not_is_put_on():
    assert pair_names(shapes("text_model.a.w"), shapes("a.w")).renamed == {"a.w": "text_model.a.w"}


def test_the_callers_key_map_goes_before_the_library():
    pairing = pair_names(shapes("a.w", "b.w"), shapes("x", "b.w"), renames={"x": "b.w"}, key_map={"x": "a.w"})
    assert pairing.names == {"x": "a.w", "b.w": "b.w"}                    # the library said b.w; the caller's a.w wins
    as_function = pair_names(shapes("a.w", "b.w"), shapes("x", "b.w"), renames={"x": "b.w"}, key_map=lambda key: "a.w" if key == "x" else key)
    assert as_function.names == pairing.names


def test_an_unknown_key_fills_nothing_and_is_reported_not_refused():
    pairing = pair_names(shapes("a.w"), shapes("a.w", "old.rotary_emb.inv_freq"))
    assert pairing.unused == ["old.rotary_emb.inv_freq"] and pairing.names == {"a.w": "a.w"}


def test_a_weight_that_the_file_does_not_have_is_refused_with_its_name():
    with pytest.raises(NameMismatch, match=r"1 model weights are not in the file, e\.g\. b\.w"):
        pair_names(shapes("a.w", "b.w"), shapes("a.w"))


def test_a_tensor_of_another_shape_than_its_weight_is_refused():
    with pytest.raises(NameMismatch, match=r"another shape.*a\.w \(2, 2\) <- a\.w \(3, 3\)"):
        pair_names(shapes("a.w"), shapes("a.w", shape=(3, 3)))


def test_a_tensor_that_the_library_would_fuse_or_split_is_refused_with_its_pattern():
    with pytest.raises(NameMismatch, match=r"conversion that renaming cannot do.*qkv\.w \(qkv\.\)"):
        pair_names(shapes("q.w"), shapes("qkv.w"), converted={"qkv.w": "qkv."})


def test_two_tensors_for_one_weight_are_refused():
    with pytest.raises(NameMismatch, match="more than one tensor"):
        pair_names(shapes("a.w"), shapes("x", "y"), key_map=lambda key: "a.w")


def test_every_problem_is_listed_in_one_message():
    with pytest.raises(NameMismatch) as err:
        pair_names(shapes("a.w", "b.w"), {"a.w": (9, 9)})
    assert "another shape" in str(err.value) and "not in the file" in str(err.value)


# -- the tensors of a ComfyUI int8 weight

def test_the_scale_and_the_json_of_an_int8_weight_fill_nothing_and_are_not_reported():
    file = shapes("a.w", "a.w_scale", "a.comfy_quant", "b.w")
    pairing = pair_names(shapes("a.w", "b.w"), file)
    assert pairing.names == {"a.w": "a.w", "b.w": "b.w"} and pairing.unused == []
    assert "fill nothing" not in pairing.summary()


def test_a_scale_that_has_no_weight_next_to_it_is_still_reported():
    pairing = pair_names(shapes("a.w"), shapes("a.w", "x_scale", "other.w_scale"))
    assert pairing.unused == ["other.w_scale", "x_scale"]


def test_an_int8_weight_under_a_renamed_prefix_is_paired_with_its_scale_and_json_left_out():
    file = shapes("text_model.a.w", "text_model.a.w_scale", "text_model.a.comfy_quant")
    pairing = pair_names(shapes("a.w"), file)
    assert pairing.renamed == {"text_model.a.w": "a.w"} and pairing.unused == []


# -- ties

TIES = [["embed.w", "head.w"]]


def test_a_file_that_has_only_the_other_name_of_a_tied_weight_fills_it():
    pairing = pair_names(shapes("embed.w"), shapes("head.w"), ties=TIES)
    assert pairing.names == {"head.w": "embed.w"} and pairing.key_map() == {"head.w": "embed.w"}


def test_a_file_that_has_both_names_of_a_tied_weight_uses_the_models_and_leaves_the_copy():
    pairing = pair_names(shapes("embed.w"), shapes("embed.w", "head.w"), ties=TIES)
    assert pairing.names == {"embed.w": "embed.w"} and pairing.unused == ["head.w"] and pairing.key_map() is None


def test_two_tensors_under_the_models_own_names_for_a_tied_weight_are_refused():
    with pytest.raises(NameMismatch, match="more than one tensor"):
        pair_names(shapes("a.w"), shapes("x", "y"), ties=[["a.w", "b.w"]], key_map=lambda key: "a.w")


# -- buffers

def test_a_buffer_that_the_file_lacks_is_listed_and_not_refused():
    pairing = pair_names(shapes("a.w"), shapes("a.w"), optional_shapes={"rot.inv_freq": (4,)})
    assert pairing.optional == ["rot.inv_freq"]


def test_a_buffer_that_the_file_has_is_paired_with_its_shape_checked():
    assert pair_names(shapes("a.w"), {"a.w": S, "ids": (4,)}, optional_shapes={"ids": (4,)}).names["ids"] == "ids"
    with pytest.raises(NameMismatch, match="another shape"):
        pair_names(shapes("a.w"), {"a.w": S, "ids": (5,)}, optional_shapes={"ids": (4,)})


def test_the_summary_says_how_many_tensors_were_paired_and_renamed():
    pairing = pair_names(shapes("a.w", "b.w"), shapes("text_model.a.w", "b.w", "x"))
    text = pairing.summary()
    assert "2 tensors paired" in text and "1 of them under another name" in text and "text_model.a.w -> a.w" in text
    assert "1 tensors of the file fill nothing" in text


# -- library_renames: what transformers itself would do

class FakeModel:
    def __init__(self, *names, prefix=""):
        self._names, self.base_model_prefix = names, prefix

    def state_dict(self):
        return {name: object() for name in self._names}


def test_the_renamings_of_the_library_are_applied_to_the_keys_of_the_file():
    renamed, converted = library_renames(FakeModel("a.w"), ["text_model.a.w", "a.w"],
                                         library([Renaming("text_model.", "")]))
    assert renamed == {"text_model.a.w": "a.w"} and converted == {}


def test_a_key_that_a_converter_matches_is_reported_as_converted_and_not_renamed():
    renamed, converted = library_renames(FakeModel("q.w"), ["qkv.w"], library([Converter("qkv.", "q.")]))
    assert converted == {"qkv.w": "qkv."} and renamed == {}


def test_a_key_that_is_a_name_of_the_model_stays_when_a_rule_would_take_it_elsewhere():
    renamed, converted = library_renames(FakeModel("a.w"), ["a.w"], library([Renaming("a.", "zz.")]))
    assert renamed == {} and converted == {}


def test_the_base_model_prefix_is_put_on_when_the_model_has_it_and_the_file_does_not():
    renamed, _ = library_renames(FakeModel("model.a.w", prefix="model"), ["a.w"], library())
    assert renamed == {"a.w": "model.a.w"}


def test_a_library_that_fails_gives_a_warning_and_no_renames():
    broken = library()
    broken.get_model_conversion_mapping = lambda model: 1 / 0
    with pytest.warns(UserWarning, match="renaming rules of transformers could not be used for FakeModel.*ZeroDivisionError"):
        assert library_renames(FakeModel("a.w"), ["a.w"], broken) == ({}, {})


# -- check_supported

def test_float_weights_and_a_missing_quantization_config_are_supported():
    check_supported(["model.embed.weight", "model.layers.0.q_proj.weight"], None)
    check_supported([], {})


@pytest.mark.parametrize("key", ["l.qweight", "l.qzeros", "l.absmax", "l.quant_map", "l.weight_scale_inv"])
def test_weights_in_a_format_that_is_not_read_are_refused_with_the_key(key):
    with pytest.raises(NotImplementedError, match=key):
        check_supported(["a.weight", key])


def test_a_quantization_config_is_refused_with_its_method():
    with pytest.raises(NotImplementedError, match="gptq"):
        check_supported([], {"quant_method": "gptq"})

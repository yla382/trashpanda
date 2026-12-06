"""Finding the weight files of a Hugging Face style folder: the plain weights, a variant, and sharded weights."""

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from trash_panda.common.weights import find_weights  # noqa: E402
from trash_panda.diffusers.weights import read_model_index  # noqa: E402
from trash_panda.offload.checkpoint import Checkpoint  # noqa: E402


def write(folder, name, value):
    """A safetensors file whose one tensor `w` holds `value`, so that a test can tell which file was read."""
    save_file({"w": torch.full((2,), float(value))}, str(folder / name))


def write_sharded(folder, shards, index, value):
    """One shard file for each name in `shards`, each holding a tensor `t<i>` of `value`, and the index json that lists them."""
    weight_map = {}
    for i, name in enumerate(shards):
        save_file({f"t{i}": torch.full((2,), float(value))}, str(folder / name))
        weight_map[f"t{i}"] = name
    (folder / index).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")


def read(path):
    ck = Checkpoint(path)
    return {key: ck.get_tensor(key)[0].item() for key in ck.keys()}


@pytest.mark.parametrize("stem", ["diffusion_pytorch_model", "model"])
def test_a_plain_file_is_found(tmp_path, stem):
    write(tmp_path, f"{stem}.safetensors", 1)
    assert find_weights(tmp_path) == tmp_path / f"{stem}.safetensors"


def test_the_diffusers_name_wins_over_the_transformers_name(tmp_path):
    write(tmp_path, "model.safetensors", 1)
    write(tmp_path, "diffusion_pytorch_model.safetensors", 2)
    assert find_weights(tmp_path).name == "diffusion_pytorch_model.safetensors"


def test_the_stems_can_be_given(tmp_path):
    write(tmp_path, "model.safetensors", 1)
    write(tmp_path, "diffusion_pytorch_model.safetensors", 2)
    assert find_weights(tmp_path, stems=("model",)).name == "model.safetensors"


@pytest.mark.parametrize("stem", ["diffusion_pytorch_model", "model"])
def test_a_variant_is_chosen_when_the_plain_weights_are_there_too(tmp_path, stem):
    write(tmp_path, f"{stem}.safetensors", 1)
    write(tmp_path, f"{stem}.fp16.safetensors", 2)
    assert read(find_weights(tmp_path, "fp16")) == {"w": 2.0}
    assert read(find_weights(tmp_path)) == {"w": 1.0}
    assert read(find_weights(tmp_path, None)) == {"w": 1.0}
    assert read(find_weights(tmp_path, "")) == {"w": 1.0}                       # an empty variant is no variant


def test_a_single_file_wins_over_an_index(tmp_path):
    write(tmp_path, "model.safetensors", 1)
    write_sharded(tmp_path, ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
                  "model.safetensors.index.json", 2)
    assert find_weights(tmp_path).name == "model.safetensors"


@pytest.mark.parametrize("stem", ["diffusion_pytorch_model", "model"])
def test_sharded_weights_are_found_by_their_index_and_read_from_the_right_shards(tmp_path, stem):
    write_sharded(tmp_path, [f"{stem}-00001-of-00002.safetensors", f"{stem}-00002-of-00002.safetensors"],
                  f"{stem}.safetensors.index.json", 1)
    write_sharded(tmp_path, [f"{stem}.fp16-00001-of-00002.safetensors", f"{stem}.fp16-00002-of-00002.safetensors"],
                  f"{stem}.safetensors.index.fp16.json", 2)
    plain, fp16 = find_weights(tmp_path), find_weights(tmp_path, "fp16")
    assert plain.name == f"{stem}.safetensors.index.json"
    assert fp16.name == f"{stem}.safetensors.index.fp16.json"
    assert read(plain) == {"t0": 1.0, "t1": 1.0}                                # the variant's shards are in the folder too
    assert read(fp16) == {"t0": 2.0, "t1": 2.0}


def test_a_path_that_is_a_file_is_returned_as_it_is(tmp_path):
    write(tmp_path, "anything.safetensors", 1)
    assert find_weights(tmp_path / "anything.safetensors", variant="fp16") == tmp_path / "anything.safetensors"


def test_a_variant_that_is_not_there_lists_the_variants_that_are(tmp_path):
    write(tmp_path, "model.safetensors", 1)
    write(tmp_path, "model.fp16.safetensors", 2)
    write(tmp_path, "model.ema.safetensors", 3)
    with pytest.raises(FileNotFoundError, match=r"no 'bf16' weights.*\['ema', 'fp16'\]"):
        find_weights(tmp_path, "bf16")


def test_the_variants_are_read_from_shards_and_indexes_too(tmp_path):
    write(tmp_path, "model.fp16-00001-of-00002.safetensors", 1)                                  # a shard of a variant
    (tmp_path / "diffusion_pytorch_model.safetensors.index.bf16.json").write_text("{}", encoding="utf-8")   # an index of one
    with pytest.raises(FileNotFoundError, match=r"\['bf16', 'fp16'\]"):
        find_weights(tmp_path, "ema")


def test_a_variant_asked_for_when_only_the_plain_weights_are_there_says_so(tmp_path):
    write(tmp_path, "model.safetensors", 1)
    with pytest.raises(FileNotFoundError, match="only the plain weights .*model.safetensors.* leave the variant out"):
        find_weights(tmp_path, "fp16")


def test_no_variant_asked_for_when_only_variants_are_there_says_so(tmp_path):
    write(tmp_path, "model.fp16.safetensors", 1)
    with pytest.raises(FileNotFoundError, match=r"no plain weights.*\['fp16'\].*pass variant="):
        find_weights(tmp_path)


def test_weights_in_another_format_are_named(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="only safetensors are read.*pytorch_model.bin"):
        find_weights(tmp_path)


def test_an_empty_folder_and_a_missing_path_are_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="looked for diffusion_pytorch_model, model"):
        find_weights(tmp_path)
    with pytest.raises(FileNotFoundError, match="not a file or a folder"):
        find_weights(tmp_path / "nothing")


# -- read_model_index

def test_the_components_that_have_a_folder_are_listed_in_the_order_of_the_file(tmp_path):
    index = {
        "_class_name": "StableDiffusion3Pipeline",
        "_diffusers_version": "0.30.0",
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        "text_encoder": ["transformers", "CLIPTextModelWithProjection"],
        "image_encoder": [None, None],                                          # saved without
        "transformer": ["diffusers", "SD3Transformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],                                  # no folder in this test
    }
    (tmp_path / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    for name in ("scheduler", "text_encoder", "transformer", "image_encoder"):
        (tmp_path / name).mkdir()
    found = read_model_index(tmp_path)
    assert list(found) == ["scheduler", "text_encoder", "transformer"]
    assert found["text_encoder"] == ("transformers", "CLIPTextModelWithProjection")
    assert found["transformer"] == ("diffusers", "SD3Transformer2DModel")


def test_a_folder_without_model_index_is_not_a_pipeline(tmp_path):
    with pytest.raises(FileNotFoundError, match="model_index.json"):
        read_model_index(tmp_path)

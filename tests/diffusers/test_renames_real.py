"""The renames that the hook of a real diffusers model gives. Skipped where diffusers is not installed (the tests of the
function with fake models are in test_renames.py and always run)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers import AutoencoderKL, UNet2DModel  # noqa: E402

from trash_panda.diffusers.meta import empty_weights  # noqa: E402
from trash_panda.diffusers.renames import diffusers_renames  # noqa: E402

OLD_NAMES = {"to_q": "query", "to_k": "key", "to_v": "value", "to_out.0": "proj_attn"}


def tiny_vae():
    with empty_weights():
        return AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
                             up_block_types=("UpDecoderBlock2D",), block_out_channels=(8,), layers_per_block=1,
                             latent_channels=4, norm_num_groups=4, sample_size=8)


def old_name(key):
    """The name that an older version of diffusers saved the weight of a mid-block attention under."""
    for new, old in OLD_NAMES.items():
        if f".attentions.0.{new}." in key:
            return key.replace(f".attentions.0.{new}.", f".attentions.0.{old}.")
    return key


def test_the_old_attention_names_of_a_real_vae_are_renamed_as_diffusers_does():
    vae = tiny_vae()
    new_keys = list(vae.state_dict())
    old_keys = [old_name(key) for key in new_keys]
    renames = diffusers_renames(vae, old_keys)
    attention = [key for key in new_keys if ".attentions.0." in key and any(f".{n}." in key for n in OLD_NAMES)]
    assert attention, "the tiny VAE has no mid-block attention to rename"
    assert renames == {old_name(key): key for key in attention}
    assert all(old != new for old, new in renames.items())


def test_a_real_vae_whose_file_has_the_current_names_has_no_renames():
    vae = tiny_vae()
    assert diffusers_renames(vae, list(vae.state_dict())) == {}


def test_the_result_is_the_same_as_calling_the_hook_on_a_real_state_dict():
    import copy

    vae = tiny_vae()
    old_keys = [old_name(key) for key in vae.state_dict()]
    state = {key: key for key in old_keys}
    copy.deepcopy(vae)._fix_state_dict_keys_on_load(state)
    assert set(diffusers_renames(vae, old_keys).values()) == set(state) - set(old_keys)


def test_a_real_vae_is_left_on_the_meta_device_and_unchanged():
    vae = tiny_vae()
    before = {name: tuple(p.shape) for name, p in vae.named_parameters()}
    diffusers_renames(vae, [old_name(key) for key in vae.state_dict()])
    assert all(p.is_meta for p in vae.parameters())
    assert {name: tuple(p.shape) for name, p in vae.named_parameters()} == before


def test_a_model_of_diffusers_without_old_attention_blocks_has_no_renames():
    with empty_weights():
        unet = UNet2DModel(sample_size=8, in_channels=3, out_channels=3, layers_per_block=1, block_out_channels=(8, 16),
                           down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D"),
                           norm_num_groups=4)
    assert diffusers_renames(unet, list(unet.state_dict())) == {}

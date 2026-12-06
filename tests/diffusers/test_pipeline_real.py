"""TrashPandaDiffusionPipeline with real diffusers: a tiny DDPMPipeline, saved and loaded back. Skipped where diffusers is not installed."""

import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("diffusers")

from diffusers import AutoencoderKL, DDPMPipeline, DDPMScheduler, DiffusionPipeline, UNet2DModel  # noqa: E402
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402

from trash_panda.diffusers import TrashPandaDiffusionPipeline  # noqa: E402


@pytest.fixture
def saved(tmp_path):
    """A DDPMPipeline of a tiny UNet and a scheduler, saved to a folder with safetensors weights."""
    torch.manual_seed(0)
    unet = UNet2DModel(sample_size=8, in_channels=3, out_channels=3, layers_per_block=2, block_out_channels=(8, 16),
                       down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D"),
                       norm_num_groups=4)
    DDPMPipeline(unet=unet, scheduler=DDPMScheduler(num_train_timesteps=10)).save_pretrained(tmp_path)
    return tmp_path


class MiniPipeline(DiffusionPipeline):
    """A pipeline of two models of diffusers, a UNet and a VAE, that runs them in turn the way the large ones do: a
    denoising loop, then `vae.decode()`, which does not go through forward()."""

    model_cpu_offload_seq = "unet->vae"

    def __init__(self, unet: UNet2DModel, vae: AutoencoderKL, scheduler: DDPMScheduler):
        super().__init__()
        self.register_modules(unet=unet, vae=vae, scheduler=scheduler)
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)       # read when the pipeline is made

    @torch.no_grad()
    def __call__(self, generator=None, num_inference_steps=2):
        device = self._execution_device
        latents = randn_tensor((1, 4, 8, 8), generator=generator, device=device, dtype=self.unet.dtype)
        self.scheduler.set_timesteps(num_inference_steps)
        for t in self.scheduler.timesteps:
            noise = self.unet(latents, t).sample
            latents = self.scheduler.step(noise, t, latents, generator=generator).prev_sample
        image = self.vae.decode(latents / self.vae.config.scaling_factor, return_dict=False)[0]
        self.maybe_free_model_hooks()
        return image


@pytest.fixture
def saved_mini(tmp_path):
    torch.manual_seed(0)
    unet = UNet2DModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=2, block_out_channels=(8, 16),
                       down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D"),
                       norm_num_groups=4)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
                        up_block_types=("UpDecoderBlock2D",), block_out_channels=(8,), latent_channels=4,
                        norm_num_groups=4, layers_per_block=1, sample_size=8)
    MiniPipeline(unet=unet, vae=vae, scheduler=DDPMScheduler(num_train_timesteps=10)).save_pretrained(tmp_path)
    return tmp_path


def test_two_models_run_in_turn_and_the_vae_decode_starts_its_stage(saved_mini):
    expected = MiniPipeline.from_pretrained(saved_mini)(generator=torch.manual_seed(0))
    pipe = TrashPandaDiffusionPipeline.from_pretrained(MiniPipeline, saved_mini, compute_dtype="fp32")
    assert list(pipe.stages.components) == ["unet", "vae"] and pipe.vae_scale_factor == 1
    assert torch.allclose(pipe(generator=torch.manual_seed(0)), expected, atol=1e-4)
    assert all(p.is_meta for m in (pipe.unet, pipe.vae) for p in m.parameters()) and pipe.stages.active is None
    assert torch.allclose(pipe(generator=torch.manual_seed(0)), expected, atol=1e-4)      # and again


def test_a_vae_saved_with_the_old_attention_names_gives_the_same_output(saved_mini):
    """The file of an older diffusers names the attention weights query, key, value and proj_attn: the model's own hook
    knows the new names, and the pipeline uses what it says."""
    from safetensors.torch import load_file, save_file

    expected = MiniPipeline.from_pretrained(saved_mini)(generator=torch.manual_seed(0))
    path = saved_mini / "vae" / "diffusion_pytorch_model.safetensors"
    state = load_file(str(path))
    old = {"to_q": "query", "to_k": "key", "to_v": "value", "to_out.0": "proj_attn"}
    renamed = {}
    for key, value in state.items():
        for new, name in old.items():
            if f".attentions.0.{new}." in key:
                key = key.replace(f".attentions.0.{new}.", f".attentions.0.{name}.")
                break
        renamed[key] = value
    assert set(renamed) != set(state)                          # the file really has the old names
    save_file(renamed, str(path))
    pipe = TrashPandaDiffusionPipeline.from_pretrained(MiniPipeline, saved_mini, compute_dtype="fp32", device="cpu")
    assert pipe.stages.components["vae"].key_map is not None
    assert torch.allclose(pipe(generator=torch.manual_seed(0)), expected, atol=1e-4)


def test_the_dtype_of_the_placeholder_is_the_one_the_blocks_run_in(saved_mini):
    expected = MiniPipeline.from_pretrained(saved_mini)(generator=torch.manual_seed(0))
    pipe = TrashPandaDiffusionPipeline.from_pretrained(MiniPipeline, saved_mini, compute_dtype="bf16")
    got = pipe(generator=torch.manual_seed(0))                  # the noise is made in unet.dtype: bf16, like the weights
    assert pipe.unet.dtype == torch.bfloat16 and got.shape == expected.shape and torch.isfinite(got.float()).all()
    assert (got.float() - expected).abs().max() < 0.25 * expected.abs().max() + 0.05


def test_offload_can_leave_a_component_to_the_normal_loading(saved_mini):
    with pytest.raises(ValueError, match="variant=fp16"):                  # diffusers: no component has that variant
        TrashPandaDiffusionPipeline.from_pretrained(MiniPipeline, saved_mini, variant="fp16", offload=["unet"])
    pipe = TrashPandaDiffusionPipeline.from_pretrained(MiniPipeline, saved_mini, compute_dtype="fp32", offload=["vae"])
    assert list(pipe.stages.components) == ["vae"]                # the UNet loads the normal way, the VAE is staged
    assert not any(p.is_meta for p in pipe.unet.parameters())


def images(pipe):
    return pipe(generator=torch.manual_seed(0), num_inference_steps=3, output_type="np").images


def test_the_images_equal_those_of_the_normal_pipeline(saved):
    expected = images(DDPMPipeline.from_pretrained(saved))
    pipe = TrashPandaDiffusionPipeline.from_pretrained(DDPMPipeline, saved, compute_dtype="fp32")
    assert np.allclose(images(pipe), expected, atol=1e-4)
    assert np.allclose(images(pipe), expected, atol=1e-4)                       # and again, the model loads again


def test_the_unet_is_a_placeholder_that_is_loaded_for_the_call_only(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(DDPMPipeline, saved, compute_dtype="fp32")
    assert all(p.is_meta for p in pipe.unet.parameters())
    images(pipe)
    assert all(p.is_meta for p in pipe.unet.parameters()) and pipe.stages.active is None
    assert list(pipe.stages.plans) == ["unet"]


def test_the_pipeline_is_a_ddpm_pipeline_and_its_config_names_the_original_class(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(DDPMPipeline, saved, compute_dtype="fp32")
    assert isinstance(pipe, DDPMPipeline) and type(pipe).__name__ == "DDPMPipeline"
    written = json.loads(pipe.to_json_string())                              # what save_pretrained() writes as model_index.json
    assert written["_class_name"] == "DDPMPipeline"
    assert isinstance(pipe.unet, UNet2DModel) and type(pipe.unet).__name__ == "UNet2DModel"
    assert written["unet"] == ["diffusers", "UNet2DModel"]


def test_the_placeholder_reports_the_dtype_it_runs_in_and_the_execution_device(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(DDPMPipeline, saved, compute_dtype="bf16", device="cpu")
    assert pipe.unet.dtype == torch.bfloat16 and pipe.unet.device == torch.device("cpu")
    assert pipe._execution_device == torch.device("cpu")


def test_the_offloading_of_diffusers_is_refused(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(DDPMPipeline, saved, compute_dtype="fp32")
    with pytest.raises(RuntimeError, match="offloads its large components already"):
        pipe.enable_model_cpu_offload()

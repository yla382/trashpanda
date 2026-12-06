"""TrashPandaDiffusionPipeline with a real transformers model as a component: a tiny CLIP text encoder next to a tiny UNet.
Skipped where diffusers or transformers is not installed."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from diffusers import DDPMScheduler, DiffusionPipeline, UNet2DModel  # noqa: E402
from diffusers.utils.torch_utils import randn_tensor  # noqa: E402
from transformers import CLIPTextConfig, CLIPTextModel  # noqa: E402

from trash_panda.diffusers import TrashPandaDiffusionPipeline  # noqa: E402


class TextPipeline(DiffusionPipeline):
    """The text encoder's output scales the result of a short denoising loop."""

    model_cpu_offload_seq = "text_encoder->unet"

    def __init__(self, text_encoder: CLIPTextModel, unet: UNet2DModel, scheduler: DDPMScheduler):
        super().__init__()
        self.register_modules(text_encoder=text_encoder, unet=unet, scheduler=scheduler)

    @torch.no_grad()
    def __call__(self, input_ids, generator=None, num_inference_steps=2):
        device = self._execution_device
        scale = 1 + self.text_encoder(input_ids.to(device)).last_hidden_state.float().mean()
        latents = randn_tensor((1, 4, 8, 8), generator=generator, device=device, dtype=self.unet.dtype)
        self.scheduler.set_timesteps(num_inference_steps)
        for t in self.scheduler.timesteps:
            latents = self.scheduler.step(self.unet(latents, t).sample, t, latents, generator=generator).prev_sample
        return latents * scale.to(latents.dtype)


@pytest.fixture
def saved(tmp_path):
    torch.manual_seed(0)
    text_encoder = CLIPTextModel(CLIPTextConfig(vocab_size=100, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                                num_attention_heads=2, max_position_embeddings=16, projection_dim=8))
    unet = UNet2DModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=2, block_out_channels=(8, 16),
                       down_block_types=("DownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "UpBlock2D"),
                       norm_num_groups=4)
    TextPipeline(text_encoder=text_encoder, unet=unet, scheduler=DDPMScheduler(num_train_timesteps=10)).save_pretrained(tmp_path)
    return tmp_path


IDS = torch.randint(3, 100, (1, 8))


def test_a_transformers_text_encoder_gives_the_same_result_as_the_normal_pipeline(saved):
    expected = TextPipeline.from_pretrained(saved)(IDS, generator=torch.manual_seed(0))
    pipe = TrashPandaDiffusionPipeline.from_pretrained(TextPipeline, saved, compute_dtype="fp32")
    assert list(pipe.stages.components) == ["text_encoder", "unet"]
    assert torch.allclose(pipe(IDS, generator=torch.manual_seed(0)), expected, atol=1e-4)
    assert torch.allclose(pipe(IDS, generator=torch.manual_seed(0)), expected, atol=1e-4)      # and again


def test_the_placeholder_is_a_clip_model_with_its_weights_on_the_meta_device_and_its_buffer_in_memory(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(TextPipeline, saved, compute_dtype="fp32")
    encoder = pipe.text_encoder
    assert isinstance(encoder, CLIPTextModel) and type(encoder).__name__ == "CLIPTextModel"
    assert all(p.is_meta for p in encoder.parameters())
    buffers = {n: b for n, b in encoder.named_buffers() if n.endswith("position_ids")}       # not persistent: not in the checkpoint
    assert len(buffers) == 1
    name, positions = next(iter(buffers.items()))
    assert not positions.is_meta and positions.tolist() == [list(range(16))]
    assert name in pipe.stages._kept["text_encoder"]


def test_the_encoder_is_loaded_for_its_stage_only(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(TextPipeline, saved, compute_dtype="fp32")
    pipe(IDS, generator=torch.manual_seed(0))
    assert all(p.is_meta for m in (pipe.text_encoder, pipe.unet) for p in m.parameters()) and pipe.stages.active is None
    assert all(b.is_meta for _, b in pipe.text_encoder.named_buffers())                  # release() left the buffer on meta


def test_the_encoder_runs_in_the_compute_dtype_and_reports_it(saved):
    pipe = TrashPandaDiffusionPipeline.from_pretrained(TextPipeline, saved, compute_dtype="bf16")
    expected = TextPipeline.from_pretrained(saved)(IDS, generator=torch.manual_seed(0))
    got = pipe(IDS, generator=torch.manual_seed(0))
    assert pipe.text_encoder.dtype == torch.bfloat16 and torch.isfinite(got.float()).all()
    assert (got.float() - expected).abs().max() < 0.25 * expected.abs().max() + 0.05

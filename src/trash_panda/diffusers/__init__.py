"""Running diffusers pipelines with trash-panda. It imports nothing from diffusers or transformers until it needs them."""

from .pipeline import TrashPandaDiffusionPipeline, TrashPandaPipeline

__all__ = ["TrashPandaDiffusionPipeline", "TrashPandaPipeline"]

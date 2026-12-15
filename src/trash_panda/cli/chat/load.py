"""Getting the model of a chat ready: find it on disk (or ask before downloading it), then load it.

transformers and torch are imported when a model is loaded, not before, so the screens that come first need neither."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional, Union

from ...common.hub import is_repo_id
from .models import fmt_size, is_text_model

NEEDS = "The chat needs torch and transformers: pip install 'dumpsterpanda[chat]' (pipx: pipx install --force 'dumpsterpanda[chat]')"


def require_libraries() -> None:
    """Stop with the install command when torch or transformers is missing."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        raise SystemExit(NEEDS) from None


def repo_size(repo_id: str, token: Optional[str] = None, variant: Optional[str] = None) -> int:
    """The bytes that would be downloaded for a repo of the Hub: its config, tokenizer and the weights that are read."""
    from huggingface_hub import HfApi

    from ...transformers.source import select_model_files

    info = HfApi(token=token).model_info(repo_id, files_metadata=True)
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
    return sum(sizes[f] for f in select_model_files(list(sizes), variant))


def find_or_fetch(source: Union[str, Path], confirm: Callable[[str], bool], size_of: Callable[[str], int] = repo_size,
                  fetch: Optional[Callable[..., Path]] = None) -> Optional[Path]:
    """The folder of the model `source` names. A folder is used as it is. A repo id is looked for in the Hugging Face cache
    first; when it is not there (or only some of its files are), its size is read from the Hub and `confirm` is asked before
    anything is downloaded. Returns None when the answer is no.

    Raises ValueError when `source` is neither a folder nor a repo id, and OSError when the Hub cannot be reached."""
    if fetch is None:
        from ...transformers.source import resolve_model_source as fetch
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    if not is_repo_id(str(source)):
        raise ValueError(f"{source!r} is not a folder or a Hub repo id (owner/name)")
    try:
        cached = fetch(str(source), local_files_only=True)
        if is_text_model(cached):
            return cached
    except OSError:
        pass
    try:
        size = size_of(str(source))
    except Exception as err:                                  # offline, a wrong name, a gated model
        raise OSError(f"could not read {source} from the Hugging Face Hub: {err}") from err
    if not confirm(f"{source} is not downloaded. It is {fmt_size(size)}. Download it?"):
        return None
    return Path(fetch(str(source)))


def load_model(folder: Path, max_context: int, max_vram: Optional[str] = None, fp8: bool = False, max_batch: int = 1):
    """(model, tokenizer) for the model in `folder`: streamed through the GPU, with room kept for a cache of `max_context` tokens.
    With `fp8` the weights are stored as fp8 (half the size of bf16, a small loss of accuracy) and expanded by one GPU kernel.
    `max_batch` is the most sequences that generate() will run together: the room for their caches is kept free."""
    require_libraries()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ...transformers import TrashPandaModel

    options = {"max_vram": max_vram} if max_vram else {}
    if fp8:
        options.update(storage_dtype="fp8", fused_expand=True, fused_matmul=True)
    tokenizer = AutoTokenizer.from_pretrained(str(folder))
    model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, folder, compute_dtype="bf16", max_context=max_context,
                                            max_batch=max_batch, pin_ram=True, **options)             # pinned: the streamed blocks copy about 2.5 times faster
    return model, tokenizer


def describe(model, name: str, max_context: int) -> SimpleNamespace:
    """What the header of the chat shows: the model, dtype, context, GPU and where the weights are (bytes)."""
    from ...offload import Tier
    from ...offload.formats import is_fp8
    from ...offload.hardware import detect_hardware

    plan = model.trash_panda.plan
    resident = plan.other_bytes + sum(b.stored_bytes for b in plan.blocks if b.tier == Tier.GPU)
    streamed = sum(b.stored_bytes for b in plan.blocks if b.tier != Tier.GPU)
    hardware = detect_hardware()
    return SimpleNamespace(name=name, dtype=str(plan.compute_dtype).replace("torch.", "").replace("bfloat16", "bf16"),
                           context=max_context, gpu=hardware.gpu_name if hardware.device == "cuda" else "CPU",
                           resident=resident, streamed=streamed,
                           storage="fp8" if plan.storage_dtype is not None and is_fp8(plan.storage_dtype) else None)

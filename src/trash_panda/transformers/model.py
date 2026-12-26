"""A transformers model that runs with its weights streamed: `TrashPandaModel.from_pretrained(ModelClass, source)`.

    model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B")
    model = TrashPandaModel.from_pretrained("Qwen/Qwen3-8B")        # the class is the one config.json names
    out = model.generate(**inputs)

The result is an ordinary instance of the model class. It is built from its config without weights in memory, its weights are
planned from the checkpoint's sizes and the memory that is free, loaded into the GPU, RAM and disk tiers, and its repeating
blocks stream through the GPU as the model runs. `model.dtype` and `model.device` answer the compute dtype and the device, so
`generate()` and the pipelines of transformers put their inputs where the model runs. `model.trash_panda` holds the plan and the
handle, and `model.trash_panda.release()` gives the memory back (the model cannot run after that).

It is done in two phases, and from_pretrained() does both. `prepare()` does everything that needs no weights: it builds the empty
model, refuses weights in a format that trash-panda does not read yet (quantized), pairs the names in the file with the model's
(see common/names.py) and finds the buffers and the tied weights. `load()` plans, reads the weights and installs the hooks. The
wrapper for diffusers pipelines calls prepare() for the transformers components of a pipeline, and loads them itself, one stage at a
time. transformers is imported when a model is built, not before."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence, Union

import torch

from ..common.from_transformers import library_converter, library_renames
from ..common.meta import build_empty, place_buffers, tie_parameters
from ..common.names import check_supported
from ..common.prepare import Prepared, prepare_model
from ..common.classes import named_class, split_class_and_source
from ..common.shim import with_device_index
from ..common.weights import find_weights
from ..offload import Checkpoint, install_offload, parse_bytes, parse_dtype, plan, release, stream_load
from .kv_cache import guard_generate, kv_cache_bytes
from .source import resolve_model_source


def _config(model_class: Optional[type], folder: Path):
    """The config in `folder`: the config class of a model class, or the one that the config names (auto classes, and no
    class at all)."""
    config_class = getattr(model_class, "config_class", None)
    if config_class is None:
        from transformers import AutoConfig

        config_class = AutoConfig
    return config_class.from_pretrained(str(folder))


def _architecture_class(config) -> type:
    """The class of `transformers` that the first of the `architectures` of a config names (`Qwen3ForCausalLM`)."""
    names = getattr(config, "architectures", None) or [None]
    return named_class("transformers", names[0], what="TrashPandaModel", where="config.json (architectures)")


class TrashPandaModel:
    """Loads a transformers model so that its blocks stream through the GPU (see the module's description)."""

    @classmethod
    def prepare(cls, model_class: Optional[type] = None, source: Union[None, str, Path] = None, *,
                weights: Union[None, str, Path] = None,
                variant: Optional[str] = None, compute_dtype: Any = "bf16", device: Union[None, str, torch.device] = None,
                key_map=None, always_pair: bool = True, hub: Optional[bool] = None, revision: Optional[str] = None,
                token: Optional[str] = None, cache_dir: Union[None, str, Path] = None,
                local_files_only: bool = False, standalone: bool = True) -> Prepared:
        """Everything that needs no weights: the empty model, the checked pairing of names, the kept buffers and the ties.
        Returns a Prepared (see common/prepare.py), which load() reads into the model.

        model_class   the class to build; it can be left out (see from_pretrained())
        source    a folder on disk, or a Hugging Face Hub repo id (`"owner/name"`) that is fetched into the Hub's cache, the
                  files that are needed only. A folder that exists is used as a folder
        weights   the weight file or index to read, when the caller has found it (default: found in `source`, see find_weights())
        always_pair   False skips the pairing when the file already has every parameter of the model under its own name
        standalone   True (the default) for a model that goes back to the caller: `model.device` names the CUDA device with its
                  index (`cuda:0`, as `pipeline()` of transformers does, so that it does not call `model.to()` for a
                  mismatch), and `model.to()` moves and converts nothing (it warns when it is asked for another device or
                  dtype). False for a component of a pipeline, which keeps the device as given and its own `to()`
        The other arguments are those of from_pretrained().

        Raises NameMismatch when the names of the file and the model cannot be paired, and NotImplementedError for weights in a
        format that is not read yet (quantized models)."""
        model_class, source = split_class_and_source(model_class, source, what="TrashPandaModel")
        folder = resolve_model_source(source, hub=hub, variant=variant, revision=revision, token=token, cache_dir=cache_dir,
                                      local_files_only=local_files_only)
        config = _config(model_class, folder)
        if model_class is None:
            model_class = _architecture_class(config)
        check_supported((), getattr(config, "quantization_config", None))
        path = Path(weights) if weights is not None else find_weights(folder, variant, stems=("model",))
        check_supported(Checkpoint(path).keys())
        device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if standalone:
            device = with_device_index(device)
        dtype = parse_dtype(compute_dtype) or torch.bfloat16

        model = build_empty(model_class, config, dtype)
        prepared = prepare_model(model, path, device=device, dtype=dtype, key_map=key_map, renamer=library_renames, converter=library_converter,
                                 guard_to=standalone,
                                 always_pair=always_pair, folder=folder)
        if prepared.pairing is not None and prepared.pairing.renamed:
            print(f"trash-panda: {type(model).__name__}: {prepared.pairing.summary()}")
        return prepared

    @classmethod
    def load(cls, prepared: Prepared, *, order: Optional[Sequence[str]] = None,
             order_file_destination: Union[None, str, Path] = None, max_context: Optional[int] = None, max_batch: int = 1,
             max_prompt: Optional[int] = None, pin_ram: Optional[bool] = None, fused_expand: Optional[bool] = None, fused_matmul: Optional[bool] = None,
             **plan_options):
        """Plan, read the weights of a Prepared into its model, and install the hooks. Returns the model, with
        `model.trash_panda` (the plan, the handle, the load report, the pairing, `release()`).

        order, order_file_destination   as for install_offload()
        max_context, max_batch   the longest sequence (prompt and new tokens) and the most sequences that generate() will run.
                  The size of the KV cache for them is worked out from the model's config and kept free of weights (it is added
                  to `reserve_vram`), and `model.generate()` refuses a call that is longer. Default None: nothing is kept for
                  a cache, and generate() is not checked
        max_prompt   the longest prompt (tokens of one sequence) that generate() will be given, at most `max_context`. A model
                  with sliding-window layers holds the storage of the whole prompt until it has seen the next token, so the
                  room kept for its cache is as large as a full-attention cache unless the prompt is bounded. With it, the room
                  is `max(max_prompt, window)` tokens for a sliding layer, and `model.generate()` refuses a longer prompt.
                  Default None: the prompt may be as long as `max_context`. It does not change a model without sliding layers
        pin_ram   keep the streamed blocks in page-locked memory, so they copy to the GPU at the speed of the bus (see
                  stream_load()). Default None: the TRASH_PANDA_PIN_RAM setting, off
        fused_expand   expand scaled fp8 weights (`storage_dtype="fp8"`) in one GPU kernel instead of several passes. The same
                  values, much faster; needs CUDA, Triton and a C compiler, and falls back to two passes without them.
                  Default None: the TRASH_PANDA_FUSED_EXPAND setting, off
        fused_matmul   when one token is decoded, multiply by the fp8 weight of an `nn.Linear` straight from fp8, in one kernel,
                  without a copy in the compute dtype. About 4 times faster than expanding first; needs CUDA, Triton and a C
                  compiler, and falls back to expanding without them. Default None: the TRASH_PANDA_FUSED_MATMUL setting, off
        **plan_options   the arguments of plan(): `max_vram`, `max_ram`, `resident_blocks`, `lookahead`, ..."""
        model = prepared.model
        if max_prompt is not None and (max_context is None or not 1 <= max_prompt <= max_context):
            raise ValueError("max_prompt needs a max_context, and must be between 1 and max_context.")
        if max_context is not None:
            cache = kv_cache_bytes(model.config, max_context, batch=max_batch, dtype=prepared.dtype, prompt=max_prompt)
            plan_options["reserve_vram"] = (parse_bytes(plan_options.get("reserve_vram")) or 0) + cache
        p = plan(model, prepared.path, key_map=prepared.key_map, skip_prefixes=prepared.kept, compute_dtype=prepared.dtype,
                 **plan_options)
        report = stream_load(model, prepared.path, plan=p, key_map=prepared.key_map, skip_prefixes=prepared.kept,
                             device=str(prepared.device), pin_ram=pin_ram)
        place_buffers(model, prepared.kept, prepared.device)
        tie_parameters(model, prepared.ties)
        handle = install_offload(model, order=order, order_file_destination=order_file_destination, fused_expand=fused_expand,
                                 fused_matmul=fused_matmul)
        model.trash_panda = SimpleNamespace(plan=p, handle=handle, report=report, pairing=prepared.pairing,
                                            folder=prepared.folder, release=lambda: release(model, handle),
                                            max_context=max_context, max_batch=max_batch,
                                            max_prompt=max_prompt)
        if max_context is not None:
            guard_generate(model, max_context, max_batch, max_prompt)
        return model

    @classmethod
    def from_pretrained(cls, model_class: Optional[type] = None, source: Union[None, str, Path] = None, *,
                        variant: Optional[str] = None,
                        compute_dtype: Any = "bf16", device: Union[None, str, torch.device] = None, key_map=None,
                        order: Optional[Sequence[str]] = None, order_file_destination: Union[None, str, Path] = None,
                        hub: Optional[bool] = None, revision: Optional[str] = None, token: Optional[str] = None,
                        cache_dir: Union[None, str, Path] = None, local_files_only: bool = False,
                        max_context: Optional[int] = None, max_batch: int = 1, max_prompt: Optional[int] = None,
                        pin_ram: Optional[bool] = None, fused_expand: Optional[bool] = None, fused_matmul: Optional[bool] = None, **plan_options):
        """The model in `source`, an instance of `model_class` (a class of transformers or an auto class), loaded and ready.

        model_class   the class to build. It can be left out: `from_pretrained("Qwen/Qwen3-8B")` builds the class that the first
                  of `architectures` in the model's `config.json` names (`Qwen3ForCausalLM`), looked up in `transformers`. A
                  class that is given is used as it is. A class that `transformers` does not have (code that comes with the
                  model) is not run: pass the class
        source    a folder on disk, or a Hugging Face Hub repo id (`"owner/name"`) that is fetched into the Hub's cache, the
                  files that are needed only. A folder that exists is used as a folder
        hub, revision, token, cache_dir, local_files_only   as for TrashPandaDiffusionPipeline.from_pretrained()
        variant   "fp16" and so on, for the weights that are fetched and read
        compute_dtype, device   the dtype the blocks are expanded to, and where they run (default: CUDA if there is one)
        key_map   checkpoint key -> model name, a dict or a function, for names that the pairing cannot find itself; it goes
                  before the library's rules
        order, order_file_destination   as for install_offload()
        max_context, max_batch, max_prompt   as for load(): the room kept for the KV cache, and the check on generate()
        pin_ram, fused_expand, fused_matmul   as for load(): the streamed blocks in page-locked memory, the one-kernel expansion
                  of fp8, and the multiplication straight from fp8
        **plan_options   the arguments of plan(): `max_vram`, `max_ram`, `resident_blocks`, `lookahead`, ...

        Raises NameMismatch when the names of the file and the model cannot be paired, and NotImplementedError for weights in a
        format that is not read yet (quantized models)."""
        prepared = cls.prepare(model_class, source, variant=variant, compute_dtype=compute_dtype, device=device,
                               key_map=key_map, hub=hub, revision=revision, token=token, cache_dir=cache_dir,
                               local_files_only=local_files_only)
        return cls.load(prepared, order=order, order_file_destination=order_file_destination, max_context=max_context,
                        max_batch=max_batch, max_prompt=max_prompt, pin_ram=pin_ram,
                        fused_expand=fused_expand, fused_matmul=fused_matmul, **plan_options)

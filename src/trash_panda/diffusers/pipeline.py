"""A diffusers pipeline whose large components run in stages: `TrashPandaPipeline.from_pretrained(PipelineClass, folder)`.

    pipe = TrashPandaPipeline.from_pretrained(StableDiffusion3Pipeline, "sd3-medium/", variant="fp16")
    image = pipe("a raccoon").images[0]

The result is an instance of a subclass of `PipelineClass` (same name, same `isinstance` answers), so that everything else of the
pipeline works as it does. Its large components (the models that its `model_cpu_offload_seq` names) are placeholders built
from their configs with no weights in memory: each one loads when the pipeline first calls it and is given back when the
next one starts, and all are given back when the call ends. See Stages. The small parts (tokenizers, the scheduler, the
components that are not staged) load the normal way.

The pipeline can be a folder on disk or a repo of the Hugging Face Hub (`"owner/name"`, fetched into the Hub's cache: see
resolve_source()). The staged components are read from safetensors weights. diffusers and transformers are imported when
they are needed, not before."""

from __future__ import annotations

import importlib
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn

from ..offload.checkpoint import Checkpoint
from ..offload.formats import parse_dtype
from .hub import resolve_source
from .meta import empty_weights
from .renames import diffusers_renames
from .shim import shim_module
from .stages import Component, Stages
from .weights import find_weights, read_model_index

_STAGED_CLASSES: Dict[type, type] = {}
_PRELOAD_KEYS = ("ram", "vram")


def _load_class(library: str, class_name: str):
    """The class `class_name` of `library`, or None when the library or the class cannot be imported."""
    try:
        cls = getattr(importlib.import_module(library), class_name, None)
    except Exception:                       # a library that is not there, or one that fails while it imports the class
        return None
    return cls if isinstance(cls, type) else None


def _is_model(cls) -> bool:
    return isinstance(cls, type) and issubclass(cls, nn.Module)


def _placeholder(cls: type, folder: Path) -> nn.Module:
    """The model of class `cls` built from the config in `folder`, with its parameters on the meta device and its buffers
    real: a diffusers model (`load_config`, `from_config`) or a transformers model (`config_class`, `_from_config`)."""
    if hasattr(cls, "load_config") and hasattr(cls, "from_config"):
        config = cls.load_config(str(folder))
        with empty_weights():
            return cls.from_config(config)
    config_class = getattr(cls, "config_class", None)
    if config_class is not None and hasattr(cls, "_from_config"):
        config = config_class.from_pretrained(str(folder))
        with empty_weights():
            return cls._from_config(config)
    raise TypeError(f"cannot build {cls.__name__} from a config: it is neither a diffusers model (load_config and "
                    "from_config) nor a transformers model (config_class and _from_config)")


def _key_map_for(module: nn.Module, path: Path):
    """A function from the keys of the weight file to the names the model uses, or None when the file has every weight of
    the model under its own name.

    A diffusers model renames the keys of a file that an older version saved in its own hook (the old attention names of a
    VAE or a UNet): its answer comes first (see diffusers_renames()). A transformers model can name its layers with another
    prefix than the file that an older version saved: SDXL's first text encoder has `text_model.embeddings...` in the file,
    and the model of transformers 5 has `embeddings...`. For the keys that the hook leaves, the function takes off a first
    part that the model does not have, or puts on one that it has and the file does not, and leaves every other key as it
    is. The hook is called only when the file lacks a name of the model."""
    keys = Checkpoint(path).keys()
    if {n for n, _ in module.named_parameters()} <= set(keys):
        return None
    wanted = {n for n, _ in module.named_parameters()} | {n for n, _ in module.named_buffers()}
    prefixes = sorted({n.split(".", 1)[0] for n in wanted if "." in n})
    renames = diffusers_renames(module, keys)

    def rename(key: str) -> str:
        if key in wanted:
            return key
        if renames.get(key) in wanted:                         # the model's own hook renames it
            return renames[key]
        _, _, rest = key.partition(".")
        if rest in wanted:                                     # the file has a prefix that the model does not
            return rest
        for prefix in prefixes:
            if f"{prefix}.{key}" in wanted:                    # the model has a prefix that the file does not
                return f"{prefix}.{key}"
        return key

    return rename


def _weights(folder: Path, variant: Optional[str]) -> Path:
    """The weights of a component. A variant that this component does not have gives its plain weights, as diffusers does."""
    try:
        return find_weights(folder, variant)
    except FileNotFoundError as first:
        if variant:
            try:
                return find_weights(folder, None)
            except FileNotFoundError:
                pass
        raise first


def _declared_order(pipeline_class: type) -> List[str]:
    seq = getattr(pipeline_class, "model_cpu_offload_seq", None)
    return [name.strip() for name in seq.split("->")] if seq else []


def staged_components(pipeline_class: type, folder: Union[str, Path], *, offload: Optional[Sequence[str]] = None,
                      order: Optional[Sequence[str]] = None, plans: Optional[Mapping[str, Mapping[str, Any]]] = None,
                      variant: Optional[str] = None, compute_dtype: Any = "bf16",
                      device: Union[None, str, torch.device] = None) -> Dict[str, Component]:
    """The components of the pipeline in `folder` that run in stages, in the order they run: {name: Component}.

    A component that is a model (its class is an nn.Module, as the folder's `model_index.json` says) is a placeholder
    here, built from its config. Without `offload` those are the models that the pipeline's `model_cpu_offload_seq` names
    that have safetensors weights; a model without them is left to the normal loading, with a warning. With `offload`,
    those names, and a name that cannot be staged is an error. `order` replaces `model_cpu_offload_seq`. `plans` maps a
    name to the arguments of stage() for it (`resident_blocks`, `max_vram`, ...); `compute_dtype` is the default of them
    all. The `dtype` and `device` of each placeholder are the dtype it is expanded to and `device`."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder: only local pipeline folders are read for now")
    index = read_model_index(folder)
    plans = {name: dict(options) for name, options in (plans or {}).items()}
    for what, names in (("order", order or ()), ("offload", offload or ()), ("plans", plans)):
        unknown = [n for n in names if n not in index]
        if unknown:
            raise ValueError(f"{what} names {unknown}, which are not components of {folder}: they are {list(index)}")
    models = {}
    for name, (library, class_name) in index.items():
        cls = _load_class(library, class_name)
        if _is_model(cls):
            models[name] = cls
    seq = list(order) if order is not None else _declared_order(pipeline_class)
    if offload is not None:
        wanted = list(offload)
        not_models = [n for n in wanted if n not in models]
        if not_models:
            raise ValueError(f"{not_models} cannot be staged: they are not models that can be built from a config "
                             f"({[index[n] for n in not_models]})")
    else:
        if not seq:
            raise ValueError(f"{pipeline_class.__name__} does not say in which order its components run "
                             "(model_cpu_offload_seq): pass order=[...]")
        wanted = [n for n in seq if n in models]
    run_order = [n for n in seq if n in wanted] + [n for n in wanted if n not in seq]
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    components: Dict[str, Component] = {}
    for name in run_order:
        try:
            path = _weights(folder / name, variant)
        except FileNotFoundError as err:
            if offload is not None:
                raise
            warnings.warn(f"trash-panda: {name} is left to the normal loading: {err}", UserWarning, stacklevel=3)
            continue
        options = plans.get(name, {})
        options.setdefault("compute_dtype", compute_dtype)
        module = _placeholder(models[name], folder / name)
        shim_module(module, device, parse_dtype(options["compute_dtype"]) or torch.bfloat16)
        components[name] = Component(module, path, key_map=_key_map_for(module, path), options=options)
    if not components:
        raise ValueError(f"no component of {folder} can be staged (the models are {list(models)})")
    return components


class StagedPipelineMixin:
    """What the pipeline class gets from TrashPandaPipeline.from_pretrained(): the staged call, and the methods of a
    pipeline that would fight the stages. It has no `__init__`: the pipeline's own is used."""

    _trash_panda_stages: Stages

    @property
    def stages(self) -> Stages:
        """The stages of this pipeline's components: `pipe.stages.plans`, `pipe.stages.active`."""
        return self._trash_panda_stages

    def __call__(self, *args, **kwargs):
        with self._trash_panda_stages:
            return super().__call__(*args, **kwargs)

    def release(self) -> None:
        """Give back the component that is loaded. A call of the pipeline does it by itself when it ends; this is for what
        was loaded by calling a component or a method such as `encode_prompt()` outside a call."""
        self._trash_panda_stages.close()

    def to(self, *args, **kwargs):
        """Moves the components that are not staged, and leaves the staged ones where trash-panda puts them."""
        kwargs.pop("silence_dtype_warnings", None)
        staged = self._trash_panda_stages.components
        for name, module in self.components.items():
            if name not in staged and isinstance(module, nn.Module):
                module.to(*args, **kwargs)
        warnings.warn(f"trash-panda: to() moved only the components that are not staged; {list(staged)} run where "
                      "trash-panda puts them", UserWarning, stacklevel=2)
        return self

    def _refuse_offloading(self, *args, **kwargs):
        raise RuntimeError("this pipeline offloads its large components already: choose them with offload=, their order "
                           "with order= and their plans with plans= in TrashPandaPipeline.from_pretrained()")

    enable_model_cpu_offload = _refuse_offloading
    enable_sequential_cpu_offload = _refuse_offloading


def _staged_class(pipeline_class: type) -> type:
    """A subclass of `pipeline_class` with the mixin first. It keeps the name and the module of the original, because
    diffusers writes the class name into the config of the pipeline and looks classes up by name."""
    made = _STAGED_CLASSES.get(pipeline_class)
    if made is None:
        made = type(pipeline_class.__name__, (StagedPipelineMixin, pipeline_class),
                    {"__module__": pipeline_class.__module__, "__qualname__": pipeline_class.__qualname__,
                     "__doc__": pipeline_class.__doc__})
        _STAGED_CLASSES[pipeline_class] = made
    return made


class TrashPandaPipeline:
    """Loads a diffusers pipeline so that its large components run in stages (see the module's description)."""

    @classmethod
    def from_pretrained(cls, pipeline_class: type, source: Union[str, Path], *, offload: Optional[Sequence[str]] = None,
                        order: Optional[Sequence[str]] = None, plans: Optional[Mapping[str, Mapping[str, Any]]] = None,
                        preload: Optional[Mapping[str, bool]] = None, variant: Optional[str] = None,
                        compute_dtype: Any = "bf16", device: Union[None, str, torch.device] = None,
                        hub: Optional[bool] = None, revision: Optional[str] = None, token: Optional[str] = None,
                        cache_dir: Union[None, str, Path] = None, local_files_only: bool = False, **kwargs):
        """The pipeline in `source`, an instance of a subclass of `pipeline_class`.

        source    a folder on disk, or a Hugging Face Hub repo id (`"owner/name"`) that is fetched into the Hub's cache,
                  the files that are needed only. A folder that exists is used as a folder
        hub       None decides as above; True means a repo id even if a folder of that name exists, False a folder only
        revision, token, cache_dir, local_files_only   for the Hub: a branch or commit, a login token for gated models
                  (default: the one that is logged in or in HF_TOKEN), the cache folder, and offline use (what is in the
                  cache already)
        offload   the components to stage (default: the models that the pipeline's `model_cpu_offload_seq` names)
        order     the order they run in (default: `model_cpu_offload_seq`)
        plans     {component: arguments of stage() for it}, such as `{"transformer": {"resident_blocks": 12}}`
        preload   what is prepared for the next component while one runs: `{"ram": False, "vram": True}`, which is the
                  default. `ram` reads its RAM tier into memory early (slow on a SATA drive, see the measurements),
                  `vram` loads its GPU blocks early into VRAM that is free
        variant   "fp16" and so on, for the staged components and for the others
        compute_dtype, device   the dtype the staged components are expanded to, and where they run (default: CUDA if
                  there is one)
        **kwargs  the other arguments of the pipeline's `from_pretrained()` (`torch_dtype`, `scheduler`, ...).
                  `low_cpu_mem_usage` is False unless you say otherwise: diffusers needs accelerate for it and prints a
                  warning without, and it concerns only what diffusers loads itself (the tokenizers, the scheduler and the
                  components that are not staged), not the staged models"""
        preload = dict(preload or {})
        unknown = [key for key in preload if key not in _PRELOAD_KEYS]
        if unknown:
            raise ValueError(f"preload has {unknown}; the keys are {list(_PRELOAD_KEYS)}")
        folder = resolve_source(source, hub=hub, variant=variant, revision=revision, token=token, cache_dir=cache_dir,
                                local_files_only=local_files_only)
        components = staged_components(pipeline_class, folder, offload=offload, order=order, plans=plans, variant=variant,
                                       compute_dtype=compute_dtype, device=device)
        given = [name for name in components if name in kwargs]
        if given:
            raise ValueError(f"{given} are given as arguments and are staged as well: leave them out of one of them")
        if variant is not None:
            kwargs["variant"] = variant
        kwargs.setdefault("low_cpu_mem_usage", False)       # diffusers wants accelerate for it, and the staged models do not use it
        pipe = _staged_class(pipeline_class).from_pretrained(
            str(folder), **{name: component.module for name, component in components.items()}, **kwargs)
        pipe._trash_panda_stages = Stages(components, ram_preload=preload.get("ram", False),
                                          vram_preload=preload.get("vram", True), device=device)
        return pipe

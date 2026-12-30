"""A diffusers pipeline whose large components run in stages: `TrashPandaDiffusionPipeline.from_pretrained(PipelineClass, folder)`.

    pipe = TrashPandaDiffusionPipeline.from_pretrained(StableDiffusion3Pipeline, "sd3-medium/", variant="fp16")
    pipe = TrashPandaDiffusionPipeline.from_pretrained("sd3-medium/", variant="fp16")     # the class is the one model_index.json names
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
import inspect
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..common.classes import named_class, split_class_and_source
from ..common.meta import build_empty, default_dtype, empty_weights
from ..common.prepare import prepare_model
from ..common.weights import find_weights
from ..offload.formats import parse_dtype
from ..transformers import TrashPandaModel
from .hub import resolve_source, resolve_staged
from .renames import diffusers_renames
from .stages import Component, Stages
from .weights import read_model_index, read_pipeline_class_name

_STAGED_CLASSES: Dict[type, type] = {}
_PRELOAD_KEYS = ("ram", "vram")

# Pipelines that call a model's generate() for an optional feature that diffusers turns ON by default: the folder of the
# pipeline in diffusers (a segment of the class's module path, as in `diffusers.pipelines.longcat_image`) and the
# arguments that turn the feature off, {argument: its off value}. A pipeline whose feature is off by default (ltx2, flux2,
# kandinsky6) needs no entry. qwenimage_layered captions the image when the prompt is empty: no argument, so no entry.
FEATURE_OFF: Dict[str, Dict[str, Any]] = {
    "longcat_image": {"enable_prompt_rewrite": False},
    "ernie_image": {"use_pe": False},
}


def _feature_off(pipeline_class: type) -> Dict[str, Tuple[int, Any]]:
    """The arguments to give a call of `pipeline_class` so that its optional generate() feature is off: {argument:
    (its position among the positional arguments after `self`, its off value)}. Only arguments that its `__call__` has
    by name are listed, so a diffusers version without one is left alone."""
    segments = set(getattr(pipeline_class, "__module__", "").split("."))
    wanted = {name: off for folder, arguments in FEATURE_OFF.items() if folder in segments for name, off in arguments.items()}
    if not wanted:
        return {}
    try:
        parameters = list(inspect.signature(pipeline_class.__call__).parameters.values())[1:]    # [1:]: self
    except (TypeError, ValueError):
        return {}
    return {p.name: (i, wanted[p.name]) for i, p in enumerate(parameters)
            if p.name in wanted and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}


def _load_class(library: str, class_name: str):
    """The class `class_name` of `library`, or None when the library or the class cannot be imported."""
    try:
        cls = getattr(importlib.import_module(library), class_name, None)
    except Exception:                       # a library that is not there, or one that fails while it imports the class
        return None
    return cls if isinstance(cls, type) else None


def _is_model(cls) -> bool:
    return isinstance(cls, type) and issubclass(cls, nn.Module)


def _placeholder(cls: type, folder: Path, dtype: Optional[torch.dtype] = None) -> nn.Module:
    """The model of class `cls` built from the config in `folder`, with its parameters on the meta device and its buffers
    real, in evaluation mode as `from_pretrained()` leaves a model: a diffusers model (`load_config`, `from_config`) or a
    transformers model (`config_class`, built by build_empty()). `dtype` is the dtype the model runs in. diffusers builds a
    model with it as the default dtype (`from_pretrained`, `torch_dtype`), so a buffer that the code makes without naming a
    dtype comes out in it, and nothing works the values out again; a diffusers model is built the same way here."""
    if hasattr(cls, "load_config") and hasattr(cls, "from_config"):
        config = cls.load_config(str(folder))
        with empty_weights(), default_dtype(dtype):
            return cls.from_config(config).eval()
    config_class = getattr(cls, "config_class", None)
    if config_class is not None and hasattr(cls, "_from_config"):
        return build_empty(cls, config_class.from_pretrained(str(folder)))
    raise TypeError(f"cannot build {cls.__name__} from a config: it is neither a diffusers model (load_config and "
                    "from_config) nor a transformers model (config_class and _from_config)")


def _diffusers_renamer(model, keys):
    return diffusers_renames(model, keys), {}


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


DENOISERS = ("unet", "transformer")                        # the components that a ControlNet is grouped with


def _extra_class(name: str, folder: Path) -> type:
    """The diffusers model class that `config.json` of a staged model's folder names (`_class_name`)."""
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"staged {name!r}: no config.json in {folder}: it is not a diffusers model folder") from None
    cls = named_class("diffusers", config.get("_class_name"), what=f"staged {name!r}", where=f"{folder / 'config.json'}")
    if not _is_model(cls):
        raise ValueError(f"staged {name!r}: {cls.__name__} is not a model")
    return cls


def default_groups(components: Mapping[str, Any]) -> List[List[str]]:
    """The groups of components that run together by default: a ControlNet (`controlnet`, `controlnet_1`, ...) and the
    denoiser (`unet`, else `transformer`) that it feeds, which alternate at every step. The denoiser comes first, so it is
    planned first. No group when either is not staged."""
    denoiser = [name for name in DENOISERS if name in components][:1]
    controls = [name for name in components if name == "controlnet" or name.startswith("controlnet_")]
    return [denoiser + controls] if denoiser and controls else []


def expand_staged(staged: Optional[Mapping[str, Any]]) -> Tuple[Dict[str, Path], Dict[str, List[str]]]:
    """The staged models by component name, and the arguments that were given as a list.

    `staged` maps the name of an argument of the pipeline to the folder of a model, or to a list of folders (a list of
    ControlNets: the pipeline wraps them in a `MultiControlNetModel`). A folder is one component of that name; a list is
    one component for each folder, `name_0`, `name_1`, ... in the order of the list. Returns `({component: folder},
    {argument: [its components, in order]})`; the second has the arguments that were lists."""
    folders: Dict[str, Path] = {}
    lists: Dict[str, List[str]] = {}
    for name, source in (staged or {}).items():
        if isinstance(source, (list, tuple)):
            if not source:
                raise ValueError(f"staged {name!r} is an empty list: give at least one folder")
            names = [f"{name}_{i}" for i in range(len(source))]
            lists[name] = names
            sources = dict(zip(names, source))
        else:
            sources = {name: source}
        taken = [n for n in sources if n in folders]
        if taken:
            raise ValueError(f"staged names {taken} twice (the entries of a list are called {name}_0, {name}_1, ...)")
        folders.update({n: Path(s) for n, s in sources.items()})
    return folders, lists


def staged_components(pipeline_class: type, folder: Union[str, Path], *, offload: Optional[Sequence[str]] = None,
                      order: Optional[Sequence[str]] = None, plans: Optional[Mapping[str, Mapping[str, Any]]] = None,
                      variant: Optional[str] = None, compute_dtype: Any = "bf16",
                      device: Union[None, str, torch.device] = None,
                      extra: Optional[Mapping[str, Union[str, Path]]] = None) -> Dict[str, Component]:
    """The components of the pipeline in `folder` that run in stages, in the order they run: {name: Component}.

    A component that is a model (its class is an nn.Module, as the folder's `model_index.json` says) is a placeholder
    here, built from its config. Without `offload` those are the models that the pipeline's `model_cpu_offload_seq` names
    that have safetensors weights; a model without them is left to the normal loading, with a warning. With `offload`,
    those names, and a name that cannot be staged is an error. `order` replaces `model_cpu_offload_seq`. `plans` maps a
    name to the arguments of stage() for it (`resident_blocks`, `max_vram`, ...); `compute_dtype` is the default of them
    all. The `dtype` and `device` of each placeholder are the dtype it is expanded to and `device`.

    `extra` maps a name to the folder of a diffusers model that is not in the pipeline's `model_index.json` and is given to the
    pipeline as an argument of that name (a ControlNet): it is staged as well, built from the `config.json` of its folder,
    and runs just before the denoiser in the order. Its name is not in `offload`, `order` or the folder's index. A list of
    folders for one name (a list of ControlNets) is one component for each, called `name_0`, `name_1`, ... (see
    expand_staged()); they run in that order."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder: only local pipeline folders are read for now")
    index = read_model_index(folder)
    extra_folders, extra_lists = expand_staged(extra)
    for name in extra_lists:
        if name in index:
            raise ValueError(f"staged names {name!r}, which is a component of {folder}: name it in offload= instead")
    for name, source in extra_folders.items():
        if name in index:
            raise ValueError(f"staged names {name!r}, which is a component of {folder}: name it in offload= instead")
        if not source.is_dir():
            raise ValueError(f"staged {name!r}: {source} is not a folder (from_pretrained() fetches a repo id; here a folder is needed)")
    plans = {name: dict(options) for name, options in (plans or {}).items()}
    for what, names in (("order", order or ()), ("offload", offload or ()), ("plans", plans)):
        unknown = [n for n in names if n not in index and n not in extra_folders]
        if unknown:
            raise ValueError(f"{what} names {unknown}, which are not components of {folder}: they are "
                             f"{list(index) + list(extra_folders)}")
    models = {}
    models_library = {}                                    # the library of each model: "diffusers", "transformers"
    for name, (library, class_name) in index.items():
        cls = _load_class(library, class_name)
        if _is_model(cls):
            models[name] = cls
            models_library[name] = library
    for name, source in extra_folders.items():
        models[name], models_library[name] = _extra_class(name, source), "diffusers"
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
        wanted = [n for n in seq if n in models and n not in extra_folders]
    wanted += [n for n in extra_folders if n not in wanted]
    run_order = [n for n in seq if n in wanted] + [n for n in wanted if n not in seq and n not in extra_folders]
    loose = [n for n in extra_folders if n not in run_order]                       # a staged model that `order` does not name
    first = next((i for i, n in enumerate(run_order) if n in DENOISERS), len(run_order))          # runs before the denoiser
    run_order[first:first] = loose
    device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    components: Dict[str, Component] = {}
    for name in run_order:
        try:
            path = _weights(extra_folders.get(name, folder / name), variant)
        except FileNotFoundError as err:
            if offload is not None:
                raise
            warnings.warn(f"trash-panda: {name} is left to the normal loading: {err}", UserWarning, stacklevel=3)
            continue
        options = plans.get(name, {})
        options.setdefault("compute_dtype", compute_dtype)
        dtype = parse_dtype(options["compute_dtype"]) or torch.bfloat16
        if models_library[name] == "transformers":       # the wrapper for transformers models: everything but the loading
            prepared = TrashPandaModel.prepare(models[name], extra_folders.get(name, folder / name), weights=path, compute_dtype=dtype, device=device,
                                               always_pair=False, standalone=False)
        else:
            prepared = prepare_model(_placeholder(models[name], extra_folders.get(name, folder / name), dtype), path, device=device, dtype=dtype,
                                     renamer=_diffusers_renamer if models_library[name] == "diffusers" else None,
                                     always_pair=False)
        components[name] = Component(prepared.model, prepared.path, key_map=prepared.key_map, options=options,
                                     kept=prepared.kept, ties=prepared.ties)
    if not components:
        raise ValueError(f"no component of {folder} can be staged (the models are {list(models)})")
    return components


class StagedPipelineMixin:
    """What the pipeline class gets from TrashPandaDiffusionPipeline.from_pretrained(): the staged call, and the methods of a
    pipeline that would fight the stages. It has no `__init__`: the pipeline's own is used."""

    _trash_panda_stages: Stages
    _trash_panda_feature_off: Dict[str, Tuple[int, Any]] = {}      # see _feature_off()

    @property
    def stages(self) -> Stages:
        """The stages of this pipeline's components: `pipe.stages.plans`, `pipe.stages.active`."""
        return self._trash_panda_stages

    def __call__(self, *args, **kwargs):
        """The call of the pipeline inside the stages. An optional feature that calls a model's generate() and that diffusers
        turns on by default (prompt rewriting in `longcat_image` and `ernie_image`) is switched off unless the call gives
        that argument itself: pass it as True to keep the feature."""
        switched = [name for name, (position, _off) in self._trash_panda_feature_off.items()
                    if name not in kwargs and position >= len(args)]
        for name in switched:
            kwargs[name] = self._trash_panda_feature_off[name][1]
        if switched:
            warnings.warn(f"trash-panda: {type(self).__name__} runs with {switched} off, as the staged models do not run the "
                          "text generation of that feature yet: pass it as an argument to choose", UserWarning, stacklevel=2)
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
        placeholders = {id(component.module) for component in staged.values()}
        for name, module in self.components.items():
            # a module that holds staged ones (the `MultiControlNetModel` of a list of ControlNets) has meta weights as well
            if name not in staged and isinstance(module, nn.Module) and not any(id(m) in placeholders for m in module.modules()):
                module.to(*args, **kwargs)
        warnings.warn(f"trash-panda: to() moved only the components that are not staged; {list(staged)} run where "
                      "trash-panda puts them", UserWarning, stacklevel=2)
        return self

    def _refuse_offloading(self, *args, **kwargs):
        raise RuntimeError("this pipeline offloads its large components already: choose them with offload=, their order "
                           "with order= and their plans with plans= in TrashPandaDiffusionPipeline.from_pretrained()")

    enable_model_cpu_offload = _refuse_offloading
    enable_sequential_cpu_offload = _refuse_offloading


def _staged_class(pipeline_class: type) -> type:
    """A subclass of `pipeline_class` with the mixin first. It keeps the name and the module of the original, because
    diffusers writes the class name into the config of the pipeline and looks classes up by name."""
    made = _STAGED_CLASSES.get(pipeline_class)
    if made is None:
        made = type(pipeline_class.__name__, (StagedPipelineMixin, pipeline_class),
                    {"__module__": pipeline_class.__module__, "__qualname__": pipeline_class.__qualname__,
                     "__doc__": pipeline_class.__doc__, "_trash_panda_feature_off": _feature_off(pipeline_class)})
        _STAGED_CLASSES[pipeline_class] = made
    return made


class TrashPandaDiffusionPipeline:
    """Loads a diffusers pipeline so that its large components run in stages (see the module's description)."""

    @classmethod
    def from_pretrained(cls, pipeline_class: Optional[type] = None, source: Union[None, str, Path] = None, *,
                        offload: Optional[Sequence[str]] = None,
                        order: Optional[Sequence[str]] = None, plans: Optional[Mapping[str, Mapping[str, Any]]] = None,
                        preload: Optional[Mapping[str, bool]] = None, staged: Optional[Mapping[str, Any]] = None,
                        groups: Optional[Sequence[Sequence[str]]] = None, variant: Optional[str] = None,
                        compute_dtype: Any = "bf16", device: Union[None, str, torch.device] = None,
                        hub: Optional[bool] = None, revision: Optional[str] = None, token: Optional[str] = None,
                        cache_dir: Union[None, str, Path] = None, local_files_only: bool = False, **kwargs):
        """The pipeline in `source`, an instance of a subclass of `pipeline_class`.

        pipeline_class   the class of `diffusers` to build. It can be left out: `from_pretrained("owner/name")` builds the class
                  that `_class_name` in the folder's `model_index.json` names, looked up in `diffusers`. A class that is given
                  is used as it is, also when it is not the one the folder names. A class that `diffusers` does not have (one
                  that comes with the model) is not run: pass the class
        source    a folder on disk, or a Hugging Face Hub repo id (`"owner/name"`) that is fetched into the Hub's cache,
                  the files that are needed only. A folder that exists is used as a folder
        hub       None decides as above; True means a repo id even if a folder of that name exists, False a folder only
        revision, token, cache_dir, local_files_only   for the Hub: a branch or commit, a login token for gated models
                  (default: the one that is logged in or in HF_TOKEN), the cache folder, and offline use (what is in the
                  cache already)
        offload   the components to stage (default: the models that the pipeline's `model_cpu_offload_seq` names)
        order     the order they run in (default: `model_cpu_offload_seq`)
        plans     {component: arguments of stage() for it}, such as `{"transformer": {"resident_blocks": 12}}`
        preload   what is prepared for the next component while one runs: `{"ram": False, "vram": False}`, which is the
                  default. `ram` reads its RAM tier into memory early (slow on a SATA drive, see the measurements),
                  `vram` loads its GPU blocks early into VRAM that is free (off by default: that VRAM is the running
                  component's working memory, and on a small card the running one then runs out of it)
        staged    {name: model} of diffusers models that the pipeline takes as an argument and that are not in its
                  `model_index.json`, such as `{"controlnet": "controlnet-canny/"}`. A model is a folder with `config.json`
                  and the weights, or a Hub repo id (`"diffusers/controlnet-canny-sdxl-1.0"`, fetched into the Hub's cache,
                  the files that are needed only; a folder that exists wins), or a mapping with more:
                  `{"source": "owner/name", "revision": "refs/pr/3", "hub": True}` (keys: source, revision, hub, token,
                  cache_dir, local_files_only). A key a mapping leaves out is the argument of the same name here, except
                  `revision` and `hub`, which are the pipeline's own: they are None for a staged model (the default branch).
                  `variant` is the pipeline's. Each model is staged as well and given to the pipeline as `name=`; it runs
                  before the denoiser. A list, `{"controlnet": ["canny/", "owner/depth"]}`, is given to the pipeline as a
                  list (it wraps them in a `MultiControlNetModel`); its models are staged as `controlnet_0`,
                  `controlnet_1`, ... (the names for `plans=` and `groups=`) and run in the order of the list
        groups    sets of staged components that are loaded together, and given back together, because they take turns at
                  every step: `[["unet", "controlnet"]]`. Each one is planned for the VRAM that the ones before it left.
                  Default: a ControlNet (`controlnet`, `controlnet_1`, ...) and the denoiser (`unet`, else `transformer`).
                  Pass `[]` for none: each component then loads and is given back in turn, which costs a load at every step
        variant   "fp16" and so on, for the staged components and for the others
        compute_dtype, device   the dtype the staged components are expanded to, and where they run (default: CUDA if
                  there is one)
        **kwargs  the other arguments of the pipeline's `from_pretrained()` (`torch_dtype`, `scheduler`, ...).
                  `low_cpu_mem_usage` is False unless you say otherwise: diffusers needs accelerate for it and prints a
                  warning without, and it concerns only what diffusers loads itself (the tokenizers, the scheduler and the
                  components that are not staged), not the staged models"""
        pipeline_class, source = split_class_and_source(pipeline_class, source, what="TrashPandaDiffusionPipeline.from_pretrained()")
        preload = dict(preload or {})
        unknown = [key for key in preload if key not in _PRELOAD_KEYS]
        if unknown:
            raise ValueError(f"preload has {unknown}; the keys are {list(_PRELOAD_KEYS)}")
        folder = resolve_source(source, hub=hub, variant=variant, revision=revision, token=token, cache_dir=cache_dir,
                                local_files_only=local_files_only)
        if pipeline_class is None:
            pipeline_class = named_class("diffusers", read_pipeline_class_name(folder), what="TrashPandaDiffusionPipeline",
                                         where="model_index.json")
        accepted = inspect.signature(pipeline_class.__init__).parameters
        if not any(p.kind == p.VAR_KEYWORD for p in accepted.values()):
            unknown = [name for name in (staged or {}) if name not in accepted]
            if unknown:
                raise ValueError(f"staged names {unknown}, which {pipeline_class.__name__} does not take as arguments")
        staged = resolve_staged(staged, variant=variant, token=token, cache_dir=cache_dir, local_files_only=local_files_only)
        components = staged_components(pipeline_class, folder, offload=offload, order=order, plans=plans, variant=variant,
                                       compute_dtype=compute_dtype, device=device, extra=staged)
        arguments: Dict[str, Any] = {name: component.module for name, component in components.items()}
        for argument, names in expand_staged(staged)[1].items():          # a list of models is one argument: the pipeline wraps it
            missing = [n for n in names if n not in arguments]
            if missing:
                raise ValueError(f"staged {argument!r}: {missing} have no safetensors weights")
            arguments[argument] = [arguments.pop(n) for n in names]
        given = [name for name in arguments if name in kwargs]
        if given:
            raise ValueError(f"{given} are given as arguments and are staged as well: leave them out of one of them")
        if variant is not None:
            kwargs["variant"] = variant
        kwargs.setdefault("low_cpu_mem_usage", False)       # diffusers wants accelerate for it, and the staged models do not use it
        pipe = _staged_class(pipeline_class).from_pretrained(str(folder), **arguments, **kwargs)
        pipe._trash_panda_stages = Stages(components, ram_preload=preload.get("ram", False),
                                          vram_preload=preload.get("vram", False), device=device,
                                          groups=default_groups(components) if groups is None else groups)
        return pipe


class TrashPandaPipeline(TrashPandaDiffusionPipeline):
    """The name that TrashPandaDiffusionPipeline had in 0.3.0. It works as before and warns; it will be removed."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        warnings.warn("TrashPandaPipeline is now called TrashPandaDiffusionPipeline: use the new name, the old one will be "
                      "removed in a later version", FutureWarning, stacklevel=2)
        return super().from_pretrained(*args, **kwargs)

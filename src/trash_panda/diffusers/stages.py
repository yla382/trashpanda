"""Running the components of a pipeline one at a time, each loading when it is first called.

A pipeline calls its models in its own order (a text encoder, a denoiser, a VAE), and nothing in it says when one is done.
Here every component is a placeholder: the real model class, built inside `empty_weights()`, so its parameters are on the
meta device. Its `forward`, `encode` and `decode` are wrapped. The first call of a component loads it (a stage of a
Coordinator: plan, load, hooks) and gives back the one that was loaded before it, which is the rule that diffusers' own
model offloading follows: a model is done when the next one starts.

    stages = Stages({"text_encoder": Component(te, te_path), "transformer": Component(dit, dit_path)})
    with stages:
        embeds = te(tokens)         # loads the text encoder
        latents = dit(embeds)       # gives the text encoder back, loads the transformer
                                    # leaving the block gives the transformer back

The model objects stay the same ones the pipeline holds: only their weights come and go. Between stages their parameters
are on the meta device again, and their kept buffers (see buffers_to_keep()) are put back when they load again."""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..offload import Coordinator, Step, parse_dtype
from ..transformers.kv_cache import _rows_and_length, call_tokens, kv_cache_bytes
from ..common.meta import buffers_to_keep, place_buffers, restore_buffers, save_buffers, tie_parameters, tied_parameters

METHODS = ("forward", "encode", "decode", "generate")   # the entry points of a model that a pipeline calls
RELEASING = ("generate",)                           # the entry points that give the component back when their call ends


@dataclass
class Component:
    """One model of a pipeline: the placeholder, built inside empty_weights(), and where its weights are.

    `path` is a weight file or an index json (see find_weights()), `key_map` the one that stream_load() takes. `kept` are
    the buffers that the file has nothing for and `ties` the groups of tied weights, as prepare_model() found them (None:
    they are worked out here). `methods`
    are the methods that start the component's stage when they are called: by default `forward`, `encode`, `decode` and
    `generate`, those that the module has. A `generate()` loads the component before it starts and gives it back when it
    returns, instead of when the next component starts. `options` are the arguments of stage() for this component: those of plan() such as
    `resident_blocks` or `max_vram`, `skip_prefixes`, `overlap`."""

    module: nn.Module
    path: Union[str, Path]
    key_map: Any = None
    methods: Optional[Tuple[str, ...]] = None
    options: Dict[str, Any] = field(default_factory=dict)
    kept: Optional[List[str]] = None
    ties: Optional[List[List[str]]] = None


class _Placed:
    """What diffusers finds in `_hf_hook` of a component to know where its inputs go (`execution_device`). It has no
    `pre_forward`, so that the hook of diffusers' own `@apply_forward_hook`, which calls it, does nothing here."""

    def __init__(self, device: torch.device) -> None:
        self.execution_device = device


class Stages:
    """The components of a pipeline, run one at a time in stages. Use it in a `with` block, or call close() when the
    run is over: the component that is loaded then gives its memory back.

    `components` maps a name to its Component, in the order the pipeline runs them: while a component runs, the next one
    is prepared (see Coordinator). `ram_preload` and `vram_preload` are the flags of Coordinator.stage(). `device` is
    where the components run (default: CUDA if there is one). A call to a component made outside a `with` block opens the
    stages as well, and they stay open until close().

    `groups` lists sets of components that are loaded together: `[["controlnet", "unet"]]`. The first call of any member
    loads all of them (see Coordinator.stage_group(): each is planned for the VRAM the ones before it left, in the order
    of the group), and they are given back together, when a component outside the group is called or the stages close.
    Members that alternate (a ControlNet and the UNet, once each at every step) then cost no load per turn, and a member
    may call another one while it runs (the nets inside a `MultiControlNetModel`).

    Outside a group only one component is loaded and runs at a time. A component called while another is running (a
    ControlNet inside a transformer, not in a group) raises a RuntimeError, because loading it would give back the model
    that is running."""

    def __init__(self, components: Mapping[str, Component], *, ram_preload: bool = True, vram_preload: bool = True,
                 device: Union[None, str, torch.device] = None, groups: Optional[Sequence[Sequence[str]]] = None) -> None:
        if not components:
            raise ValueError("Stages needs at least one component")
        self._group_of: Dict[str, Tuple[str, ...]] = {}
        for group in groups or ():
            members = tuple(group)
            unknown = [n for n in members if n not in components]
            if unknown:
                raise ValueError(f"groups names {unknown}, which are not components; they are {list(components)}")
            if len(set(members)) != len(members):
                raise ValueError(f"the names of a group must be different, got {list(members)}")
            taken = [n for n in members if n in self._group_of]
            if taken:
                raise ValueError(f"{taken} are in two groups")
            if len(members) > 1:
                self._group_of.update({n: members for n in members})
        self.components: Dict[str, Component] = dict(components)
        for name, component in self.components.items():
            if isinstance(component.module.__dict__.get("_hf_hook"), _Placed):
                raise ValueError(f"the component {name!r} is staged by another Stages already: detach() that one first")
        self.device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.plans: Dict[str, Any] = {}                    # the plan of each component, from its latest stage
        self._flags = dict(ram_preload=ram_preload, vram_preload=vram_preload)
        self._kept: Dict[str, list] = {}                   # buffers the checkpoint has nothing for, by component
        self._saved: Dict[str, Dict[str, torch.Tensor]] = {}
        self._ties: Dict[str, list] = {}                   # names that share one parameter (tied weights), by component
        self._wrapped: Dict[str, Tuple[str, ...]] = {}
        steps = []
        for name, component in self.components.items():
            kept = component.kept if component.kept is not None else \
                buffers_to_keep(component.module, component.path, component.key_map)
            self._kept[name] = kept
            self._saved[name] = save_buffers(component.module, kept)
            self._ties[name] = component.ties if component.ties is not None else tied_parameters(component.module)
            options = dict(component.options)
            options["skip_prefixes"] = tuple(options.get("skip_prefixes", ())) + tuple(kept)
            if component.key_map is not None:
                options.setdefault("key_map", component.key_map)
            steps.append(Step(name, self._builder(name), component.path, **options))
        self.coordinator = Coordinator(*steps)
        self._opened = False
        self._stage = None                                 # the stage that is open: the context manager of co.stage()
        self._active: Optional[str] = None                 # the component that was called last and is loaded
        self._loaded: Tuple[str, ...] = ()                 # the components that are loaded: one, or a group
        self._warned: set = set()                          # the components whose `to(dtype)` was said already
        self._stale: set = set()                         # loaded components that `to(dtype)` asked to load again in another dtype
        self._reserved: Dict[str, int] = {}                # the VRAM each one's plan keeps free for a KV cache, from a generate() call
        self._running: Optional[str] = None                # the component whose method started the call that is running
        self._depth = 0
        for name, component in self.components.items():
            self._wrap(name, component)

    # -- the placeholders

    def _builder(self, name: str):
        """What a Step calls to get the model: the placeholder itself, with its kept buffers back (release() took them)."""
        component = self.components[name]

        def build():
            restore_buffers(component.module, self._saved[name])
            tie_parameters(component.module, self._ties[name])          # release() broke the ties: the load needs them
            return component.module

        return build

    def _wrap(self, name: str, component: Component) -> None:
        module = component.module
        names = component.methods
        if names is None:
            names = tuple(m for m in METHODS if callable(getattr(module, m, None)))
        for method in names:
            setattr(module, method, self._gated(name, getattr(module, method), release=method in RELEASING))
        module._hf_hook = _Placed(self.device)
        module.to = self._to_gated(name, module.to)
        self._wrapped[name] = tuple(names) + ("to",)

    def _to_gated(self, name: str, inner):
        """`to()` of a component. A pipeline can change the dtype of a model in the middle of a call (diffusers upcasts an fp16
        SDXL VAE with `vae.to(torch.float32)` just before it decodes, and reads `vae.dtype` to decide). The weights of a staged
        component come from its plan, not from the placeholder, so the dtype that `to()` was given becomes the dtype of its next
        load (the `compute_dtype` of its step), and the placeholder follows it. Only a floating dtype that differs from the
        current one is handled here; any other call goes to the module's own `to()`, as before."""
        @functools.wraps(inner)
        def to(*args, **kwargs):
            dtype = next((a for a in (*args, kwargs.get("dtype")) if isinstance(a, torch.dtype) and a.is_floating_point), None)
            component = self.components[name]
            current = parse_dtype(component.options.get("compute_dtype")) or torch.bfloat16
            if dtype is None or dtype == current:
                return inner(*args, **kwargs)
            if name not in self._warned:                   # an SDXL VAE is cast up and back down at every call: say it once
                self._warned.add(name)
                warnings.warn(f"trash-panda: {name} is asked to run in {dtype}, not {current}: it loads in the dtype that "
                              "to() was given from its next load on (this is said once per component)", UserWarning, stacklevel=2)
            component.options["compute_dtype"] = dtype
            self.coordinator._step(name).options["compute_dtype"] = dtype
            self._saved[name] = {k: v.to(dtype) if v.is_floating_point() else v for k, v in self._saved[name].items()}
            if name in self._loaded:                       # its weights are in use: the next activation loads it again
                self._stale.add(name)
                return component.module
            return inner(*args, **kwargs)

        return to

    def _gated(self, name: str, inner, release: bool = False):
        @functools.wraps(inner)
        def gated(*args, **kwargs):
            self._begin(name, self._cache_bytes(name, args, kwargs) if release else 0)
            try:
                return inner(*args, **kwargs)
            finally:
                self._end(release)

        return gated

    def _cache_bytes(self, name: str, args: tuple, kwargs: dict) -> int:
        """The VRAM that the KV cache of this generate() call needs: sized from the prompt and `max_new_tokens` by the sizing
        that TrashPandaModel uses, in the compute dtype of the component. 0 when the call cannot be sized (no tensor
        input, no length given, no config): it then runs with no room kept, as it did before. A cache layout that cannot be
        sized (linear attention, compressed keys, a different shape per layer) raises NotImplementedError that names the component."""
        component = self.components[name]
        config = getattr(component.module, "config", None)
        found = call_tokens(component.module, args, kwargs) if config is not None else None
        if found is None:
            return 0
        rows, total = found
        dtype = parse_dtype(component.options.get("compute_dtype")) or torch.bfloat16
        try:
            return kv_cache_bytes(config, total, batch=rows, dtype=dtype, prompt=_rows_and_length(args, kwargs)[1])
        except NotImplementedError as err:
            raise NotImplementedError(f"generate() of the component {name!r} was refused before anything was loaded: {err}") from err

    def detach(self) -> None:
        """Give the components back as they were: close the stages and take the wrappers and `_hf_hook` off."""
        self.close()
        for name, methods in self._wrapped.items():
            module = self.components[name].module
            for method in methods:
                module.__dict__.pop(method, None)
            if isinstance(module.__dict__.get("_hf_hook"), _Placed):
                del module.__dict__["_hf_hook"]
        self._wrapped = {}

    # -- the stages

    @property
    def active(self) -> Optional[str]:
        """The name of the component that is loaded, or None."""
        return self._active

    @property
    def loaded(self) -> Tuple[str, ...]:
        """The names of the components that are loaded: one, the members of a group, or none."""
        return self._loaded

    def _begin(self, name: str, reserve: int = 0) -> None:
        if self._running is not None and self._running != name and not (name in self._loaded and self._running in self._loaded):
            raise RuntimeError(f"{name!r} was called while {self._running!r} was running. Components that run inside each "
                               "other cannot be staged unless they are in one group: loading one would give back the "
                               "model that is running")
        self.activate(name, reserve)
        if self._running is None:
            self._running = name
        self._depth += 1

    def _end(self, release: bool = False) -> None:
        self._depth -= 1
        if self._depth == 0:
            self._running = None
            if release:                                    # the outermost call was generate(): it is done with the component
                self._leave()

    def _open(self) -> None:
        if not self._opened:
            self.coordinator.__enter__()
            self._opened = True

    def activate(self, name: str, reserve: int = 0) -> None:
        """Load component `name` if it is not loaded, giving back the one that was (a group is loaded and given back as a
        whole). `reserve` is the VRAM to keep free for a KV cache: a component that is loaded with a smaller reserve is
        loaded again (unless it is running), because its plan did not leave room for the cache."""
        if name not in self.components:
            raise KeyError(f"no component named {name!r}; they are {list(self.components)}")
        if name in self._loaded and ((reserve <= self._reserved.get(name, 0) and name not in self._stale)
                                     or self._running is not None):
            self._active = name
            return
        if self._running is not None:
            raise RuntimeError(f"cannot load {name!r} while {self._running!r} is running")
        self._leave()
        self._open()
        members = self._group_of.get(name, (name,))
        if len(members) > 1:
            stage = self.coordinator.stage_group(members, reserve_vram={name: reserve} if reserve else None)
            entered = stage.__enter__()
        else:
            flags = dict(self._flags, reserve_vram=reserve) if reserve else self._flags
            stage = self.coordinator.stage(name, **flags)
            entered = {name: stage.__enter__()}
        self._stage, self._active, self._loaded = stage, name, members
        self._stale -= set(members)
        self._reserved = {name: reserve} if reserve else {}
        try:
            for member, (model, plan, _handle) in entered.items():
                self.plans[member] = plan
                if model is not self.components[member].module:
                    raise RuntimeError(f"the stage of {member!r} gave another model than its placeholder")
                place_buffers(model, self._kept[member], self.device)
                tie_parameters(model, self._ties[member])            # stream_load() fills one name of a tied weight only
        except BaseException:
            self._leave()
            raise

    def _leave(self, error=(None, None, None)) -> None:
        stage, self._stage, self._active, self._loaded, self._reserved = self._stage, None, None, (), {}
        if stage is not None:
            stage.__exit__(*error)

    def close(self, error=(None, None, None)) -> None:
        """Give back the component that is loaded and close the stages. Safe to call twice; the stages open again at the
        next call of a component."""
        try:
            self._leave(error)
        finally:
            if self._opened:
                self._opened = False
                self.coordinator.__exit__(*error)

    def __enter__(self) -> "Stages":
        self._open()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close((exc_type, exc, tb))
        return False

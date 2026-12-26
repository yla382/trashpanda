"""Streaming checkpoint loading: build the model on the meta device, then fill it tensor by tensor.

Each tensor is read lazily from the checkpoint and placed according to its tier:

  normal    (not in any block)       expanded to the compute dtype on the compute device
  gpu_raw   (resident block)         kept in its compact form on the compute device, except a float whose dtype takes
                                     as many bytes as the compute dtype (fp16 for bf16): converted once (cast_at_load)
  ram       (streamed block)         kept in its compact form in system RAM
  disk      (disk block)             not read at all; the hooks read it from the file when needed

"Compact form" means the file's own dtype (for example fp8 with its scale), or the `storage_dtype` you ask for.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import threading
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from . import config
from . import trace as _trace
from ..common.names import scale_key_of, weight_of_scale
from .checkpoint import Checkpoint, name_resolver
from .formats import (
    SCALE_SUFFIX,
    Kind,
    QuantInfo,
    cast_at_load,
    classify,
    expand,
    fp32_of,
    is_block_scale,
    is_fp8,
    parse_comfy_quant,
    parse_dtype,
    quant_info,
    quantize_fp8,
    should_quantize,
)
from .planner import Plan, Tier
from .report import LoadReport

KeyMap = Union[None, Dict[str, str], Callable[[str], str]]


_pin_failed = False


def _pin(t: torch.Tensor) -> torch.Tensor:
    """The tensor in page-locked memory, from which a copy to the GPU runs at the speed of the bus (a copy from pageable memory,
    such as a tensor mapped from the file, is about 2.5 times slower on PCIe 5). A tensor that is pinned already is returned
    as it is; when the memory cannot be pinned, so is the tensor, with a warning the first time."""
    global _pin_failed
    if t.is_pinned():
        return t
    try:
        return t.pin_memory()
    except RuntimeError as err:
        if not _pin_failed:
            _pin_failed = True
            warnings.warn(f"trash-panda: could not pin the tensors of the streamed blocks ({err}); they stay in pageable memory, "
                          "which copies to the GPU more slowly.", stacklevel=2)
        return t


def _should_pin(requested: bool, device) -> bool:
    """Pinning needs a CUDA device to copy to; without one it would only take memory."""
    return bool(requested) and torch.cuda.is_available() and str(device).startswith("cuda")


def _read_pair(ck: Checkpoint, key: str, scale_key: Optional[str]):
    """A tensor and its scale, each read with one big read into memory of its own. Runs on a reader thread."""
    return ck.read_tensor(key), (ck.read_tensor(scale_key) if scale_key is not None else None)


def _read_pair_timed(ck: Checkpoint, key: str, scale_key: Optional[str], tr):
    """The same, for a recording: (the pair, when it began, when it ended, the track of this thread)."""
    began = tr.now()
    pair = _read_pair(ck, key, scale_key)
    return pair, began, tr.now(), tr.thread_track()


class DeferredLoad:
    """The tensors of resident blocks that stream_load() left on the meta device, to be loaded one block at a time."""

    def __init__(self, items: Dict[str, list], store: Callable, trace: Any = None) -> None:
        self.items  = items           # block prefix -> [(key, target, has_scale, scale_key), ...]
        self._store = store
        self.trace  = trace           # the trace of the model, when a recording is on
        self.loaded = set()           # prefixes that are on the compute device already
        self._lock  = threading.Lock()

    def prefixes(self) -> list:
        return list(self.items)

    def load(self, prefix: str, copy: Optional[Callable] = None) -> None:
        """Read the block's tensors from the checkpoint and put them on the compute device. A block that is loaded
        already is left alone, so two threads can share the work. `copy(tensor, device)` replaces the plain
        `tensor.to(device)` that moves a tensor to the device."""
        with self._lock:
            if prefix in self.loaded:
                return
            for key, target, has_scale, scale_key in self.items.get(prefix, ()):
                self._store(key, target, "gpu_raw", has_scale, scale_key, copy=copy)
            self.loaded.add(prefix)

    def demote(self, prefix: str) -> bool:
        """Give the block to the RAM tier instead of the GPU: its tensors are put in RAM, mapped from the file like the
        rest of the RAM tier, and the block is taken off this list. Returns False, and does nothing, if the block is on
        the compute device already."""
        with self._lock:
            if prefix in self.loaded:
                return False
            for key, target, has_scale, scale_key in self.items.get(prefix, ()):
                self._store(key, target, "ram", has_scale, scale_key)
            self.items.pop(prefix, None)
            return True


@dataclass
class OffloadState:
    """Remembered on the model so install_offload() knows what the loader did."""
    plan: Optional[Plan]
    device: str
    compute_dtype: torch.dtype
    checkpoint: Checkpoint
    disk_keys: Dict[str, Tuple[str, Optional[str]]] = field(default_factory=dict)   # param name -> (key, scale key)
    quant: Dict[str, QuantInfo] = field(default_factory=dict)       # param name -> how an int8 weight is expanded
    deferred: Optional[DeferredLoad] = None
    trace: Any = None                 # the trace of the model, when a recording is on


def _navigate(module: nn.Module, name: str) -> Tuple[nn.Module, str]:
    *path, leaf = name.split(".")
    for part in path:
        module = getattr(module, part)
    return module, leaf


def _assign(model: nn.Module, name: str, tensor: torch.Tensor) -> None:
    owner, leaf = _navigate(model, name)
    if leaf in owner._parameters:
        owner._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in owner._buffers:
        owner._buffers[leaf] = tensor
    else:
        raise KeyError(name)


def _set_scale(model: nn.Module, name: str, scale: torch.Tensor) -> None:
    owner, leaf = _navigate(model, name)
    buf = leaf + SCALE_SUFFIX
    if buf in owner._buffers:
        owner._buffers[buf] = scale
    else:
        owner.register_buffer(buf, scale, persistent=False)


def _to_meta(model: nn.Module, name: str) -> None:
    """Free a real parameter's memory when its data stays on disk."""
    owner, leaf = _navigate(model, name)
    if leaf in owner._parameters and owner._parameters[leaf] is not None:
        p = owner._parameters[leaf]
        if not p.is_meta:
            owner._parameters[leaf] = nn.Parameter(torch.empty_like(p, device="meta"), requires_grad=False)


def _enable_faulthandler() -> None:
    """Turn faulthandler on, so that a crash in native code (an access violation, a segmentation fault) prints the Python
    traceback of every thread: where the process was when it died. Nothing is printed unless it crashes. It stays as it is
    when it is on already (the user's own setting, `-X faulthandler`, PYTHONFAULTHANDLER=1), when TRASH_PANDA_FAULTHANDLER
    turns it off, and when stderr has no file descriptor to write to (a notebook). A process that the system ends, as when
    memory runs out, leaves no trace here: nothing runs in it then."""
    if not config.current().faulthandler or faulthandler.is_enabled():
        return
    try:
        faulthandler.enable(all_threads=True)
    except (AttributeError, OSError, ValueError, RuntimeError):
        pass


_allocator_set = False


def _enable_expandable_segments() -> None:
    """Let PyTorch's CUDA allocator grow its segments instead of caching blocks of fixed sizes. A pipeline frees one model
    and loads the next; with fixed segments, the memory the first one gave back often does not fit the tensors of the
    next one, and the allocator reserves new memory beside it (SDXL at 6 GB: 0.38 GB cached and unused when the UNet
    started, a peak 0.6 GB higher). Done once, and only when TRASH_PANDA_EXPANDABLE_SEGMENTS is on, CUDA is there, the user
    has not configured the allocator (PYTORCH_CUDA_ALLOC_CONF or PYTORCH_ALLOC_CONF), and not on Windows, where PyTorch
    does not support it. Segments made before this keep their kind."""
    global _allocator_set
    if _allocator_set:
        return
    _allocator_set = True
    if (not config.current().expandable_segments or not torch.cuda.is_available() or sys.platform == "win32"
            or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF")):
        return
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) or torch.cuda.memory._set_allocator_settings
    try:
        with warnings.catch_warnings():                     # the older name warns that it is deprecated
            warnings.simplefilter("ignore", FutureWarning)
            setter("expandable_segments:True")
    except (AttributeError, RuntimeError):
        pass


def stream_load(
    model: nn.Module,
    path,
    plan: Optional[Plan] = None,
    *,
    offload_prefixes: Sequence[str] = (),
    resident_prefixes: Sequence[str] = (),
    disk_prefixes: Sequence[str] = (),
    skip_prefixes: Sequence[str] = (),
    defer_prefixes: Sequence[str] = (),
    ram_in_memory: Optional[bool] = None,
    ram_in_memory_prefixes: Optional[Sequence[str]] = None,
    pin_ram: Optional[bool] = None,
    compute_dtype: Union[str, torch.dtype] = "bf16",
    storage_dtype: Union[None, str, torch.dtype] = "auto",
    device: Optional[str] = None,
    key_map: KeyMap = None,
) -> LoadReport:
    """Fill a meta-device `model` from the checkpoint at `path` (file, shard folder or index json).

    Either pass a `plan` (from plan() or Plan.manual()) or give the prefixes directly:
      offload_prefixes   tensors whose names start with these wait in RAM in compact form
      resident_prefixes  ... wait on the compute device in compact form (subset of the above, wins over it)
      disk_prefixes      ... are not loaded; they are read from the file when needed (wins over both)
      skip_prefixes      model entries with these prefixes are neither loaded nor required
      defer_prefixes     resident blocks (a subset of resident_prefixes) whose tensors are left on the meta device;
                         `model._trash_panda_state.deferred.load(prefix)` loads one of them later (install_offload()
                         does that on a worker thread, and the block waits for it)
      ram_in_memory      read the RAM tier into memory of its own, not mapped from the file (default: the
                         TRASH_PANDA_RAM_IN_MEMORY setting). A mapped RAM tier is not read at all here, only on first use
      ram_in_memory_prefixes  only the RAM-tier blocks with these prefixes are read into memory; the others stay
                         mapped from the file. When it is given, `ram_in_memory` is not used
      pin_ram            keep the RAM tier in page-locked (pinned) memory (default: the TRASH_PANDA_PIN_RAM setting). Every
                         streamed tensor is read here, not on first use, and copies to the GPU at the speed of the bus
                         instead of about 2.5 times slower. Needs a CUDA device; without one it does nothing
    Anything else is expanded to `compute_dtype` on `device` right away.

    key_map  optional dict or function mapping checkpoint key -> model name.
    Returns a LoadReport (print it) and remembers the settings on the model for install_offload().
    """
    began_all = time.perf_counter()
    _enable_faulthandler()
    _enable_expandable_segments()
    tr = _trace.loading_model()                             # the trace of the model that this thread is loading, if one is recorded
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if plan is not None:
        cdt, sdt = plan.compute_dtype, plan.storage_dtype
        offload_prefixes = tuple(offload_prefixes) + plan.prefixes(Tier.RAM)
        resident_prefixes = tuple(resident_prefixes) + plan.prefixes(Tier.GPU)
        disk_prefixes = tuple(disk_prefixes) + plan.prefixes(Tier.DISK)
    else:
        cdt, sdt = parse_dtype(compute_dtype) or torch.bfloat16, parse_dtype(storage_dtype)
    offload_prefixes, resident_prefixes = tuple(offload_prefixes), tuple(resident_prefixes)
    disk_prefixes, skip_prefixes = tuple(disk_prefixes), tuple(skip_prefixes)
    defer_prefixes = tuple(defer_prefixes)

    fp32 = fp32_of(model)                                    # weights that stay float32 whatever the compute dtype
    expected = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    skipped = {n for n in expected if n.startswith(skip_prefixes)} if skip_prefixes else set()
    quant_device = "cuda" if torch.cuda.is_available() else "cpu"
    resolve = name_resolver(expected, key_map)

    def tier_of(name: str) -> str:
        if disk_prefixes and name.startswith(disk_prefixes):
            return "disk"
        if resident_prefixes and name.startswith(resident_prefixes):
            return "gpu_raw"
        if offload_prefixes and name.startswith(offload_prefixes):
            return "ram"
        return "normal"

    ck = path if isinstance(path, Checkpoint) else Checkpoint(path)
    report = LoadReport()
    loaded = set()
    disk_keys: Dict[str, Tuple[str, Optional[str]]] = {}
    quants: Dict[str, QuantInfo] = {}                        # model name -> QuantInfo, for the int8 weights of the file
    deferred_items: Dict[str, list] = {}
    cfg = config.current()
    in_memory = cfg.ram_in_memory if ram_in_memory is None else bool(ram_in_memory)
    memory_prefixes = None if ram_in_memory_prefixes is None else tuple(ram_in_memory_prefixes)
    pin = _should_pin(cfg.pin_ram if pin_ram is None else pin_ram, device)
    spent = defaultdict(float)                               # seconds per tier, for the profile
    ram_jobs: list = []                                      # streamed tensors to read into memory of their own, after the rest
    ram_read = {"seconds": 0.0, "bytes": 0}                  # what that took, for the profile

    def store(key: str, target: str, tier: str, has_scale: bool, scale_key: str, preloaded=None, copy=None) -> None:
        """Put one tensor where its tier says. It is read here, unless `preloaded` already holds it and its scale."""
        began = tr.now() if tr is not None else 0
        if preloaded is None:
            raw = ck.get_tensor(key)
            scale = ck.get_tensor(scale_key) if has_scale else None
        else:
            raw, scale = preloaded
        qinfo = quants.get(target)                          # not None for an int8 weight with a comfy_quant json
        tdt = torch.float32 if target in fp32 else cdt      # the dtype this tensor runs in
        kind = classify(raw.dtype, has_scale, qinfo, scale is not None and is_block_scale(raw.shape, scale.shape)) if (raw.is_floating_point() or qinfo is not None) else None

        if tier == "normal":
            tensor = expand(raw, scale, tdt, device, qinfo) if (raw.is_floating_point() or qinfo is not None) else raw.to(device)
            _assign(model, target, tensor)
            report.add("normal", tensor.numel() * tensor.element_size())
        else:
            if kind == Kind.CAST and sdt is not None and target not in fp32:
                if is_fp8(sdt) and should_quantize(key, tuple(raw.shape)):
                    raw, scale = quantize_fp8(raw.to(quant_device), sdt)
                    kind = Kind.FP8_SCALED
                elif not is_fp8(sdt):
                    raw = raw.to(sdt)
            dest = device if tier == "gpu_raw" else "cpu"
            to_dest = copy if copy is not None and tier == "gpu_raw" else (lambda t, d: t.to(d))
            raw = to_dest(raw, dest)
            if tier == "ram" and pin:
                raw = _pin(raw)
            if tier == "gpu_raw" and kind == Kind.CAST and cast_at_load(raw.dtype, tdt, None if target in fp32 else sdt, scale is not None):
                raw = raw.to(tdt)                           # once, on the device, instead of on every run (cast_at_load)
            _assign(model, target, raw)
            nbytes = raw.numel() * raw.element_size()
            if scale is not None:
                scale = to_dest(scale, dest)
                if tier == "ram" and pin:
                    scale = _pin(scale)
                _set_scale(model, target, scale)
                nbytes += scale.numel() * scale.element_size()
            report.add(tier, nbytes, kind.value if kind is not None else None)
            if tr is not None and tier == "gpu_raw":
                tr.load(target, nbytes, began, tr.now(), "chunked" if copy is not None else "mmap" if ck.mapped else "read")
            elif tr is not None and tier == "ram" and preloaded is None and not pin:     # left mapped from the file: nothing is read now
                tr.mapped(target, nbytes)

    with ck:
        for key in ck.keys():
            if key.endswith(".comfy_quant"):
                report.aux_keys += 1
                continue
            if weight_of_scale(key, ck) is not None:
                continue                                    # a sibling scale, read together with its weight
            target = resolve(key)
            if target is None:
                report.unexpected.append(key)
                continue
            if target in skipped:
                report.skipped += 1
                continue

            info = ck.info(key)
            tdtype = info.torch_dtype
            found = scale_key_of(key, ck)
            scale_key = found or key + "_scale"
            has_scale = found is not None
            quant_key = key[: -len(".weight")] + ".comfy_quant" if key.endswith(".weight") else None
            if (tdtype is None or not tdtype.is_floating_point) and quant_key is not None and quant_key in ck:
                # integer data with ComfyUI metadata: int8_tensorwise is read, any other format is refused by name
                quants[target] = quant_info(parse_comfy_quant(ck.get_tensor(quant_key)), key)
                if not has_scale:
                    raise RuntimeError(f"'{key}' is an int8 weight but the checkpoint has no '{scale_key}' tensor.")
            tier = tier_of(target)

            if tier == "disk":
                if getattr(ck, "is_converted", None) is not None and ck.is_converted(key):
                    raise NotImplementedError(
                        f"{target!r} is made by a conversion of the model's library (it fuses or splits tensors of the file), "
                        "which trash-panda applies as the weights load: it can wait on the GPU or in RAM, not on the disk tier. "
                        "Give the plan room for it (max_ram, or a larger max_vram).")
                disk_keys[target] = (key, scale_key if has_scale else None)
                _to_meta(model, target)
                report.add("disk", info.nbytes)
                loaded.add(target)
                continue

            if tier == "gpu_raw" and defer_prefixes and target.startswith(defer_prefixes):
                prefix = next(p for p in defer_prefixes if target.startswith(p))
                deferred_items.setdefault(prefix, []).append((key, target, has_scale, scale_key))
                loaded.add(target)
                continue

            if tier == "ram" and (in_memory if memory_prefixes is None else target.startswith(memory_prefixes)):
                ram_jobs.append((key, target, has_scale, scale_key))
            else:
                began = time.perf_counter()
                store(key, target, tier, has_scale, scale_key)
                spent[tier] += time.perf_counter() - began
            loaded.add(target)

        if ram_jobs:                                        # one big read per tensor, several at a time, in the order of the file
            began = time.perf_counter()
            with ThreadPoolExecutor(max_workers=max(cfg.ram_read_threads, 1)) as pool:
                def submit(key, has_scale, scale_key):
                    scale = scale_key if has_scale else None
                    return pool.submit(_read_pair, ck, key, scale) if tr is None else pool.submit(_read_pair_timed, ck, key, scale, tr)

                reads = [submit(key, has_scale, scale_key) for key, _t, has_scale, scale_key in ram_jobs]
                for (key, target, has_scale, scale_key), read in zip(ram_jobs, reads):
                    pair = read.result()
                    if tr is not None:
                        pair, read_began, read_ended, read_track = pair
                        tr.read_ram(target, sum(t.numel() * t.element_size() for t in pair if t is not None), read_began, read_ended, read_track)
                    ram_read["bytes"] += sum(t.numel() * t.element_size() for t in pair if t is not None)
                    store(key, target, "ram", has_scale, scale_key, preloaded=pair)
            ram_read["seconds"] = time.perf_counter() - began
            spent["ram"] += ram_read["seconds"]

    if cfg.profile:
        tiers = ", ".join(f"{tier} {seconds:.2f} s" for tier, seconds in spent.items())
        later = "; blocks loaded while the model runs are not counted" if deferred_items else ""
        print(f"trash-panda: stream_load took {time.perf_counter() - began_all:.2f} s ({tiers}{later})")
        if ram_read["bytes"]:
            gb = ram_read["bytes"] / 1e9
            print(
                f"trash-panda: read {gb:.2f} GB of streamed-block tensors into memory in {ram_read['seconds']:.2f} s "
                f"({gb / max(ram_read['seconds'], 1e-9):.2f} GB/s, {max(cfg.ram_read_threads, 1)} threads)"
            )

    missing = expected - loaded - skipped
    if missing:
        names = sorted(missing)
        raise RuntimeError(
            f"{len(names)} model tensors were not found in the checkpoint, e.g. {names[:5]}. "
            "Use skip_prefixes for parts you do not need, or key_map to translate names."
        )

    n_plain = report.kinds.get(Kind.FP8_PLAIN.value, 0)
    if n_plain:
        report.warnings.append(
            f"{n_plain} fp8 tensors have no scale tensor; they are used as stored (scale 1.0). "
            "A scaled fp8 checkpoint is usually more accurate."
        )

    model._trash_panda_state = OffloadState(
        plan=plan, device=device, compute_dtype=cdt, checkpoint=ck, disk_keys=disk_keys, quant=quants,
        deferred=DeferredLoad(deferred_items, store, tr) if deferred_items else None, trace=tr,
    )
    return report

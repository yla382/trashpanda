"""Deciding where each block lives: GPU (resident), RAM (streamed) or disk (streamed).

A `Plan` is a plain, editable object. `plan()` builds one automatically from the checkpoint's sizes and
the machine's free memory; `Plan.manual()` builds one by hand. Everything downstream (loader, hooks) just
executes whatever plan it is given, so automatic and manual plans behave identically afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, List, Optional, Sequence, Set, Tuple, Union, Dict

import torch
import torch.nn as nn

from . import config
from ..common.names import scale_key_of, weight_of_scale
from .blocks import BlockGroup, find_blocks
from .checkpoint import Checkpoint, name_resolver
from .formats import cast_at_load, expanded_nbytes, fp32_of, is_fp8, parse_dtype, stored_dtype, stored_nbytes
from .hardware import Hardware, detect_hardware
from .report import fmt_bytes

_GB = 1024 ** 3
_PINNED_BUFFERS = config.DEFAULTS.pinned_buffers   # kept for older imports; plan() reads config.current()

def _auto_ram_reserve(hw: Hardware, cfg: Optional[config.Defaults] = None) -> int:
    """RAM kept free for the OS and other programs: a share of the machine's RAM, within a lower and an upper limit
    (8%, between 1 and 4 GB by default, see config)"""
    cfg = cfg or config.current()
    if not hw.ram_total:
        return int(cfg.ram_reserve_unknown_gb * _GB)
    return int(min(max(cfg.ram_reserve_fraction * hw.ram_total, cfg.ram_reserve_min_gb * _GB), cfg.ram_reserve_max_gb * _GB))


class Tier(str, Enum):
    GPU = "gpu"      # resident: kept on the compute device
    RAM = "ram"      # waits in system RAM, streamed to the device when its block runs
    DISK = "disk"    # stays in the checkpoint file, read when its block runs


@dataclass
class BlockPlan:
    prefix: str                     # e.g. "blocks.3."
    tier: Tier = Tier.RAM
    stored_bytes: int = 0           # size while waiting (compact form)
    expanded_bytes: int = 0         # size once expanded to the compute dtype
    expands_streamed: bool = False  # converted to the compute dtype each time it runs when it is streamed
    expands_on_gpu: bool = False    # ... and when it is resident (kept compact on the GPU: fp8, or a storage dtype that was asked for)


@dataclass
class Plan:
    blocks: List[BlockPlan]
    compute_dtype: torch.dtype = torch.bfloat16
    storage_dtype: Optional[torch.dtype] = None
    other_bytes: int = 0                 # weights outside any block (kept expanded on the device)
    stream_buffer_bytes: int = 0         # room for the block that runs: a streamed block's copy, or a converted copy (+ temporaries)
    staging_bytes: int = 0               # room for the blocks staged on the device ahead of time
    lookahead: int = field(default_factory=lambda: config.current().lookahead)   # how many blocks ahead they are staged
    vram_budget: int = 0
    ram_budget: int = 0
    headroom_bytes: int = 0              # VRAM kept free for activations when the plan was made (taken off the VRAM budget)
    reserve_bytes: int = 0               # the part of the headroom that the caller asked to keep for itself (reserve_vram)
    spare_staging_bytes: int = 0         # VRAM of the staging above that the look-ahead no longer uses (set by the prefetcher)
    warnings: List[str] = field(default_factory=list)
    source: str = "auto"                 # "auto" or "manual"

    # -- reading the plan
    def prefixes(self, tier: Tier) -> Tuple[str, ...]:
        return tuple(b.prefix for b in self.blocks if b.tier == tier)

    @property
    def resident(self) -> Tuple[str, ...]:
        return self.prefixes(Tier.GPU)

    @property
    def streamed(self) -> Tuple[str, ...]:
        return self.prefixes(Tier.RAM)

    @property
    def disk(self) -> Tuple[str, ...]:
        return self.prefixes(Tier.DISK)

    # -- editing the plan
    def assign(
        self,
        tier: Tier,
        *,
        indices: Optional[Iterable[int]] = None,
        prefixes: Optional[Iterable[str]] = None,
    ) -> "Plan":
        """Move blocks to `tier`, selected by position (`indices`) and/or `prefixes`. Returns self."""
        wanted = {_norm_prefix(p) for p in (prefixes or [])}
        idx = set(indices or [])
        for i, b in enumerate(self.blocks):
            if i in idx or b.prefix in wanted:
                b.tier = Tier(tier)
        return self

    @classmethod
    def manual(
        cls,
        *,
        resident: Sequence[str] = (),
        streamed: Sequence[str] = (),
        disk: Sequence[str] = (),
        compute_dtype: Union[str, torch.dtype] = "bf16",
        storage_dtype: Union[None, str, torch.dtype] = "auto",
    ) -> "Plan":
        """Build a plan by hand from lists of block prefixes ("blocks.0." ...)."""
        blocks = (
            [BlockPlan(_norm_prefix(p), Tier.GPU) for p in resident]
            + [BlockPlan(_norm_prefix(p), Tier.RAM) for p in streamed]
            + [BlockPlan(_norm_prefix(p), Tier.DISK) for p in disk]
        )
        return cls(
            blocks=blocks,
            compute_dtype=parse_dtype(compute_dtype) or torch.bfloat16,
            storage_dtype=parse_dtype(storage_dtype),
            source="manual",
        )

    def summary(self) -> str:
        dtype_name = str(self.compute_dtype).replace("torch.", "")
        lines = [f"Plan ({self.source}): {len(self.blocks)} blocks, compute dtype {dtype_name}"]
        for tier, label in (
            (Tier.GPU, "resident on the GPU"),
            (Tier.RAM, "streamed from RAM"),
            (Tier.DISK, "streamed from disk"),
        ):
            chosen = [b for b in self.blocks if b.tier == tier]
            if chosen:
                size = fmt_bytes(sum(b.stored_bytes for b in chosen)) if any(b.stored_bytes for b in chosen) else "size unknown"
                lines.append(f"  {len(chosen):>3} blocks {label}: {size}")
        if self.other_bytes:
            lines.append(f"  weights outside blocks (on the device): {fmt_bytes(self.other_bytes)}")
        if self.stream_buffer_bytes:
            lines.append(f"  room reserved for the block that runs: {fmt_bytes(self.stream_buffer_bytes)}")
        if self.staging_bytes:
            lines.append(f"  room reserved for blocks staged ahead (look-ahead {self.lookahead}): {fmt_bytes(self.staging_bytes)}")
        if self.reserve_bytes:
            lines.append(f"  VRAM reserved for the caller (reserve_vram, in the headroom): {fmt_bytes(self.reserve_bytes)}")
        if self.vram_budget:
            lines.append(f"  VRAM budget: {fmt_bytes(self.vram_budget)}   RAM budget: {fmt_bytes(self.ram_budget)}")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)

    __str__ = summary


def _norm_prefix(p: str) -> str:
    return p if p.endswith(".") else p + "."


_UNITS = {
    "b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12,
    "kib": 1024, "mib": 1024 ** 2, "gib": 1024 ** 3, "tib": 1024 ** 4,
}


def parse_bytes(value: Union[None, int, float, str]) -> Optional[int]:
    """'9GB' / '8GiB' / 1500000000 -> bytes. None -> None."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    s = str(value).strip().lower().replace(" ", "")
    for unit in sorted(_UNITS, key=len, reverse=True):
        if s.endswith(unit):
            return int(float(s[: -len(unit)]) * _UNITS[unit])
    return int(float(s))


def _is_scale_key(key: str, ck: Checkpoint) -> bool:
    return weight_of_scale(key, ck) is not None


def _is_int8_weight(key: str, ck: Checkpoint) -> bool:
    """True for an integer weight that has a `.comfy_quant` json: it is stored compact and expands to the compute dtype."""
    dtype = ck.info(key).torch_dtype
    return key.endswith(".weight") and (dtype is None or not dtype.is_floating_point) \
        and key[: -len(".weight")] + ".comfy_quant" in ck


def _model_names(ck: Checkpoint, model: nn.Module, key_map) -> Dict[str, Optional[str]]:
    """For every checkpoint key, the model name it fills (None if  it fills nothing). A scale or comfy_quany key follows its weights."""
    expected = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    resolve = name_resolver(expected, key_map)
    names = {}
    for k in ck.keys():
        if k.endswith(".comfy_quant"):
            k_w = k[: -len("comfy_quant")] + "weight"
        elif _is_scale_key(k, ck):
            k_w = weight_of_scale(k, ck)
        else:
            k_w = k
        names[k] = resolve(k_w)
    return names


def _spread_disk_blocks(rest: List[BlockPlan], ram_budget: int) -> set:
    """Choose which of the blocks outside the GPU go to disk: as few as it takes for the others to fit in `ram_budget`, 
    spared evenly so that each disk read has other blocks' compute next to it to hide behind."""
    total = sum(b.stored_bytes for b in rest)
    m     = len(rest)
    for k in range(m + 1):
        chosen = {int((i + 0.5) * m / k) for i in range(k)} if k else set()
        if total - sum(rest[i].stored_bytes for i in chosen) <= ram_budget:
            return chosen
    return set(range(m))


def _pinned_size(nbytes: int) -> int:
    """The size PyTorch gives a pinned buffer: it rounds every pinned allocation up to the next power of two
    (measured on PyTorch 2.5.1: two buffers of 0.7 GB took 2.15 GB, and one of 1.1 GB too the same)."""
    return 1 << (nbytes - 1).bit_length() if nbytes > 0 else 0


def _pinned_growth(count: int, nbytes: int, held: Sequence[int] = ()) -> int:
    """The pinned memory a pool of `count` buffers has to add to hold blocks of `nbytes`, when its buffers already have
    the sizes in `held` (0 for a buffer that is not allocated yet; only the first `count` buffers are used). A buffer
    that is big enough costs nothing more, and a smaller one is replaced by a bigger one, which costs the difference."""
    size = _pinned_size(nbytes)
    have = list(held)[:count] + [0] * max(count - len(held), 0)
    return sum(max(size - h, 0) for h in have)


def ram_overhead(p: Plan, hw: Hardware, min_free_ram: Union[None, int, str] = None, pinned_held: Sequence[int] = ()) -> int:
    """The RAM that plan() keeps back from the RAM tier of `p`: `min_free_ram` for the system and the pinned staging
    buffers of the blocks that are not on the GPU, less what a pool shared with earlier models holds already (the sizes
    of its buffers are `pinned_held`; that memory is not in the free RAM any more). What is free in RAM, minus this, is
    what the RAM tier can take."""
    cfg = config.current()
    min_free_ram = cfg.min_free_ram if min_free_ram is None else min_free_ram
    if isinstance(min_free_ram, str) and min_free_ram.strip().lower() == "auto":
        reserve = _auto_ram_reserve(hw, cfg)
    else:
        reserve = parse_bytes(min_free_ram) or 0
    streamed = max((b.stored_bytes for b in p.blocks if b.tier != Tier.GPU), default=0)
    pinned = _pinned_growth(cfg.pinned_buffers, streamed, pinned_held) if hw.vram_total and int(p.lookahead) > 0 else 0
    return reserve + pinned


def _reserve(resident: Sequence[BlockPlan], streamed: Sequence[BlockPlan], lookahead: int,
             factor: Optional[float] = None) -> Tuple[int, int]:
    """(buffer, staging): the VRAM a plan keeps besides its resident weights, when `resident` are on the GPU and
    `streamed` are not. Only one block runs at a time, so the buffer is the room of the block that needs the most while
    it runs:
      a resident block that is converted each time it runs (kept compact on the GPU) needs its converted copy;
      a streamed block needs its copy on the GPU, or, when it is converted as it runs, its converted copy and the
      temporaries of the conversion (`factor` times the converted size, config.stream_buffer_factor).
    The staging is `lookahead` blocks of the largest streamed size, the blocks copied ahead of time. Nothing is kept for
    streaming when nothing is streamed."""
    factor = config.current().stream_buffer_factor if factor is None else factor
    buffer = max((int(b.expanded_bytes * factor) for b in resident if b.expands_on_gpu), default=0)
    if not streamed:
        return buffer, 0
    running = max(int(b.expanded_bytes * factor) if b.expands_streamed else b.stored_bytes for b in streamed)
    return max(buffer, running), max(int(lookahead), 0) * max(b.stored_bytes for b in streamed)


def _stream_reserves(p: Plan, could_stream: Iterable[str] = ()) -> Tuple[int, int]:
    """(small, full): the VRAM plan `p` keeps besides its resident weights when every block is on the GPU, and when the
    blocks outside the GPU (and those in `could_stream`, prefixes of blocks that may yet be moved off it) are streamed."""
    extra = set(could_stream)
    streamed = [b for b in p.blocks if b.tier != Tier.GPU or b.prefix in extra]
    resident = [b for b in p.blocks if b.tier == Tier.GPU and b.prefix not in extra]
    small = sum(_reserve(p.blocks, (), p.lookahead))
    full = sum(_reserve(resident, streamed, p.lookahead)) if streamed else small
    return small, full


def vram_kept_back(p: Plan) -> int:
    """The VRAM that plan `p` keeps free: the headroom for activations and the room for streaming its blocks."""
    small, full = _stream_reserves(p)
    return p.headroom_bytes + (full if any(b.tier != Tier.GPU for b in p.blocks) else small)


def refit_gpu_blocks(
    p: Plan,
    ordered: Sequence[BlockPlan],
    available: int,
    headroom: int,
    pending: Set[str],
    promotable: Set[str],
) -> Tuple[List[str], List[str]]:
    """Fit the GPU part of plan `p` to the VRAM that is really free, as the model is about to run.

    `available` is the VRAM free now, which the blocks already on the GPU have used up. `headroom` is the part of it kept
    for activations. `ordered` is the blocks in the order they run. `pending` are the blocks planned for the GPU whose
    weights are not there yet; `promotable` are RAM-tier blocks that are in memory and could be moved to the GPU.
    A pending block that fits stays planned for the GPU; one that does not is demoted to the RAM tier ("put what you
    can"). What is left after the pending blocks is given to the promotable ones, in run order, up to the first that does
    not fit. Room is kept for the buffer and the staged blocks of the streamed blocks (none if everything ends on the
    GPU). Returns (promoted, demoted) as lists of prefixes. The plan is not changed."""
    small, full = _stream_reserves(p, could_stream=pending)
    streamed_now = any(b.tier != Tier.GPU for b in p.blocks)

    def walk(reserve: int) -> Tuple[List[str], List[str]]:
        room = available - headroom - reserve
        promoted: List[str] = []
        demoted: List[str] = []
        for b in ordered:
            if b.prefix in pending:
                if b.stored_bytes <= room:
                    room -= b.stored_bytes
                else:
                    demoted.append(b.prefix)
        for b in ordered:
            if b.prefix in promotable:
                if b.stored_bytes > room:
                    break
                room -= b.stored_bytes
                promoted.append(b.prefix)
        return promoted, demoted

    if streamed_now:
        return walk(full)
    promoted, demoted = walk(small)
    return (promoted, demoted) if not demoted else walk(full)


def plan(
    model: nn.Module,
    checkpoint: Union[str, Checkpoint],
    *,
    compute_dtype: Union[str, torch.dtype] = "bf16",
    storage_dtype: Union[None, str, torch.dtype] = "auto",
    resident_blocks: Optional[int] = None,
    max_vram: Union[None, int, str] = None,
    headroom_vram: Union[None, int, str] = None,
    activation_vram: Union[None, int, str] = None,
    reserve_vram: Union[None, int, str] = None,
    max_ram: Union[None, int, str] = None,
    min_free_ram: Union[None, int, str] = None,
    allow_disk: bool = True,
    lookahead: Optional[int] = None,
    spread_disk: bool = True,
    hardware: Optional[Hardware] = None,
    groups: Optional[List[BlockGroup]] = None,
    key_map=None,
    skip_prefixes: Sequence[str] = (),
    pinned_held: Sequence[int] = (),
) -> Plan:
    """Decide where each block lives. Every argument that is set explicitly overrides the automatic choice.
    Arguments left as None take their default from config (see config.py, which also lists the TRASH_PANDA_<NAME>
    environment overrides).

    resident_blocks  force this many blocks (from the start) to be GPU-resident instead of "as many as fit". Without it,
                     the largest blocks are kept first, and smaller ones fill the room that is left
    max_vram         VRAM to use (default: what is free right now)
    headroom_vram    VRAM kept free for activations, the CUDA context and other programs (default "1.0GB")
    activation_vram  measured GPU memory the activations need (see measure_activation_vram); replaces headroom_cram
    reserve_vram     VRAM kept free for something that is made after the plan, such as the KV cache that generate() creates (default
                     0). It is taken off the VRAM budget on top of the headroom, and stays kept back when blocks are promoted
    max_ram          RAM to use for streamed blocks (default: what is available right now)
    min_free_ram     RAM kept free for the operating system and other programs ("auto": 8% of the machine's RAM, 1 to 4GB)
    allow_disk       blocks that do not fit in RAM stay in the checkpoint file (slow) instead of RAM
    lookahead        how many blocks ahead the next weights are staged on the GPU (default 0: each streamed block is copied as
                     it runs, and no pinned buffers are made); the plan leaves room for them
    spread_disk      put the disk blocks evenly among the others instead of at the end, so reads can overlap with compute
    key_map          checkpoint key -> model name, a dict or a function (same as stream_load)
    skip_prefixes    model entries with these prefixes are left out: not sized, not counted (same as stream_load)
    pinned_held      the sizes of the buffers of a pinned pool shared with earlier models: that memory is in use, so it is
                     not in the free RAM, and only what the pool still has to grow by is kept back (a Coordinator sets this)
    """
    cfg = config.current()
    headroom_vram = cfg.headroom_vram if headroom_vram is None else headroom_vram
    min_free_ram  = cfg.min_free_ram if min_free_ram is None else min_free_ram
    lookahead     = cfg.lookahead if lookahead is None else lookahead
    cdt = parse_dtype(compute_dtype) or torch.bfloat16
    sdt = parse_dtype(storage_dtype)
    ck = checkpoint if isinstance(checkpoint, Checkpoint) else Checkpoint(checkpoint)
    hw = hardware if hardware is not None else detect_hardware()
    found = list(groups) if groups is not None else find_blocks(model)    # its thresholds also come from config
    warnings: List[str] = []
    if not found:
        warnings.append("No repeating blocks found in the model; nothing can be offloaded.")

    # -- sizes from the checkpoint headers
        # -- sizes from the checkpoint headers
    skip = tuple(skip_prefixes)
    names = _model_names(ck, model, key_map)
    fp32 = fp32_of(model)                                # weights that stay float32 whatever the compute dtype
    skipped = {k for k, n in names.items() if skip and n is not None and n.startswith(skip)}
    blocks: List[BlockPlan] = []
    in_block = set()
    for g in found:
        for prefix in g.prefixes:
            if skip and prefix.startswith(skip):
                continue
            keys = [k for k, n in names.items() if n is not None and n.startswith(prefix)]
            if not keys:
                warnings.append(f"No checkpoint tensors found for block '{prefix}'.")
            stored = expanded = 0
            on_gpu = streamed = False                  # converted as it runs, when resident / when streamed
            for k in keys:
                info = ck.info(k)
                kept32 = names.get(k) in fp32                           # runs in float32, and is not stored in another dtype
                kdt, ksdt = (torch.float32, None) if kept32 else (cdt, sdt)
                in_block.add(k)
                stored += stored_nbytes(k, info.shape, info.torch_dtype, info.nbytes, ksdt)
                if not _is_scale_key(k, ck) and not k.endswith(".comfy_quant"):
                    int8 = _is_int8_weight(k, ck)
                    expanded += expanded_nbytes(info.shape, info.torch_dtype, kdt, quantized=int8)
                    waits = stored_dtype(k, info.shape, info.torch_dtype, ksdt)
                    if int8:                           # expanded on the GPU on every run, like fp8
                        streamed = on_gpu = True
                    elif waits is not None and waits.is_floating_point:
                        scaled = scale_key_of(k, ck) is not None or (is_fp8(waits) and not is_fp8(info.torch_dtype))
                        if scaled or waits != kdt:
                            streamed = True
                            on_gpu = on_gpu or not cast_at_load(waits, kdt, ksdt, scaled)
            blocks.append(BlockPlan(prefix, Tier.RAM, stored, expanded, expands_streamed=streamed, expands_on_gpu=on_gpu))

    other = 0
    for k in ck.keys():
        if k in in_block or k in skipped or k.endswith(".comfy_quant") or _is_scale_key(k, ck):
            continue
        info = ck.info(k)
        kdt = torch.float32 if names.get(k) in fp32 else cdt
        other += expanded_nbytes(info.shape, info.torch_dtype, kdt, quantized=_is_int8_weight(k, ck))

    # -- budgets
    activation = parse_bytes(activation_vram)
    if activation is not None:
        margin   = max(int(cfg.activation_margin_fraction * hw.vram_total), int(cfg.activation_margin_min_gb * _GB)) # allocator slack and fragmentation
        headroom = activation + margin
    else:
        headroom = parse_bytes(headroom_vram) or 0
    reserve = parse_bytes(reserve_vram) or 0
    headroom += reserve

    vram_cap = parse_bytes(max_vram)
    vram_budget = (vram_cap if vram_cap is not None else hw.vram_free) - headroom
    vram_budget = max(vram_budget, 0)
    if hw.vram_total == 0 and vram_cap is None:
        warnings.append("No CUDA GPU detected and no max_vram given: nothing can be placed on the GPU.")

    # -- GPU-resident blocks
    # The VRAM kept for streaming depends on which blocks stream (the largest of them, see _reserve), so a plan is checked
    # as a whole: the resident weights, the weights outside the blocks and that reserve have to fit in the budget.
    n = len(blocks)

    def fits(chosen: Set[int]) -> bool:
        resident = [blocks[i] for i in chosen]
        rest = [b for i, b in enumerate(blocks) if i not in chosen]
        return other + sum(b.stored_bytes for b in resident) + sum(_reserve(resident, rest, lookahead)) <= vram_budget

    if resident_blocks is not None:
        chosen = set(range(max(0, min(int(resident_blocks), n))))
    elif fits(set(range(n))):
        chosen = set(range(n))
    else:
        # The largest blocks first (blocks of one size in their order): a big block that stays resident saves the most
        # copying, and streaming only small blocks keeps the room for streaming small. Blocks that do not fit are skipped
        # and smaller ones are tried, so the budget is filled.
        chosen = set()
        for i in sorted(range(n), key=lambda i: -blocks[i].stored_bytes):
            if fits(chosen | {i}):
                chosen.add(i)
    for i, b in enumerate(blocks):
        b.tier = Tier.GPU if i in chosen else Tier.RAM

    resident = [blocks[i] for i in sorted(chosen)]
    rest = [b for i, b in enumerate(blocks) if i not in chosen]          # in the plan's order
    buffer, staging = _reserve(resident, rest, lookahead)
    resident_bytes = sum(b.stored_bytes for b in resident)
    planned = other + resident_bytes + buffer + staging
    # What the fill share is measured against: the VRAM the plan was made for. That is the cap when one was given
    # (preload() plans for the memory a running model will give back, which is not what is free now), else the free VRAM.
    fill_base = vram_cap if vram_cap is not None else hw.vram_free
    if planned > vram_budget:
        warnings.append(
            f"The GPU part of the plan needs {fmt_bytes(planned)} but the VRAM budget is "
            f"{fmt_bytes(vram_budget)}; expect out-of-memory errors or slow spilling into shared memory."
        )
    elif fill_base and planned > cfg.vram_fill_warn_fraction * fill_base:
        what = "the VRAM it may use" if vram_cap is not None else "the free VRAM"
        warnings.append(
            f"The GPU part of the plan fills {100 * planned / fill_base:.0f}% of {what} "
            f"({fmt_bytes(planned)} of {fmt_bytes(fill_base)}), which leaves little room for activations. If the GPU "
            "runs out of memory, Windows silently moves the overflow to shared memory and every step becomes much slower. "
            "Lower resident_blocks, raise headroom_vram, or pass a measured activation_vram."
        )

    # -- RAM vs disk for the rest
    ram_cap = parse_bytes(max_ram)
    if isinstance(min_free_ram, str) and min_free_ram.strip().lower() == "auto":
        ram_reserve  = _auto_ram_reserve(hw, cfg)
    else:
        ram_reserve = parse_bytes(min_free_ram) or 0
   
    # the prefetcher's pinned staging buffers: page-locked RAM that cannot be paged out, only when there is a GPU and the
    # blocks are staged ahead (with look-ahead 0 each block is copied as it runs, and no pinned buffer is made)
    largest    = max((b.stored_bytes for b in rest), default=0)
    pinned     = _pinned_growth(cfg.pinned_buffers, largest, pinned_held) if hw.vram_total and int(lookahead) > 0 else 0
    ram_budget = (ram_cap if ram_cap is not None else hw.ram_available) - ram_reserve - pinned
    ram_budget = max(ram_budget, 0)

    if spread_disk and allow_disk:
        on_disk = _spread_disk_blocks(rest, ram_budget)
        for i, b in enumerate(rest):
            b.tier = Tier.DISK if i in on_disk else Tier.RAM
    else:
        ram_left = ram_budget
        for b in rest:
            if b.stored_bytes <= ram_left:
                b.tier = Tier.RAM
                ram_left -= b.stored_bytes
            elif allow_disk:
                b.tier = Tier.DISK
            else:
                b.tier = Tier.RAM
                warnings.append(f"Block '{b.prefix}' does not fit in the RAM budget and disk is not allowed.")

    n_disk = sum(1 for b in blocks if b.tier == Tier.DISK)
    if n_disk:
        warnings.append(
            f"{n_disk} blocks will be read from disk on every pass; this is slow unless the drive is fast (NVMe)."
        )
        if sdt is not None:
            warnings.append("storage_dtype is not applied to disk blocks: they are read as stored in the file.")
    ram_used = sum(b.stored_bytes for b in blocks if b.tier == Tier.RAM)
    if hw.commit_available is not None and ram_used > cfg.commit_warn_fraction * hw.commit_available:
        warnings.append(
            f"Streamed blocks need {fmt_bytes(ram_used)} but the system will only let programs reserve "
            f"{fmt_bytes(hw.commit_available)} more (RAM plus page file or swap); loading may fail because the system "
            "refuses to reserve that much memory."
        )

    return Plan(
        blocks=blocks,
        compute_dtype=cdt,
        storage_dtype=sdt,
        other_bytes=other,
        stream_buffer_bytes=buffer,
        staging_bytes=staging,
        lookahead=lookahead,
        vram_budget=vram_budget,
        ram_budget=ram_budget,
        headroom_bytes=headroom,
        reserve_bytes=reserve,
        warnings=warnings,
        source="auto",
    )

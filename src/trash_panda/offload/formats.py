"""Storage formats: how a tensor is kept while it waits, and how it is expanded for compute.

Four kinds of stored tensor are understood:

* CAST        an ordinary floating tensor (fp32 / fp16 / bf16 ...). Expanding is a dtype cast.
* FP8_SCALED  float8 data plus a sibling "<key>_scale" tensor (ComfyUI "fp8 scaled" layout):
              value = fp8 * scale.
* FP8_PLAIN   float8 data without a scale (treated as scale 1.0).
* FP8_BLOCK   float8 data plus a sibling "<key>_scale_inv" grid with one scale per 128 x 128 block of the weight (the layout
              of DeepSeek-V3 and Qwen3 fp8 releases): value = fp8 * scale of its block (see expand_fp8_block()).
* INT8_SCALED int8 data plus a sibling "<key>_scale" tensor and a "<module>.comfy_quant" json (ComfyUI "int8_tensorwise"):
              value = int8 * scale (a scalar, or one per row), and with ConvRot the rows were rotated in groups of
              `group_size` values by a Hadamard matrix, which expanding undoes (see QuantInfo and expand_int8()).

Keeping the compact form while a block waits (fp8 is 1 byte, bf16 is 2) is what lets large
models fit; expansion to the compute dtype happens on the compute device, one block at a time.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Sequence, Union

import torch

SCALE_SUFFIX = "__scale"          # name suffix of the buffer that holds a weight's scale

FP8_DTYPES = tuple(
    getattr(torch, name) for name in ("float8_e4m3fn", "float8_e5m2") if hasattr(torch, name)
)
_FP8_MAX = {"float8_e4m3fn": 448.0, "float8_e5m2": 57344.0}

_ALIASES = {
    "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
    "fp16": torch.float16, "float16": torch.float16, "half": torch.float16,
    "fp32": torch.float32, "float32": torch.float32, "float": torch.float32,
}
if hasattr(torch, "float8_e4m3fn"):
    for _name in ("fp8", "fp8_e4m3fn", "float8_e4m3fn"):
        _ALIASES[_name] = torch.float8_e4m3fn
if hasattr(torch, "float8_e5m2"):
    for _name in ("fp8_e5m2", "float8_e5m2"):
        _ALIASES[_name] = torch.float8_e5m2


def parse_dtype(value: Union[None, str, torch.dtype]) -> Optional[torch.dtype]:
    """'bf16' / 'fp16' / 'fp32' / 'fp8' or a torch dtype -> torch dtype. None / 'auto' -> None (keep as stored)."""
    if value is None or isinstance(value, torch.dtype):
        return value
    key = str(value).strip().lower()
    if key in ("", "auto", "none", "keep"):
        return None
    if key not in _ALIASES:
        raise ValueError(f"Unknown dtype {value!r}; use one of {sorted(_ALIASES)} or 'auto'")
    return _ALIASES[key]


def is_fp8(dtype: Optional[torch.dtype]) -> bool:
    return dtype is not None and dtype in FP8_DTYPES


def itemsize(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


class Kind(str, Enum):
    CAST = "cast"
    FP8_SCALED = "fp8_scaled"
    FP8_PLAIN = "fp8_plain"
    FP8_BLOCK = "fp8_block"
    INT8_SCALED = "int8_scaled"


@dataclass(frozen=True)
class QuantInfo:
    """What the loader learns from a weight's `.comfy_quant` json and the expansion needs: `group_size` is the ConvRot group
    (a power of 4 that divides the weight's input width), or 0 when the weight was not rotated."""
    group_size: int = 0


INT8_FORMAT = "int8_tensorwise"


def _check_group_size(group_size: int) -> None:
    n = group_size
    while n >= 4 and n % 4 == 0:
        n //= 4
    if group_size < 4 or n != 1:
        raise ValueError(f"the ConvRot group size must be a power of 4 (4, 16, 64, 256 ...), got {group_size}")


def parse_comfy_quant(tensor: torch.Tensor) -> Dict:
    """The json of a `<module>.comfy_quant` tensor (UTF-8 bytes stored as uint8)."""
    return json.loads(bytes(tensor.flatten().to(torch.uint8).tolist()).decode("utf-8"))


def quant_info(conf: Dict, key: str = "") -> QuantInfo:
    """The QuantInfo of a `.comfy_quant` json, or NotImplementedError for a format that is not read. Options may be given at
    the top level or in a nested "params" object; the top level wins (ComfyUI's rule)."""
    fmt = conf.get("format")
    if fmt != INT8_FORMAT:
        raise NotImplementedError(
            f"'{key}' uses the ComfyUI quantization format {fmt!r}, which this loader does not read. Float, fp8 and "
            f"{INT8_FORMAT} (with or without ConvRot) weights are supported."
        )
    params = conf.get("params") or {}
    if not bool(conf.get("convrot", params.get("convrot", False))):
        return QuantInfo(0)
    group_size = int(conf.get("convrot_groupsize", params.get("convrot_groupsize", 256)))
    _check_group_size(group_size)
    return QuantInfo(group_size)


BLOCK_SIZE = 128                   # the side of a block of the block-wise fp8 format


def is_block_scale(shape: Sequence[int], scale_shape: Sequence[int]) -> bool:
    """True when a scale of shape `scale_shape` is a grid of one scale per 128 x 128 block of a weight of shape `shape`:
    `[ceil(N / 128), ceil(K / 128)]` for an `[N, K]` weight, with more than one value."""
    if len(shape) != 2 or len(scale_shape) != 2:
        return False
    grid = (-(-int(shape[0]) // BLOCK_SIZE), -(-int(shape[1]) // BLOCK_SIZE))
    return tuple(int(s) for s in scale_shape) == grid and grid != (1, 1)


def classify(dtype: torch.dtype, has_scale: bool, quant: Optional[QuantInfo] = None, block: bool = False) -> Kind:
    if quant is not None:
        return Kind.INT8_SCALED
    if is_fp8(dtype):
        if has_scale:
            return Kind.FP8_BLOCK if block else Kind.FP8_SCALED
        return Kind.FP8_PLAIN
    return Kind.CAST


_hadamards: Dict = {}


def hadamard(size: int, device: Union[str, torch.device], dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """The normalized regular Hadamard matrix of ConvRot: the 4 x 4 matrix [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
    multiplied with itself (Kronecker) up to `size`, divided by sqrt(size). It is symmetric and orthogonal, so rotating
    twice gives the input back: the matrix that rotated the weights offline also un-rotates them."""
    key = (size, str(device), dtype)
    if key not in _hadamards:
        _check_group_size(size)
        h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=dtype, device=device)
        h = h4
        while h.shape[0] < size:
            h = torch.kron(h, h4)
        _hadamards[key] = h / size ** 0.5
    return _hadamards[key]


_INT8_CHUNK_BYTES = 256 << 20       # the fp32 temporary of expand_int8() is at most about this many bytes


def expand_int8(
    raw: torch.Tensor,
    scale: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
    device: Union[str, torch.device],
    quant: QuantInfo,
    chunk_bytes: int = _INT8_CHUNK_BYTES,
) -> torch.Tensor:
    """Expand an int8 weight `[N, K]` to `compute_dtype` on `device`: multiply by the per-row (or scalar) scale, then undo
    the ConvRot rotation, in float32 and `chunk_bytes` of rows at a time so that the temporary stays small.
    The int8 tensor is moved first, so a quarter of the bytes of an fp32 weight cross the PCIe bus."""
    raw = raw.to(device, non_blocking=True)
    if scale is None:
        raise ValueError("an int8 weight needs its scale tensor")
    scale = scale.to(device).float()
    n, k = raw.shape
    group = quant.group_size
    if group and k % group:
        raise ValueError(f"the input width {k} of an int8 weight is not a multiple of its ConvRot group size {group}")
    if scale.numel() not in (1, n):
        raise ValueError(f"an int8 weight with {n} rows has a scale of {scale.numel()} values (expected 1 or {n})")
    scale = scale.reshape(-1, 1)
    h = hadamard(group, raw.device) if group else None
    out = torch.empty((n, k), dtype=compute_dtype, device=raw.device)
    rows = max(1, chunk_bytes // (k * 4))
    for a in range(0, n, rows):
        w = raw[a:a + rows].float() * (scale if scale.shape[0] == 1 else scale[a:a + rows])
        if h is not None:
            w = (w.reshape(w.shape[0], k // group, group) @ h).reshape(w.shape[0], k)
        out[a:a + rows] = w.to(compute_dtype)
    return out


_BLOCK_CHUNK_BYTES = 256 << 20     # the fp32 temporaries of expand_fp8_block() are at most about this many bytes


def expand_fp8_block(
    raw: torch.Tensor,
    scale: torch.Tensor,
    compute_dtype: torch.dtype,
    device: Union[str, torch.device],
    chunk_bytes: int = _BLOCK_CHUNK_BYTES,
) -> torch.Tensor:
    """Expand an fp8 weight `[N, K]` with one scale per 128 x 128 block (`scale` is `[ceil(N / 128), ceil(K / 128)]`) to
    `compute_dtype` on `device`: each value is multiplied by the scale of its block, in float32 and a band of whole block
    rows at a time so that the temporaries stay small. A last block that is cut short by the edge of the weight takes the
    scale of its grid cell. The fp8 tensor is moved first, so half the bytes of a bf16 weight cross the PCIe bus."""
    raw = raw.to(device, non_blocking=True)
    n, k = raw.shape
    grid = (-(-n // BLOCK_SIZE), -(-k // BLOCK_SIZE))
    if tuple(scale.shape) != grid:
        raise ValueError(f"an fp8 weight of shape {(n, k)} has a block scale of shape {tuple(scale.shape)} "
                         f"(expected {grid}, one per {BLOCK_SIZE} x {BLOCK_SIZE} block)")
    scale = scale.to(device).float()
    out = torch.empty((n, k), dtype=compute_dtype, device=raw.device)
    rows = max(BLOCK_SIZE, chunk_bytes // (k * 4 * 3) // BLOCK_SIZE * BLOCK_SIZE)      # float32 band, its scales, the product
    for a in range(0, n, rows):
        b = min(a + rows, n)
        band = scale[a // BLOCK_SIZE:-(-b // BLOCK_SIZE)]
        full = band.repeat_interleave(BLOCK_SIZE, dim=0)[: b - a].repeat_interleave(BLOCK_SIZE, dim=1)[:, :k]
        out[a:b] = (raw[a:b].float() * full).to(compute_dtype)
    return out


_fused_fns: Dict = {}              # compute dtype -> the compiled one-kernel expansion, or None when it cannot be had here
_fused_seen: set = set()           # (dtype, weight shape, scale shape) that were called already, so compiled
_fused_warned = False


def _scaled(raw: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """raw times scale in float32, rounded to `dtype`: the three steps of expand() as one function, for torch.compile to fuse."""
    return (raw.to(torch.float32) * scale.to(torch.float32)).to(dtype)


def _fused_function(dtype: torch.dtype):
    """The compiled one-kernel expansion to `dtype`, or None when this machine cannot compile it (no CUDA, no Triton, no C compiler)."""
    if dtype not in _fused_fns:
        fn = None
        if torch.cuda.is_available() and importlib.util.find_spec("triton") is not None \
                and (shutil.which("cc") or shutil.which("gcc")):
            try:
                from torch import _dynamo

                # one compile for every distinct weight shape; the default limit of 8 would stop at the eighth
                _dynamo.config.cache_size_limit = max(_dynamo.config.cache_size_limit, 64)
                fn = torch.compile(lambda raw, scale: _scaled(raw, scale, dtype), dynamic=False)
            except Exception:                                  # noqa: BLE001  any trouble with the compiler: do without it
                fn = None
        _fused_fns[dtype] = fn
    return _fused_fns[dtype]


def expand_fp8_fused(raw: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`raw` (fp8, on the GPU) times `scale`, as `dtype`.

    It is one kernel made by torch.compile when that can be done: the values are exactly those of the plain expansion, and
    each weight is read once (1 byte) and written once (2 bytes) instead of passing through float32 several times, which
    is about 6 times less memory traffic. When it cannot be compiled, one warning is given and the weights are converted
    straight to `dtype` and multiplied in place: two passes, still about twice as fast as the plain way, with the product
    rounded to `dtype` (a relative difference of under 1%, the rounding of `dtype` itself)."""
    global _fused_warned
    fn = _fused_function(dtype)
    problem = "this machine cannot compile it (it needs CUDA, Triton and a C compiler)"
    if fn is not None:
        try:
            key = (dtype, tuple(raw.shape), tuple(scale.shape))
            if key in _fused_seen:
                return fn(raw, scale)
            with warnings.catch_warnings():                    # the first call of a shape compiles; Triton warns there about a default it will change
                warnings.filterwarnings("ignore", message=".*TRITON_DEFAULT_FP_FUSION.*")
                out = fn(raw, scale)
            _fused_seen.add(key)
            return out
        except Exception as err:                               # noqa: BLE001  a compile that fails when it is first used
            _fused_fns[dtype] = None
            problem = f"compiling it failed ({type(err).__name__}: {str(err).splitlines()[0][:120] if str(err) else ''})"
    if not _fused_warned:
        _fused_warned = True
        warnings.warn(f"trash-panda: fused_expand is on, but {problem}; fp8 weights are expanded in two passes instead.",
                      stacklevel=2)
    out = raw.to(dtype)
    return out.mul_(scale.to(device=out.device, dtype=dtype))


def expand(
    raw: torch.Tensor,
    scale: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
    device: Union[str, torch.device],
    quant: Optional[QuantInfo] = None,
    fused: bool = False,
) -> torch.Tensor:
    """Expand a stored tensor to `compute_dtype` on `device`. `quant` is given for an int8 weight (see expand_int8()). A scaled fp8 weight whose scale is a grid of blocks is
    expanded by expand_fp8_block(); `fused` does not apply to it.

    The compact tensor is moved first and converted there, so fewer bytes cross the PCIe bus
    and the conversion runs on the (fast) compute device. `fused` expands a scaled fp8 weight on a GPU in one kernel
    (see expand_fp8_fused()); it changes nothing for other weights or on the CPU."""
    if quant is not None:
        return expand_int8(raw, scale, compute_dtype, device, quant)
    if scale is not None and is_fp8(raw.dtype) and is_block_scale(raw.shape, scale.shape):
        return expand_fp8_block(raw, scale, compute_dtype, device)
    raw = raw.to(device, non_blocking=True)
    if not raw.is_floating_point():
        return raw
    if scale is not None:
        if fused and raw.is_cuda and is_fp8(raw.dtype):
            return expand_fp8_fused(raw, scale.to(device), compute_dtype)
        return (raw.to(torch.float32) * scale.to(device).to(torch.float32)).to(compute_dtype)
    return raw.to(compute_dtype)


def quantize_fp8(w: torch.Tensor, dtype: Optional[torch.dtype] = None):
    """Per-tensor fp8 quantization. Returns (q, scale) with value ~= q * scale. Lossy."""
    dtype = dtype or torch.float8_e4m3fn
    fmax = _FP8_MAX[str(dtype).replace("torch.", "")]
    w32 = w.to(torch.float32)
    scale = (w32.abs().max() / fmax).clamp(min=1e-12)
    q = (w32 / scale).clamp(-fmax, fmax).to(dtype)
    return q, scale


def should_quantize(key: str, shape: Sequence[int], min_numel: int = 4096) -> bool:
    """Only large 2-D weights are quantized; norms, biases and small tensors stay as they are."""
    return key.endswith(".weight") and len(shape) == 2 and _numel(shape) >= min_numel


def stored_nbytes(
    key: str,
    shape: Sequence[int],
    dtype: Optional[torch.dtype],
    raw_nbytes: int,
    storage_dtype: Optional[torch.dtype],
) -> int:
    """Bytes a tensor will occupy while waiting, given the requested storage dtype (None = as stored)."""
    if dtype is None or not dtype.is_floating_point or is_fp8(dtype) or storage_dtype is None:
        return raw_nbytes
    n = _numel(shape)
    if is_fp8(storage_dtype):
        return n + 4 if should_quantize(key, shape) else raw_nbytes
    return n * itemsize(storage_dtype)


def stored_dtype(key: str, shape: Sequence[int], dtype: Optional[torch.dtype],
                 storage_dtype: Optional[torch.dtype]) -> Optional[torch.dtype]:
    """The dtype a tensor waits in, given the requested storage dtype (None = as stored); the same rule as stored_nbytes()."""
    if dtype is None or not dtype.is_floating_point or is_fp8(dtype) or storage_dtype is None:
        return dtype
    if is_fp8(storage_dtype):
        return storage_dtype if should_quantize(key, shape) else dtype
    return storage_dtype


def cast_at_load(dtype: Optional[torch.dtype], compute_dtype: torch.dtype, storage_dtype: Optional[torch.dtype],
                 has_scale: bool) -> bool:
    """True when a tensor of a resident block is converted to `compute_dtype` once, as it is loaded, instead of each time
    its block runs: a float that is not fp8 and has no scale, whose dtype is not the compute dtype but takes as many bytes
    per value (fp16 and bf16), when no storage dtype was asked for. Its stored form would save no memory, and converting it
    on every run costs time and a second copy of the block on the GPU while it runs."""
    return (storage_dtype is None and dtype is not None and dtype.is_floating_point and not is_fp8(dtype)
            and not has_scale and dtype != compute_dtype and itemsize(dtype) == itemsize(compute_dtype))


def fp32_of(model) -> frozenset:
    """The names of the weights that stay float32 whatever the compute dtype (`_keep_in_fp32_modules` of transformers; see
    common/meta.py, fp32_names()). prepare_model() leaves them on the model, and stream_load(), plan() and install_offload()
    read them here, so no caller has to pass them on. Empty for a model that has none."""
    return getattr(model, "_trash_panda_fp32", frozenset())


def expanded_nbytes(shape: Sequence[int], dtype: Optional[torch.dtype], compute_dtype: torch.dtype,
                    quantized: bool = False) -> int:
    """Bytes a tensor occupies once expanded to the compute dtype. `quantized` is True for an int8 weight, which expands to
    the compute dtype although its stored dtype is an integer."""
    n = _numel(shape)
    if quantized:
        return n * itemsize(compute_dtype)
    if dtype is None:
        return n * 4
    if dtype.is_floating_point:
        return n * itemsize(compute_dtype)
    return n * itemsize(dtype)

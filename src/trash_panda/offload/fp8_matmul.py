"""Multiplying by an fp8 weight without expanding it.

While a block runs, the hooks normally expand each of its stored weights to the compute dtype (a copy that is written to GPU
memory and then read by the multiplication). When one token is decoded, that copy costs about as much memory traffic as the
whole multiplication. With `fused_matmul`, the weight of an `nn.Linear` that is stored as scaled fp8 stays fp8, and the
layer's forward is replaced for the time the block runs by one that reads the fp8 weight, converts it in registers and
multiplies it by the input in a single Triton kernel (fp8_kernel.py): 1 byte of memory traffic per weight instead of about 5.

* Only a layer that gets a few rows of input (one token of each of up to 16 sequences being decoded) uses the kernel: one
  row by a kernel for a vector, 2 to 16 rows (bfloat16 or float16 input) by a kernel that multiplies them with the tensor cores and
  reads the weight once.
  Anything else (a prompt, more sequences) expands the weight, as before, and multiplies with F.linear.
* Only `nn.Linear` itself, with a float8_e4m3fn weight and one scale for the whole weight, is handled. Other weights go the
  usual way.
* The kernel needs CUDA, Triton and a C compiler. Where it cannot be had, or when it fails the first time it is used, one
  warning is given and everything goes the usual way.
"""

from __future__ import annotations

import importlib.util
import shutil
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .formats import expand

_ROWS_DTYPES = (torch.bfloat16, torch.float16)
MAX_ROWS = 16                                   # the most rows of input the kernel takes at once (sequences decoded together)
_state = {"usable": None, "warned": False, "launched": False, "launched_rows": False}      # usable: None = not asked yet
_kernel = None                                  # the gemv function of fp8_kernel, once it has been imported
_kernel_rows = None                             # likewise gemm_rows


def available() -> bool:
    """True when this machine can run the kernel: a CUDA GPU, Triton and a C compiler (Triton builds a launcher with it)."""
    if _state["usable"] is None:
        _state["usable"] = bool(torch.cuda.is_available() and importlib.util.find_spec("triton") is not None
                                and (shutil.which("cc") or shutil.which("gcc")))
    return bool(_state["usable"])


def _gemv():
    global _kernel
    if _kernel is None:
        from .fp8_kernel import gemv
        _kernel = gemv
    return _kernel


def _rows():
    global _kernel_rows
    if _kernel_rows is None:
        from .fp8_kernel import gemm_rows
        _kernel_rows = gemm_rows
    return _kernel_rows


def _launch(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Run the kernel on `x` ([K] for one row, [M, K] for several). The first launch of each kernel compiles it, and Triton warns
    there about a default that it will change: not said here."""
    run = _gemv() if x.dim() == 1 else _rows()
    key = "launched" if x.dim() == 1 else "launched_rows"
    if _state[key]:
        return run(x, weight, scale, dtype)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*TRITON_DEFAULT_FP_FUSION.*")
        y = run(x, weight, scale, dtype)
    _state[key] = True
    return y


def _give_up(reason: str) -> None:
    """The kernel cannot be used in this process: say so once, and never try it again."""
    _state["usable"] = False
    if not _state["warned"]:
        _state["warned"] = True
        warnings.warn(f"trash-panda: fused_matmul is on, but the fp8 kernel could not be used ({reason}); "
                      "fp8 weights are expanded before they are multiplied, which is slower.", stacklevel=3)


def wants(owner: nn.Module, leaf: str, is_param: bool, raw: torch.Tensor, scale: Optional[torch.Tensor], quant) -> bool:
    """Whether the weight `leaf` of `owner` can be multiplied straight from `raw` and `scale`."""
    return bool(
        is_param and leaf == "weight" and type(owner) is nn.Linear and quant is None and scale is not None
        and raw.dtype == getattr(torch, "float8_e4m3fn", None) and raw.dim() == 2 and scale.numel() == 1 and available()
    )


def patch(owner: nn.Linear, weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, fused_expand: bool) -> None:
    """Replace the forward of `owner` by one that multiplies by `weight` (fp8, contiguous, on the GPU) times `scale`, in
    `dtype`. `unpatch()` puts the layer's own forward back."""
    scale = scale.to(device=weight.device, dtype=torch.float32).reshape(1)

    def forward(x: torch.Tensor) -> torch.Tensor:
        rows = x.numel() // x.shape[-1] if x.shape[-1] else 0
        takes = rows == 1 or (1 < rows <= MAX_ROWS and dtype in _ROWS_DTYPES)       # the kernel for rows is for 16-bit input
        if takes and x.dtype == dtype and _state["usable"]:
            try:
                y = _launch(x.reshape(-1) if rows == 1 else x.reshape(rows, -1), weight, scale, dtype)
                y = y.reshape(*x.shape[:-1], weight.shape[0])
            except Exception as err:                        # noqa: BLE001  the kernel could not be built or started
                _give_up(f"{type(err).__name__}: {str(err).splitlines()[0][:100] if str(err) else ''}")
            else:
                return y if owner.bias is None else y + owner.bias
        return F.linear(x, expand(weight, scale, dtype, weight.device, None, fused_expand), owner.bias)

    forward._trash_panda_fp8 = True
    owner.forward = forward


def unpatch(owner: nn.Module) -> None:
    """Take away the forward that patch() put on `owner` (nothing happens if there is none)."""
    if getattr(owner.__dict__.get("forward"), "_trash_panda_fp8", False):
        del owner.forward

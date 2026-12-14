"""The Triton kernel that multiplies a vector by an fp8 weight without making a copy of the weight in the compute dtype.

It is a separate module because `import triton` is slow and needs a GPU build of PyTorch: fp8_matmul imports this module only when
it is first needed. See fp8_matmul for when the kernel is used."""

import torch
import triton
import triton.language as tl

# One setting for every weight shape, taken from the best that an autotuner found on the weights of Qwen3-8B (an RTX 5070 Ti):
# the other settings that it picked for single shapes were within a few percent of this one, and fixing it means that nothing is
# tuned (and compiled many times) while the first reply is waiting.
BLOCK_N, BLOCK_K, NUM_WARPS, NUM_STAGES = 8, 512, 4, 3


@triton.jit
def _gemv_fp8(x_ptr, w_ptr, scale_ptr, y_ptr, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """y[n] = scale * sum_k x[k] * w[n, k], for BLOCK_N rows of w per program. w is read as fp8 and converted in registers."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        kmask = ks < K
        x = tl.load(x_ptr + ks, mask=kmask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + rows[:, None] * K + ks[None, :], mask=row_mask[:, None] & kmask[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    s = tl.load(scale_ptr)
    tl.store(y_ptr + rows, (acc * s).to(y_ptr.dtype.element_ty), mask=row_mask)


def gemv(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`x` (K values) times `w` ([N, K], torch.float8_e4m3fn) times `scale` (one float32 value), as N values of `dtype`.
    The sum is made in float32. All three tensors are on the GPU, and `x` and `w` are contiguous."""
    n, k = w.shape
    y = torch.empty(n, device=x.device, dtype=dtype)
    _gemv_fp8[(triton.cdiv(n, BLOCK_N),)](x, w, scale, y, n, k, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
                                         num_warps=NUM_WARPS, num_stages=NUM_STAGES)
    return y

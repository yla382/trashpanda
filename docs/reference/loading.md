# Loading

Reading a checkpoint into a meta-device model, straight into the right tiers.

::: trash_panda.offload.loader.stream_load
    options:
      show_docstring_description: false

Fills a meta-device model from a checkpoint. Pass a `plan`, or give the prefixes directly. Returns a
[`LoadReport`](#loadreport) and remembers the settings on the model for `install_offload()`.

| Parameter | Default | Meaning |
|---|---|---|
| `model` | | the model on the meta device |
| `path` | | a file, a folder of shards, or an index json |
| `plan` | `None` | a `Plan` from `plan()` or `Plan.manual()` |
| `offload_prefixes` | `()` | tensors with these prefixes wait in RAM, in compact form |
| `resident_prefixes` | `()` | ... wait on the compute device, in compact form (wins over the above) |
| `disk_prefixes` | `()` | ... are read from the file when needed (wins over both) |
| `skip_prefixes` | `()` | entries that are neither loaded nor required |
| `defer_prefixes` | `()` | resident blocks left on the meta device, to be loaded later |
| `ram_in_memory` | `None` | read the RAM tier into memory instead of mapping it (default: the setting) |
| `ram_in_memory_prefixes` | `None` | read only the RAM-tier blocks with these prefixes into memory |
| `pin_ram` | `None` | keep the RAM tier in page-locked (pinned) memory, so it copies to the GPU at the speed of the bus (default: the setting). Every streamed tensor is read while loading. It needs a CUDA device and does nothing without one; memory that cannot be pinned stays as it is, with a warning |
| `compute_dtype` | `"bf16"` | the dtype everything else is expanded to |
| `storage_dtype` | `"auto"` | the dtype the weights wait in |
| `device` | `None` | the compute device (default: CUDA if available, else CPU) |
| `key_map` | `None` | checkpoint name to model name |

```python
p = plan(model, "model.safetensors")
print(stream_load(model, "model.safetensors", plan=p))
```

## LoadReport

What `stream_load()` returns; `print(report)` shows a summary. Fields: `counts` and `nbytes` (per placement: `"normal"`,
`"gpu_raw"`, `"ram"`, `"disk"`), `kinds` (tensors per `Kind`), `unexpected` (checkpoint keys that are not in the model),
`skipped`, `aux_keys` and `warnings`.

## Checkpoint

`Checkpoint(path)` reads the headers of a (possibly sharded) safetensors checkpoint; tensors are read on demand. Use it
as a context manager (`with Checkpoint(path) as ck:`) to keep the files open while reading many tensors.

| Method | Returns |
|---|---|
| `keys()` | the tensor names, as a list |
| `info(key)` | the [`TensorInfo`](#tensorinfo) of a tensor |
| `keys_with_prefix(prefix)` | the names that start with `prefix` |
| `total_bytes()` | the size of all tensors in bytes |
| `get_tensor(key)` | a tensor (memory-mapped inside `with`) |
| `read_tensor(key)` | a tensor read into memory of its own, with one sequential read |
| `read_into(key, out)` | `None`; reads a tensor's bytes into a contiguous uint8 CPU tensor |
| `read(keys)` | a dict of tensors, opening each file once |

`key in ck` and `len(ck)` work too.

## TensorInfo

The header entry of one tensor (immutable): `key`, `dtype` (a safetensors string such as `"BF16"`), `shape`, `file`,
`start` and `end` (byte offsets), and the properties `numel`, `nbytes` and `torch_dtype`.

## Kind

How a tensor is stored. An enum (and a `str`): `Kind.CAST` (`"cast"`, an ordinary float dtype), `Kind.FP8_SCALED`
(`"fp8_scaled"`, fp8 with a scale tensor), `Kind.FP8_PLAIN` (`"fp8_plain"`, fp8 without a scale), `Kind.FP8_BLOCK` (`"fp8_block"`, fp8 with
a grid of one scale per 128 x 128 block) and `Kind.INT8_SCALED` (`"int8_scaled"`, an int8 weight with a row scale and a
`comfy_quant` json). `classify(dtype, has_scale, quant=None, block=False)` gives the kind; `quant` is the weight's `QuantInfo`,
which makes it `INT8_SCALED`, and `block=True` makes a scaled fp8 weight `FP8_BLOCK`. `is_block_scale(shape, scale_shape)` says
whether a scale is such a grid: `[ceil(N / 128), ceil(K / 128)]` for an `[N, K]` weight, with more than one value.

## QuantInfo

What the loader learns from a weight's `comfy_quant` json and the expansion needs (immutable): `group_size`, the ConvRot group
(a power of 4 that divides the weight's input width), or `0` when the weight was not rotated.

## parse_comfy_quant

`parse_comfy_quant(tensor) -> dict`

The json of a `<module>.comfy_quant` tensor: UTF-8 bytes stored as uint8.

## quant_info

`quant_info(conf, key="") -> QuantInfo`

The `QuantInfo` of a `comfy_quant` json, for example `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`.
The options may be at the top level or in a nested `params` object, and the top level wins. A format other than
`int8_tensorwise` raises a `NotImplementedError` that names it. The group size must be a power of 4 (4, 16, 64, 256 ...).

## parse_dtype

`parse_dtype(value) -> Optional[torch.dtype]`

Turns `"bf16"`, `"fp16"`, `"fp32"`, `"fp8"` or a torch dtype into a torch dtype. `None` and `"auto"` give `None` (keep as
stored). An unknown name raises a `ValueError`.

## expand

`expand(raw, scale, compute_dtype, device, quant=None) -> torch.Tensor`

Expands a stored tensor to `compute_dtype` on `device`. The compact tensor is moved first and converted there, so fewer
bytes cross the PCIe bus. `scale` is the tensor's fp8 scale, or `None`. With `quant` (a `QuantInfo`) the tensor is an int8
weight and `expand_int8()` does the work. A scaled fp8 weight whose scale is a block grid (see `is_block_scale()`) is expanded
by `expand_fp8_block()`; `fused` does not apply to it.

## expand_fp8_block

`expand_fp8_block(raw, scale, compute_dtype, device, chunk_bytes=268435456) -> torch.Tensor`

Expands an fp8 weight `[N, K]` whose `scale` is `[ceil(N / 128), ceil(K / 128)]`: each value is multiplied by the scale of its
128 x 128 block (the value is `fp8 * scale`, as in the files that name the tensor `weight_scale_inv`). A last block that the
edge of the weight cuts short takes the scale of its grid cell. It works in float32 and a band of whole block rows at a time,
so the temporaries stay small. A grid of another shape raises a `ValueError`.

## expand_int8

`expand_int8(raw, scale, compute_dtype, device, quant, chunk_bytes=268435456) -> torch.Tensor`

Expands an int8 weight `[N, K]`: multiplies by the scale (one per row, or a single value) and, when `quant.group_size` is not 0,
undoes the ConvRot rotation by multiplying each group of `group_size` input values with the Hadamard matrix. It works in
float32 and `chunk_bytes` of rows at a time, so the temporary stays small. A missing scale, a scale of another size, or an
input width that the group size does not divide raises a `ValueError`.

## hadamard

`hadamard(size, device, dtype=torch.float32) -> torch.Tensor`

The normalized regular Hadamard matrix of ConvRot: the 4 x 4 matrix `[[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`
multiplied with itself (Kronecker) up to `size` and divided by `sqrt(size)`. `size` must be a power of 4. The matrix is symmetric
and orthogonal, so the one that rotated the weights also un-rotates them. The result is cached.

## quantize_fp8

`quantize_fp8(w, dtype=None) -> (q, scale)`

Per-tensor fp8 quantization (default `torch.float8_e4m3fn`), with `w` approximately `q * scale`. Lossy.

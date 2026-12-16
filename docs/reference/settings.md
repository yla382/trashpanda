# Settings

The tuning settings live in one place, `trash_panda.offload.config`. Each one can be set with an environment variable,
`TRASH_PANDA_` followed by the name in capitals, for example `TRASH_PANDA_LOOKAHEAD=0`.

**Precedence:** an argument passed to a function, then the environment, then the default below. The environment is read
when a function runs, not when the library is imported. A boolean takes `1`/`0`, `true`/`false`, `yes`/`no` or
`on`/`off`; an invalid value raises a `ValueError` that names the variable.

In PowerShell a variable lasts for that window only:

```powershell
$env:TRASH_PANDA_PROFILE = "1"
Remove-Item Env:TRASH_PANDA_PROFILE
```

In bash, use `export TRASH_PANDA_PROFILE=1` and `unset TRASH_PANDA_PROFILE`.

Two options are arguments of `stage()`, not settings: `overlap=True`, and `order=` with `order_file_destination=`.

## Prefetching

| Setting | Default | Meaning |
|---|---|---|
| `lookahead` | `0` | blocks ahead whose weights are copied while one computes (`0` turns prefetching off: each streamed block is copied as it runs) |
| `pinned_buffers` | `2` | page-locked host buffers that blocks are copied through |
| `blocks_in_flight` | `2` | the GPU may run at most this many blocks behind the copies |
| `adaptive_lookahead` | `false` | try a deeper look-ahead after the first passes, and keep it only if the passes get faster |
| `lookahead_max` | `4` | the deepest look-ahead the adaptive setting tries (the pinned buffers grow to match) |

## VRAM

| Setting | Default | Meaning |
|---|---|---|
| `headroom_vram` | `"1.0GB"` | VRAM kept free for activations when none was measured |
| `stream_buffer_factor` | `1.3` | working area for a block converted to the compute dtype as it runs, as a multiple of its expanded size |
| `expandable_segments` | `true` | let PyTorch's CUDA allocator grow its segments (only when `PYTORCH_CUDA_ALLOC_CONF` is not set, and not on Windows) |
| `activation_margin_fraction` | `0.05` | margin added to a measured activation size: this share of the VRAM ... |
| `activation_margin_min_gb` | `0.5` | ... but at least this many GiB |
| `vram_fill_warn_fraction` | `0.9` | warn when the planned GPU use is above this share of the VRAM the plan was made for |
| `fused_expand` | `false` | expand stored fp8 weights to the compute dtype in one GPU kernel (`torch.compile`), with the same values as the plain expansion and about 6 times less memory traffic. Needs CUDA, Triton and a C compiler; without them a two-pass expansion is used, with one warning. See [storage dtype](../guides/storage-dtype.md) |
| `fused_matmul` | `false` | multiply by the fp8 weight of an `nn.Linear` straight from fp8, in one Triton kernel, when one token (or one token of each of up to 16 sequences) is decoded: no copy of the weight in the compute dtype is made, so about 1 byte of memory traffic per weight instead of 5. Needs CUDA, Triton and a C compiler; without them the weight is expanded first. `trash-panda chat` turns it on with fp8 |

## RAM

| Setting | Default | Meaning |
|---|---|---|
| `ram_in_memory` | `false` | read the tensors of streamed blocks into memory of their own while loading, not mapped from the file |
| `ram_read_threads` | `1` | threads that do that reading |
| `pin_ram` | `false` | keep the tensors of streamed blocks in page-locked (pinned) memory. They are read while loading, and then copy to the GPU about 2.5 times faster than from ordinary memory (measured on PCIe 5). Pinned memory cannot be swapped out. `trash-panda chat` turns it on |
| `min_free_ram` | `"auto"` | RAM kept free for the system: `"auto"` or a size such as `"2GB"` |
| `ram_reserve_fraction` | `0.08` | `"auto"` keeps this share of the machine's RAM free ... |
| `ram_reserve_min_gb` | `1.0` | ... but at least this many GiB |
| `ram_reserve_max_gb` | `4.0` | ... and at most this many |
| `ram_reserve_unknown_gb` | `2.0` | the reserve when the machine's RAM cannot be read |
| `commit_warn_fraction` | `0.9` | warn when streamed blocks need more than this share of the commit limit |

## Finding the blocks of a model

| Setting | Default | Meaning |
|---|---|---|
| `find_blocks_min_fraction` | `0.01` | a group of repeated blocks must hold at least this share of the model's bytes |
| `find_blocks_min_blocks` | `2` | ... and have at least this many blocks |

## Diagnostics

| Setting | Default | Meaning |
|---|---|---|
| `faulthandler` | `true` | turn Python's faulthandler on when a model loads (below) |
| `profile` | `false` | print where the prefetching spent its time |
| `trace` | `false` | record the run in a trace file in the trace folder (below) |

`faulthandler` is on by default and prints nothing unless the process crashes in native code (an access violation, a
segmentation fault). It then prints the kind of crash and the Python stack of every thread, which shows where the process
was. It is turned on when the first model loads (`stream_load()`, so also `stage()`, `preload()` and a `Coordinator`), and
it is left alone if it is on already (your own `faulthandler.enable()`, `python -X faulthandler`, `PYTHONFAULTHANDLER=1`)
or if stderr has no file descriptor to write to, as in a notebook. `TRASH_PANDA_FAULTHANDLER=0` turns it off. A process
that the system ends, for example when memory runs out, prints nothing, because no code runs in it then; when a run ends
with no Python error and no faulthandler output, that is the likely cause.

In code, `trash_panda.offload.config.DEFAULTS` holds the shipped values and `config.current()` returns them with the
environment applied.

## Trace files

`trace` switches recording on: `TRASH_PANDA_TRACE=1`. Where the files go is set by two more variables, which are read by
`trash_panda.paths` and are not in `config`:

| Variable | Default | Meaning |
|---|---|---|
| `TRASH_PANDA_TRACE_DIR` | `<cache folder>/traces` | the folder the trace files are written to, and the one `trash-panda trace` reads |
| `TRASH_PANDA_HOME` | `~/.cache/trash_panda` | the cache folder |

A blank value is the same as none. A file is named by the time the recording began, for example `20261114-143310-869.json`.
How to record and read one is on the [command line guide](../guides/command-line.md#trash-panda-trace).

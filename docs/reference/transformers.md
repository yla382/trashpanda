# Transformers models

Run a `transformers` model with its weights streamed through the GPU. This is not exported from the top level: import it with
`from trash_panda.transformers import TrashPandaModel`. It needs `transformers`, which is not a dependency of trash-panda and is
not imported until a model is built. A walk-through is in [running a transformers model](../guides/transformers.md).

## from_pretrained

::: trash_panda.transformers.model.TrashPandaModel.from_pretrained
    options:
      show_docstring_description: false

Builds the model in `source`, loads it and installs the hooks. Returns an instance of `model_class`, with a `trash_panda`
attribute (see [below](#the-model-after-loading)). It calls [`prepare()`](#prepare) and then [`load()`](#load).

| Parameter | Default | Meaning |
|---|---|---|
| `model_class` | `None` | a model class of `transformers` (`LlamaForCausalLM`) or an auto class (`AutoModelForCausalLM`). It can be left out, and the source given alone (`from_pretrained("owner/name")`, or `source=`): the class is then the first of `architectures` in `config.json`, looked up in `transformers`. A class that is given is used as it is. `ValueError` when the config names no class or one `transformers` does not have; `TypeError` when the source is missing or the first argument is not a class and a second is given |
| `source` | | a folder on disk, or a Hugging Face Hub repo id (`"owner/name"`). A folder that exists is used as a folder |
| `variant` | `None` | `"fp16"` and so on, for the weights that are fetched and read |
| `compute_dtype` | `"bf16"` | the dtype the blocks are expanded to and run in |
| `device` | `None` | where the blocks run. `None` is CUDA if there is one, else the CPU |
| `key_map` | `None` | checkpoint key to model name, a dict or a function. It is used first, before the rules of the library |
| `order` | `None` | names of the blocks that run first, as for [`install_offload()`](handles.md#trash_panda.offload.hooks.install_offload) |
| `order_file_destination` | `None` | the folder of the order file (default: next to the weights) |
| `max_context` | `None` | the longest sequence (prompt and new tokens) that `generate()` will run. The size of its KV cache is worked out from the config and added to `reserve_vram`, and `model.generate()` raises a `ValueError` for a longer call. `None` keeps nothing for a cache and does not check `generate()`. A sliding-window layer is sized at its window, or at the prompt when that is longer (see `max_prompt`). Raises `NotImplementedError` for a model whose cache is not sized (linear attention, compressed keys, layers with different shapes) |
| `max_batch` | `1` | the most sequences (beams and returned sequences count) that `generate()` will run, for the room kept with `max_context` |
| `max_prompt` | `None` | the longest prompt (tokens of one sequence) that `generate()` will be given, from 1 to `max_context`; it needs `max_context`. A sliding-window layer keeps the storage of the whole prompt until it sees the next token, so without a bound the room kept for such a layer is as large as for a full-attention layer. With it, the room is the window or the prompt, whichever is larger, and `model.generate()` raises a `ValueError` for a longer prompt. `ValueError` when it is given without `max_context` or is above it. It changes nothing for a model without sliding layers |
| `pin_ram` | `None` | keep the streamed blocks in page-locked (pinned) memory, so they copy to the GPU about 2.5 times faster (see [`stream_load()`](loading.md)). `None` uses the `pin_ram` setting, which is off |
| `fused_expand` | `None` | expand scaled fp8 weights (`storage_dtype="fp8"`) in one GPU kernel, with the same values. `None` uses the `fused_expand` setting, which is off. See [storage dtype](../guides/storage-dtype.md) |
| `fused_matmul` | `None` | multiply by the fp8 weight of an `nn.Linear` straight from fp8 when one token (or one token of each of up to 16 sequences) is decoded. `None` uses the `fused_matmul` setting, which is off |
| `hub` | `None` | `None` decides from `source`; `True` means a repo id even if a folder of that name exists; `False` means a folder only |
| `revision`, `token`, `cache_dir`, `local_files_only` | | for the Hub, as for the [diffusers pipeline](diffusers.md) |
| `**plan_options` | | the arguments of [`plan()`](planning.md#trash_panda.offload.planner.plan): `max_vram`, `max_ram`, `resident_blocks`, `lookahead`, ... |

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B", max_vram="10GB")
```

## prepare

::: trash_panda.transformers.model.TrashPandaModel.prepare
    options:
      show_docstring_description: false

Everything that needs no weights. Returns a `Prepared` (`trash_panda.common.prepare`): `model` (the placeholder: parameters on
the meta device, real buffers, `dtype` and `device` set), `path` (the weight file or its index), `key_map`, `kept` (the
buffers that the file has nothing for), `ties` (the groups of tied weights), `pairing`, `folder`, `device`, `dtype` and `fp32` (the
names of the weights that the model's library keeps in float32, which stay float32 whatever the compute dtype).

It takes the arguments of `from_pretrained()` that concern the source, the dtype and the names (`model_class` can be left out here too), and two more:

| Parameter | Default | Meaning |
|---|---|---|
| `weights` | `None` | the weight file or index to read, when the caller has found it (default: found in `source`: `model.safetensors` or its shards, of the variant) |
| `always_pair` | `True` | `False` skips the pairing and the check when the file already has every parameter of the model under its own name |
| `standalone` | `True` | `True` for a model that goes back to the caller: its `device` has an index and its `to()` moves nothing. `False` for a component of a pipeline, which keeps the device as given and its own `to()` (the diffusers wrapper passes `False`) |

## load

::: trash_panda.transformers.model.TrashPandaModel.load
    options:
      show_docstring_description: false

Plans, reads the weights of a `Prepared` into its model, puts the kept buffers on the device, ties the shared weights again and
installs the hooks. Returns the model, with `model.trash_panda`. The arguments are `prepared`, `order`,
`order_file_destination`, `max_context`, `max_batch`, `max_prompt`, `pin_ram`, `fused_expand`, `fused_matmul` and `**plan_options`, as above.

## The model after loading

| Name | What it is |
|---|---|
| `model.dtype`, `model.device` | the compute dtype and the device the blocks run on, whatever the parameters hold at the moment. A CUDA device has its index (`cuda:0`, the current device when none was given) |
| `model.to(...)` | moves and converts nothing. A call that asks for the device the model runs on (`cuda`, `cuda:0`, `0` for `cuda:0`) or its compute dtype does nothing and says nothing; another device or dtype does nothing and gives a `UserWarning`. Returns the model. `.cuda()`, `.cpu()`, `.half()` and `.float()` are not guarded |
| `model.trash_panda.plan` | the [`Plan`](planning.md#plan-class) that was made |
| `model.trash_panda.handle` | the [`OffloadHandle`](handles.md#offloadhandle) |
| `model.trash_panda.report` | the [`LoadReport`](loading.md#loadreport) |
| `model.trash_panda.pairing` | the `Pairing`: `names`, `renamed`, `unused`, `optional`, `key_map()` and `summary()`. `None` when the pairing was skipped |
| `model.trash_panda.folder` | the model's folder |
| `model.trash_panda.release()` | gives the memory back. The model is on the meta device afterwards and cannot run |

## Errors and warnings

| Raised | When |
|---|---|
| `NameMismatch` (`trash_panda.common.names`, a `ValueError`) | a weight of the model has no tensor in the file, a tensor has another shape than its weight, or two tensors fill one weight. The message lists each problem |
| `NotImplementedError` | the model has a `quantization_config` other than `fp8` with `weight_block_size` `[128, 128]`, or the file has weights in a format that is not read yet (`qweight`, `qzeros`, `absmax`, `quant_map`), or the file has a ComfyUI weight in a format other than `int8_tensorwise` (named in the message; raised when the weights are read), or `max_context` is given and the model's KV cache cannot be sized (linear attention, compressed keys, layers with different shapes; the message says which), or the file needs a conversion of `transformers` that is not applied (an operation other than stacking, joining and cutting, fp8 or int8 sources with a scale, or a converted weight that the plan puts on the disk tier; the message names the weight) |
| `FileNotFoundError` | there are no safetensors weights called `model` (the message says what the folder has), or none of the `variant` that was asked for |
| `ValueError` | `source` is neither a folder nor a repo id, `hub=False` was given for something that is not a folder, or the repo has only variants of its weights and none was asked for |
| `OSError` | the Hub could not be reached or has no such repo. The message says to pass `hub=False` if `source` is a folder |
| `ImportError` | `source` is a repo id and `huggingface_hub` is not installed |
| `UserWarning` | the rules of `transformers` could not be used for the model (another version of the library), so only the model's own names and a differing first part of a name were paired; or `model.to()` was asked for a device or dtype other than the ones the model runs in, and did nothing |

See the [backlog](../project/backlog.md#transformers-models) for what is not covered.

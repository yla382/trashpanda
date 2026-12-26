# Running a transformers model

`TrashPandaModel.from_pretrained()` takes a source, and a `transformers` model class (or an auto class) unless the config names it, and returns that
model with its weights streamed through the GPU: it is built without weights in memory, planned from the checkpoint's sizes
and the memory that is free, and its repeating blocks move through the GPU as the model runs. It needs `transformers`,
which is not a dependency of trash-panda.

!!! note "Status"
    `generate()` has been run through this class on one real language model, Qwen2.5-3B-Instruct, with all blocks on the GPU
    and with most of them streamed from RAM. Other model families have not been run yet, and the tests that load a model need
    `transformers` installed and are skipped without it.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from trash_panda.transformers import TrashPandaModel

model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B", compute_dtype="bf16")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")            # the tokenizer is loaded as usual

inputs = tokenizer("The secret to a good cake is", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=40)
print(tokenizer.decode(output[0]))

model.trash_panda.release()                                           # gives the memory back; the model cannot run after it
```

The class can be left out: `TrashPandaModel.from_pretrained("Qwen/Qwen3-8B")` builds the class that the first of `architectures`
in the model's `config.json` names (`Qwen3ForCausalLM`), looked up in `transformers`. A class you pass is used as it is. When the
config names no class, or one that `transformers` does not have (code that comes with the model, which trash-panda does not
run), the call raises a `ValueError` that says to pass the class.

The result is an instance of the model class you passed, or the one the config names. `model.dtype` and `model.device` answer the dtype the blocks run in
and the device they run on (a CUDA device with its index, `cuda:0`), so `generate()` puts its inputs where the model runs. `model.trash_panda` holds the plan
(`plan`), the offload handle (`handle`), the load report (`report`), the pairing of names (`pairing`) and `release()`.

## The source: the Hub or a folder

The second argument is either a repo id of the Hugging Face Hub (`"owner/name"`) or a folder on disk:

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B")        # fetched into the Hub's cache
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "/models/qwen3-8b")      # a folder you already have
```

Only the files that are needed are fetched: the configs, the tokenizer files and the safetensors weights called `model` (one
file, or shards with an index), of one variant. Weights in other formats and other safetensors files are left out. A folder
that exists is used as a folder; `hub=True` and `hub=False` force one or the other. `revision`, `token`, `cache_dir` and
`local_files_only` work as in `diffusers` and as for the [pipeline](diffusers.md#the-source-the-hub-or-a-folder).

## Options

| Argument | Default | What it is for |
|---|---|---|
| `compute_dtype` | `"bf16"` | The dtype the blocks run in |
| `device` | CUDA if there is one | Where the blocks run |
| `variant` | `None` | `"fp16"` and so on, for the weights that are fetched and read |
| `key_map` | `None` | Checkpoint name to model name, for names that the pairing cannot find by itself. It goes first |
| `max_context` | `None` | The longest sequence (prompt and new tokens) that `generate()` will run. The plan keeps room for its KV cache, and `generate()` refuses a longer call: see [below](#long-contexts-and-the-kv-cache) |
| `max_batch` | `1` | The most sequences that `generate()` will run at once, for the room kept with `max_context` |
| `max_prompt` | `None` | The longest prompt that `generate()` will be given, for a model with sliding-window layers: see [below](#long-contexts-and-the-kv-cache) |
| `pin_ram` | `None` | Keep the streamed blocks in pinned memory so they copy to the GPU faster: see [below](#faster-streaming-with-pinned-memory). `None` uses the setting, which is off |
| `storage_dtype`, `fused_expand`, `fused_matmul` | `"auto"`, `None`, `None` | Store the weights as fp8 (half the size of bf16) and expand or multiply them quickly: see [storage dtype](storage-dtype.md). `storage_dtype` is an argument of `plan()` |
| `max_vram`, `max_ram`, `resident_blocks`, `lookahead`, ... | | The arguments of [`plan()`](../reference/planning.md#trash_panda.offload.planner.plan) |

Every argument, the two phases and the errors are in the [reference](../reference/transformers.md).

## Long contexts and the KV cache

The plan covers the weights. The KV cache that `generate()` creates comes later, on the GPU, and takes the VRAM that is left, so
with the default plan a long context can run out of memory (Qwen3-8B with 8 GB free did at 8192 tokens). Give the longest
sequence you will run, and the plan keeps room for its cache:

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B", max_context=8192)
```

The size is worked out from the model's config, `2 * layers * KV heads * head dimension * bytes of the compute dtype` for each
token: 147 KB for Qwen3-8B in bf16, so 1.2 GB for 8192 tokens. It is added to `reserve_vram` of
[`plan()`](../reference/planning.md), which takes it off the VRAM budget, so fewer blocks stay on the GPU and more of them stream.
The plan summary shows it.

* Nothing is allocated. `generate()` makes its usual cache, which grows into the room that was kept.
* `max_context` counts the prompt and the new tokens together. `max_batch` is the number of sequences; beams and
  `num_return_sequences` count as sequences. `generate()` raises a `ValueError` before it runs when the sequences times their
  tokens are more than `max_batch * max_context`. A call that goes around `generate()`, such as a forward pass with a cache of
  your own, is not checked.
* A sliding-window layer (Gemma 3, Mistral) keeps only its window of tokens once it is decoding, but right after the prompt it
  still holds the storage of the whole prompt until it has seen the next token. So the room kept for it is the window or the
  prompt, whichever is larger. `generate()` is not told the prompt in advance, so without a bound the prompt counts as the whole
  `max_context` and a sliding layer is sized like a full one. Give the longest prompt you will send as `max_prompt` and the
  sliding layers are sized at the window (or that prompt); `generate()` then refuses a longer prompt:

  ```python
  model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "google/gemma-3-1b-it", max_context=8192, max_prompt=1000)
  ```

* A model with linear-attention layers, compressed keys (`kv_lora_rank`) or layers with different shapes (`per_layer_config`) is
  refused with a `NotImplementedError` when `max_context` is given, because its cache is not sized yet. The message says which
  layout it is.
* Without `max_context` nothing is kept for the cache and `generate()` is not checked, as before.

## Faster streaming with pinned memory

Every token of a model that does not fit on the GPU waits for its streamed blocks to be copied over. By default the blocks wait
in memory that is mapped from the file, which the GPU cannot read directly: the driver copies it through a hidden staging
area first, so a copy is slow. With `pin_ram=True` the streamed blocks are read into page-locked (pinned) memory when the model
loads, and the GPU reads them directly.

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B", pin_ram=True)
```

Measured on an RTX 5070 Ti on PCIe 5.0 x16, with Qwen3-8B in bf16 (16.4 GB, 4.2 GB of it streamed, a greedy run of 64 tokens):
a copy from ordinary memory ran at 18 GB/s and one from pinned memory at 47 GB/s, and a token took 100 ms (10.0 tok/s) instead of
229 ms (4.4 tok/s). The output is the same, since the same bytes are copied.

It costs time at load (every streamed tensor is read then, not on first use) and RAM that the system cannot swap out, which
the plan already counts as RAM. It is off by default for that reason; `TRASH_PANDA_PIN_RAM=1` turns it on without a code change.
It needs a CUDA device, and without one it does nothing. It does not change a diffusers pipeline, which loads its components
through `stage()` and leaves the setting alone.

## Two phases

`from_pretrained()` does two things in a row, and they can be called one at a time:

```python
prepared = TrashPandaModel.prepare(AutoModelForCausalLM, "Qwen/Qwen3-8B")     # no weights are read
model = TrashPandaModel.load(prepared, max_vram="10GB")                        # plan, read the weights, install the hooks
```

`prepare()` builds the empty model, checks the format of the weights, pairs the names in the file with the model's, and finds
the buffers and the tied weights. `load()` plans and reads. A [diffusers pipeline](diffusers.md) calls `prepare()` for its
transformers components and loads them itself, one stage at a time. See [model wrappers in
detail](../design/model-wrappers.md).

## Names in the file

A file that an older version of `transformers` saved can name its layers differently from the model that the installed version
builds: version 5 dropped the `text_model.` level of CLIP, and nested the language model of multimodal models under
`language_model`. The loader of `transformers` translates these names, and trash-panda does not use that loader, so the
translation is asked of the library: `get_model_conversion_mapping(model)` gives the rules for the model, and they are applied to
the names in the file. Before anything is loaded, the pairing is checked:

* each weight of the model is filled by one tensor of the file, of the same shape;
* a tensor that the library would have to fuse or split (the per-expert tensors of a mixture-of-experts model, which
  `transformers` stacks into one weight) is converted as the weights load: see [mixture-of-experts files](#mixture-of-experts-files);
* a weight that the model ties to another (an output layer that shares the embedding) is filled once, whichever of its names the
  file has.

### Mixture-of-experts files

A model such as Mixtral, Qwen3-MoE or OLMoE keeps its experts fused in `transformers`, while the files on the Hub have one tensor
per expert. `TrashPandaModel` reads such a file through the conversion that `transformers` itself would apply, one fused weight
at a time (its sources and its result are in memory together, so the peak is about twice the largest fused weight):

```python
model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "allenai/OLMoE-1B-7B-0125", storage_dtype="bf16")
```

* The conversions that are applied are the stacking, joining and cutting of float32, float16 and bfloat16 tensors. Another
  operation, or fp8 and int8 sources with a scale, is refused with a `NotImplementedError` that names the weight.
* A converted weight can be resident on the GPU or wait in RAM, where it is held in memory (the rest of the RAM tier stays
  mapped from the file). It cannot be on the disk tier: a plan that would put it there raises a `NotImplementedError`, so the
  model has to fit in VRAM and RAM together (`max_ram`, `max_vram`).
* A file stored in float32, as OLMoE's is, is much larger than the model needs: `storage_dtype="bf16"` stores each converted
  weight in bf16, half the size.
* The `transformers` that is installed does the conversion. If its functions are missing or change, a warning says so and the
  model is refused as before.

When something does not fit, `NameMismatch` (a `ValueError`) lists what is wrong, and nothing is loaded. If the rules of
`transformers` cannot be used (another version of the library), a warning says so and only the model's own names and a differing
first part of a name are paired. `key_map=` names tensors that none of this can pair.

## Formats

Plain float weights (fp32, fp16, bf16; the weights that the model keeps in float32 by `_keep_in_fp32_modules`, such as the `wo` layers of a T5 in float16, stay float32 as in `transformers`), fp8 with or without a scale per weight, fp8 with a scale per 128 x 128 block
(`X.weight_scale_inv`, as in the Qwen3-FP8 releases), and ComfyUI `int8_tensorwise` files (with or without ConvRot) are read.
A block-wise fp8 weight waits at one byte per value with its grid of scales and is expanded to the compute dtype one block at a
time; `fused_expand` and `fused_matmul` do not apply to it, so it uses the plain expansion. The `quantization_config` of such a
model (`quant_method` `fp8`, `weight_block_size` `[128, 128]`) is accepted; the model is built dense and the file fills it. An int8 weight waits at one byte per value with its scale, and is expanded to the compute dtype one
block at a time; a weight outside the repeating blocks (the embedding, the output layer) is expanded when it is loaded. Other
formats are refused with a message: a model with another `quantization_config` (GPTQ, AWQ, bitsandbytes and the like) and files
with GPTQ, AWQ or bitsandbytes tensors, before anything is loaded, and a ComfyUI format other than `int8_tensorwise` (for
example nvfp4) by name when its weights are read.

## What to know

* The model is in evaluation mode, as after `from_pretrained()` of `transformers`.
* `model.to(...)` moves and converts nothing: the weights are placed by the plan (some stay in RAM and stream to the GPU as
  they are needed), and moving them all would undo it. A call that asks for the device the model runs on or the dtype its blocks
  run in does nothing and says nothing; a call that asks for another device or dtype does nothing and warns. Set the dtype and
  the plan when you load (`compute_dtype=`, `max_vram=`, `resident_blocks=`, ...). `.cuda()`, `.cpu()`, `.half()` and `.float()`
  are not guarded.
* `pipeline()` of `transformers` can take the model, and the streaming stays as planned. `model.device` names the device with its
  index (`cuda:0`), the one that `pipeline()` picks, so it has no reason to call `model.to()`:

  ```python
  from transformers import pipeline

  pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
  pipe("The secret to a good cake is", max_new_tokens=40, return_full_text=False)
  ```

  This was run on Qwen2.5-3B-Instruct for text generation, with `device` left out, `"cuda"` and `"cpu"` (the last one warns and
  runs on the GPU as planned). Other tasks of `pipeline()` have not been run.
* The first run writes the block order next to the weights (`<name>_order.json`), so later runs know it.

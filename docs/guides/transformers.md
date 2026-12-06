# Running a transformers model

`TrashPandaModel.from_pretrained()` takes a `transformers` model class (or an auto class) and a source, and returns that
model with its weights streamed through the GPU: it is built without weights in memory, planned from the checkpoint's sizes
and the memory that is free, and its repeating blocks move through the GPU as the model runs. It needs `transformers`,
which is not a dependency of trash-panda.

!!! note "Status"
    The loading and the naming are tested with a stand-in library, and the text encoders of SDXL run through the same code
    inside a [diffusers pipeline](diffusers.md). Loading a language model with this class and calling `generate()` on it
    has not been run on a real model yet; the tests that do it need `transformers` installed and are skipped without it.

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

The result is an instance of the model class you passed. `model.dtype` and `model.device` answer the dtype the blocks run in
and the device they run on, so `generate()` puts its inputs where the model runs. `model.trash_panda` holds the plan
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
| `max_vram`, `max_ram`, `resident_blocks`, `lookahead`, ... | | The arguments of [`plan()`](../reference/planning.md#trash_panda.offload.planner.plan) |

Every argument, the two phases and the errors are in the [reference](../reference/transformers.md).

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
* a tensor that the library would have to fuse or split cannot be paired by renaming and is reported;
* a weight that the model ties to another (an output layer that shares the embedding) is filled once, whichever of its names the
  file has.

When something does not fit, `NameMismatch` (a `ValueError`) lists what is wrong, and nothing is loaded. If the rules of
`transformers` cannot be used (another version of the library), a warning says so and only the model's own names and a differing
first part of a name are paired. `key_map=` names tensors that none of this can pair.

## Formats

Plain float weights (fp32, fp16, bf16) and fp8 with or without a scale per weight are read. Other formats are refused with
a message before anything is loaded: a model with a `quantization_config` (GPTQ, AWQ, bitsandbytes and the like), and files with
block-wise fp8 scales (`weight_scale_inv`) or ComfyUI quantization (`comfy_quant`).

## What to know

* The model is in evaluation mode, as after `from_pretrained()` of `transformers`.
* `model.to(...)` and the `device=` argument of `pipeline()` of `transformers` are not handled yet: see the
  [limitations](../project/limitations.md#transformers-models).
* The first run writes the block order next to the weights (`<name>_order.json`), so later runs know it.

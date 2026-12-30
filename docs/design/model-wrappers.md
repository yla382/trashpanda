# Model wrappers in detail

How a `diffusers` pipeline or a `transformers` model is prepared and loaded. Both wrappers sit on the core (`plan()`,
`stream_load()`, `install_offload()` and `stage()`), which knows nothing about either library. How to call them is in
[running a diffusers pipeline](../guides/diffusers.md) and [running a transformers model](../guides/transformers.md).

## Where the code is

| Package | What it holds |
|---|---|
| `trash_panda.offload` | the core: planning, loading, hooks, stages. It does not know `diffusers` or `transformers` |
| `trash_panda.common` | what the two wrappers share: building a model without weights (`meta`), the dtype and device of a placeholder (`shim`), finding the weight files of a folder (`weights`), fetching a repo of the Hub (`hub`), pairing names (`names`, `from_transformers`) and getting a model ready (`prepare`) |
| `trash_panda.transformers` | `TrashPandaModel`, and which files of a model repo are fetched |
| `trash_panda.diffusers` | `TrashPandaDiffusionPipeline`, `Stages` (one stage per component), the adapter for the hook of a diffusers model (`renames`), and which files of a pipeline repo are fetched |

Neither wrapper changes the core. The core takes a model built on the meta device, a weight file and a `key_map`, and the
wrappers get those three ready.

## Two phases

A model is brought to the core in two phases:

```mermaid
flowchart LR
  subgraph prepare["prepare: no weight is read"]
    B["build the model without weights<br/>(buffers real, evaluation mode)"] --> F["check the format of the weights"]
    F --> P["pair the names in the file<br/>with the model's names"]
    P --> K["find the kept buffers and the ties,<br/>set dtype and device"]
  end
  K --> L["load: plan, stream_load, place the buffers,<br/>tie the weights, install the hooks"]
```

`TrashPandaModel.from_pretrained()` runs both at once. A diffusers pipeline runs the first phase for every component when the
pipeline is built, and its stages run the second one for a component when the pipeline first calls it, and give the component
back when the next one starts. The result of the first phase is a `Prepared` (`trash_panda.common.prepare`): the model, the
weight file, the `key_map`, the kept buffers, the ties and the pairing.

## Building a model without weights

`empty_weights()` builds the model with its parameters on the meta device and its buffers as the code makes them. A buffer that the
code works out while it builds the model (a rotary table, position ids) then holds its value, which is not the case when the
whole model is built on the meta device. `transformers` 5 builds the whole model on the meta device and recomputes such buffers
in its own initialization afterwards; here they keep the value from the construction.

The dtype of those buffers has to be the one `transformers` gives them. It builds the model with the dtype it runs in as the
default dtype, so a buffer that the code makes without naming a dtype (the `embed_scale` of Gemma2, the sinusoidal table of XGLM)
is in that dtype, while a buffer that names its dtype (a rotary `inv_freq`) keeps it. `build_empty()` makes the real model with
float32 as the default dtype, which gives exact values, builds a second one on the meta device the way `transformers` does, and
gives each floating-point buffer the dtype it has there. A model that cannot be built on the meta device keeps the dtypes it was
made with, with a warning. A diffusers model is built under the compute dtype as the default dtype, as `from_pretrained` does, and
nothing is recomputed afterwards. A pipeline that later calls `to(dtype)` on a staged
model changes the dtype of its next load, not the weights of the placeholder (see the diffusers reference).

## Weights kept in float32

Some models name modules that stay in float32 whatever the compute dtype. `prepare_model()` asks the model's library, so the rule
is the library's own. A `transformers` model answers `_get_dtype_plan(dtype)`: `_keep_in_fp32_modules` counts for `float16` only,
`_keep_in_fp32_modules_strict` for `float16` and `bfloat16`, and a pattern matches when a regular-expression search finds it
anywhere in the name (`*` is a wildcard), so T5 keeps `wo` in float16 and not in bfloat16. A diffusers model has a list
`_keep_in_fp32_modules` that counts for every dtype and matches a whole part of a name between the dots. The names are left on the
model (`Prepared.fp32`), and the loader, the planner and the hooks leave those weights alone: they are expanded to float32, are
sized in float32 and are not given a `storage_dtype`. `fused_matmul` does not apply to them.

A buffer that the file has nothing for is listed as *kept*. The kept buffers are given to `stream_load()` as `skip_prefixes`, so
they are neither required nor loaded, and are moved to the device after the load. `release()` puts every buffer on the meta
device, so the stages save the kept ones and put them back before each load.

## Tied weights

`named_parameters()` lists a weight that the model ties (an output layer that shares the embedding) once, so `stream_load()`
fills one of its names, and `release()` gives each name an empty parameter of its own. The groups of tied names are found
when the model is prepared (`tied_parameters()`) and tied again after each load and before each reload (`tie_parameters()`).
Names of the file that belong to a tied group are paired with the one name that the model lists, so a file that has only the
other name still fills the weight.

## Pairing the names

A file that an older version of a library saved can name its layers differently from the model that the installed version builds.
The loader of each library translates the names, and trash-panda does not use those loaders, so each library is asked for its own
translation, and the result is checked. The names are paired in this order:

1. a `key_map` that the caller gives;
2. the library's rules (`renames`): for a `transformers` model, `get_model_conversion_mapping(model)` gives its rules, and
   `rename_source_key()` applies them to each key of the file, with the same handling of `base_model_prefix` that its loader
   has; for a `diffusers` model, the model's own hook, `_fix_state_dict_keys_on_load()`, is called on a copy of the model with a
   dictionary whose values are the keys, so what the hook moves says where it came from (the base class renames the old attention
   names `query`, `key`, `value` and `proj_attn`);
3. when neither is available, a first part of a name that the file or the model has and the other does not (`text_model.`).

A key that the library would convert (fuse or split tensors) cannot be paired by renaming. For a `transformers` model the
conversion is applied as the weights load, see [fused and split layers](#fused-and-split-layers) below; where no conversion is
applied (a diffusers component), the key is reported. If the functions of the library are missing or fail, a warning says so and
the pairing goes on with the next step.

### Fused and split layers

`transformers` 5 keeps the experts of a mixture-of-experts layer as two 3-D tensors (`experts.gate_up_proj` and
`experts.down_proj`), while the files on the Hub hold one tensor per expert and projection. Its loader stacks and joins them
as it reads, with a `WeightConverter` per rule (`MergeModulelist`, `Concatenate`, `Chunk`, `Split`, and others). No name of the
file is the name of such a weight, so renaming cannot pair it.

When the renamer reports keys that need a conversion, `library_converter()` (`common/from_transformers.py`) builds a
`ConvertedCheckpoint` (`common/converted.py`) over the file. It is a `Checkpoint`, so `plan()` and `stream_load()` take it as
they take a path:

* the keys of the sources are hidden, and each converted weight is listed under the name the model gives it;
* the shape and dtype of a converted weight come from running the library's own converter on meta tensors, so nothing is read
  to pair the names or to plan, and the pairing is checked against these shapes like any other;
* a converted tensor is made when it is read: its sources are read (in the natural order of their keys, expert 2 before expert
  10, which the converter expects), the converter runs, and the sources are dropped. The peak is one converted weight, its
  sources and its result. A lock makes the reads of the worker thread that loads a resident block and of the loader take turns;
* the planner sizes a converted weight from its shape, so the bytes it counts are those of the fused tensor, and a block is
  found from the names of the model, not from one numbered group per expert.

What is applied is limited on purpose. A converter whose operations are not `MergeModulelist`, `Concatenate`, `Chunk` or `Split`
(a permutation for rotary embeddings, a transposed convolution, a dequantization), and sources that are not plain float32,
float16 or bfloat16 tensors (fp8 or int8 weights with a scale), raise `NotImplementedError` naming the weight. A converted weight
is made in memory, so it can wait on the GPU or in RAM, where it is held in memory and not mapped from the file; it cannot be
on the disk tier, which reads a byte range of the file, and `stream_load()` says so. A diffusers pipeline does not pass a
converter, so a component with converted tensors is refused as before.

The pairing is then checked, before any weight is read. Each weight of the model has to be filled by one tensor of the file,
of the same shape, and no tensor may fill two weights. Keys that fill nothing (a tied copy, a buffer of an old version) are listed
and do not stop the load. Anything else raises `NameMismatch` with every problem listed, so the load does not start and does not fill a
weight with a tensor that does not fit. The core does not make this check: it ignores a key that fills nothing and raises only when
a weight of the model stays empty.

A diffusers pipeline pairs a component only when its file lacks a parameter of the model, so a file that already has every name is
neither checked nor passed through the library's rules.

## Formats

Plain float weights (fp32, fp16, bf16), fp8 with or without a scale per weight, fp8 with a scale per 128 x 128 block
(`X.weight_scale_inv`), and ComfyUI `int8_tensorwise` weights (with or without ConvRot) are read. Before any pairing, the weights
of a `transformers` model are refused with a message when the model has a `quantization_config` other than `fp8` with
`weight_block_size` `[128, 128]`, or the file has GPTQ or AWQ tensors or bitsandbytes tensors. The `X.weight_scale`,
`X.weight_scale_inv` and `X.comfy_quant` tensors belong to `X.weight`: the pairing leaves them out (the loader reads them with the
weight), so they are not reported as tensors that fill nothing. A ComfyUI format other than `int8_tensorwise` is refused by name
when its weights are read.

## What is taken from the libraries

`diffusers` loads each component of a pipeline with the `from_pretrained()` of the component's class, which for a `transformers`
model reads the whole model into memory. Here the model is built from its config and read by `stream_load()`. What is used from
the libraries is the config class (`config_class`, `AutoConfig`), `_from_config()` or `from_config()` to build the model, the
renaming rules and the hook described above, and the model's own forward methods. What is not used is their loaders: the dtype
handling, the placement of the weights and the offloading are the core's.

# Diffusers pipelines

Run a `diffusers` pipeline with its large components staged one at a time. This is not exported from the top level:
import it with `from trash_panda.diffusers import TrashPandaDiffusionPipeline`. It needs `diffusers`, and `transformers` for the
pipelines with a `transformers` text encoder. Neither is a dependency of trash-panda, and neither is imported until a
pipeline is built. A walk-through is in [running a diffusers pipeline](../guides/diffusers.md).

::: trash_panda.diffusers.pipeline.TrashPandaDiffusionPipeline.from_pretrained
    options:
      show_docstring_description: false

Builds the pipeline in `source` and returns an instance of a subclass of `pipeline_class`. The subclass has the same name
and `__module__`, so `isinstance` checks and the rest of the pipeline's methods work as before. The staged components are
built from their configs with no weights in memory, and the other components load the normal way.

| Parameter | Default | Meaning |
|---|---|---|
| `pipeline_class` | `None` | the `diffusers` pipeline class, for example `StableDiffusionXLPipeline`. It can be left out, and the source given alone (`from_pretrained("owner/name")`, or `source=`): the class is then the one that `_class_name` in `model_index.json` names, looked up in `diffusers`. A class that is given is used as it is. `ValueError` when the folder names no class or one `diffusers` does not have; `TypeError` when the source is missing or the first argument is not a class and a second is given |
| `source` | | a folder on disk, or a Hugging Face Hub repo id (`"owner/name"`). A folder that exists is used as a folder |
| `offload` | `None` | the names of the components to stage. `None` stages the models that `model_cpu_offload_seq` names and that have safetensors weights; one of them without weights is left to the normal loading, with a warning. With a list, a name that cannot be staged is an error |
| `order` | `None` | the names in the order they run. `None` uses `model_cpu_offload_seq`. Needed when the pipeline class has none |
| `plans` | `None` | `{component: arguments of stage()}`, for example `{"unet": {"max_vram": "3GB"}}`. See [`stage()`](stages.md#trash_panda.offload.stage.stage) and [`plan()`](planning.md#trash_panda.offload.planner.plan) |
| `preload` | `None` | `{"ram": bool, "vram": bool}`, what is prepared for the next component while one runs. `None` is `{"ram": False, "vram": False}`. `ram` reads the next component's RAM tier into memory early; `vram` loads its GPU blocks early into VRAM that is free. Any other key is an error |
| `staged` | `None` | `{name: model}` of diffusers models that the pipeline takes as an argument and that are not in its `model_index.json`, for example `{"controlnet": "controlnet-canny/"}`. A model is a folder with the model's `config.json` (its `_class_name` names the class in `diffusers`) and safetensors weights; or a Hub repo id (`"owner/name"`), fetched into the Hub's cache (its `config.json` and the weights of `variant`, the files at the top of the repo only), a folder that exists winning; or a mapping `{"source": ..., "revision": ..., "hub": ..., "token": ..., "cache_dir": ..., "local_files_only": ...}` (only `source` is needed). A key that a mapping leaves out is the argument of the same name of this method, except `revision` and `hub`, which are `None` for a staged model (the default branch; a folder that exists wins over a repo id). `token`, `cache_dir`, `local_files_only` and `variant` of this method apply to a staged repo too. Each is staged, given to the pipeline as `name=`, and runs just before the denoiser unless `order` names it. The name must be an argument of the pipeline class and must not be in `model_index.json`. A list of folders, `{"controlnet": [a, b]}`, is given to the pipeline as a list (it wraps it in a `MultiControlNetModel`): each folder is a staged component called `controlnet_0`, `controlnet_1`, ... in the order of the list, the names to use in `plans`, `order` and `groups` |
| `groups` | `None` | the sets of staged components that are loaded together, such as `[["unet", "controlnet"]]`: models that take turns at every step. The first call of any member loads all, each planned for the VRAM the ones before it left, and all are given back together. `None` groups a ControlNet (`controlnet`, `controlnet_0`, `controlnet_1`, ...) with the denoiser (`unet`, else `transformer`) when both are staged; `[]` gives no group, and each component then loads in turn |
| `variant` | `None` | `"fp16"` and so on, for the staged components and for the others |
| `compute_dtype` | `"bf16"` | the dtype the staged components are expanded to and run in. A `compute_dtype` in `plans` overrides it for that component |
| `device` | `None` | where the staged components run. `None` is CUDA if there is one, else the CPU |
| `hub` | `None` | `None` decides from `source`; `True` means a repo id even if a folder of that name exists; `False` means a folder only. For `source` only: a staged model has its own (see `staged`) |
| `revision` | `None` | for the Hub: a branch, tag or commit of the `source` repo. For `source` only: a staged model has its own (see `staged`) |
| `token` | `None` | for the Hub: a login token for gated models (default: the login, or `HF_TOKEN`) |
| `cache_dir` | `None` | for the Hub: the cache folder (default: the Hub's own) |
| `local_files_only` | `False` | for the Hub: use only what is in the cache already: the files that a fetch would pick (`README.md` and the like are not needed) |
| `**kwargs` | | the other arguments of the pipeline's own `from_pretrained()` (`torch_dtype`, `scheduler`, ...). `low_cpu_mem_usage` is `False` unless given |

```python
pipe = TrashPandaDiffusionPipeline.from_pretrained(
    StableDiffusionXLPipeline, "stabilityai/stable-diffusion-xl-base-1.0", variant="fp16",
    plans={"unet": {"max_vram": "3GB"}},
)
```

## Where the files come from

* **A folder** must be laid out as a `diffusers` pipeline: a `model_index.json` and one folder per component.
* **A Hub repo** is fetched into the Hub's cache, with the files that are needed only (the configs, the tokenizers, and
  the weights of the variant that was asked for). A line says how many files are fetched. It needs `huggingface_hub`.
* **The weights** of a staged component are safetensors: one file or shards with an index, plain or of a variant.
* **The names** in the file are paired with the model's names when the pipeline is built (see [model wrappers in
  detail](../design/model-wrappers.md)), with the rules of the component's library: the model's hook for a `diffusers`
  component, the renaming rules of `transformers` for a `transformers` component. A file that already has every parameter
  of the model under its own name is not paired.
* **The staged models** are in evaluation mode.

## The staged pipeline

The returned pipeline has these in addition to its own:

| Name | What it does |
|---|---|
| `pipe(...)` | runs the pipeline's call inside the stages. Each staged component loads when it is first called and is given back when the next one starts; all are given back when the call ends. A component called through `generate()` is loaded for that call, with room kept for its KV cache (the prompt plus `max_new_tokens`), and given back when the call returns. A diffusion model pipeline that calls `generate()` for an optional feature that `diffusers` turns on by default (`longcat_image`: `enable_prompt_rewrite`, `ernie_image`: `use_pe`) is called with that argument `False`, with a warning, unless the call gives it. The others run with it off already: see [what to know](../guides/diffusers.md#what-to-know) |
| `pipe.stages` | the stages of the pipeline. `pipe.stages.components` maps each staged name to its component, in run order; `pipe.stages.plans` maps a name to its plan from the latest time it ran; `pipe.stages.active` is the name of the component that was called last and is loaded, or `None`; `pipe.stages.loaded` is the names of all that are loaded (one, the members of a group, or none) |
| `pipe.release()` | gives back the component that is loaded. A call of the pipeline does this when it ends; use it after calling a component or a method such as `encode_prompt()` outside a call |
| `pipe.to(...)` | moves the components that are not staged and leaves the staged ones where trash-panda puts them; a module that holds staged ones (the `MultiControlNetModel` of a list of ControlNets) is left alone as well. It warns |
| `pipe.enable_model_cpu_offload()`, `pipe.enable_sequential_cpu_offload()` | raise a `RuntimeError`: the staging replaces them |

The `dtype` and `device` of a staged model answer the compute dtype and `device` while it runs. `to(dtype)` of a staged component,
with a floating dtype that is not its current one, sets the dtype of its next load (its `compute_dtype`) and its `dtype`
follows at once, which is what a pipeline that upcasts a model for a step relies on (the SDXL pipelines cast the VAE to float32
before the decode and back to float16 after it). The first change of a component warns once; a component that is loaded keeps
its weights until it loads again; any other call of `to()` is the model's own. A staged component that is
called while another one is running (a ControlNet inside a transformer) raises a `RuntimeError`, unless both are in one group:
they are loaded together then, and may call each other.

## Errors and warnings

| Raised | When |
|---|---|
| `NameMismatch` (`trash_panda.common.names`, a `ValueError`) | the names of a staged component's file do not fit its model: a weight has no tensor, a tensor has another shape than its weight, or a tensor would have to be fused or split. The message lists each problem, and nothing is loaded |
| `NotImplementedError` | a `transformers` component has a `quantization_config`, or its file has weights in a format that is not read yet (see [transformers models](transformers.md#errors-and-warnings)); or a staged component is called through `generate()` and its KV cache cannot be sized (linear attention, compressed keys, layers with different shapes). The message names the component and the layout, and nothing is loaded |
| `ValueError` | `offload`, `order` or `plans` names something that is not a component of the pipeline or of `staged`; `staged` names a component of the folder, an argument the pipeline class does not take, an empty list, a name twice (`controlnet_1` next to a list for `controlnet`), a net of a list that has no safetensors weights, something that is neither a folder with a `config.json` nor a repo id, a mapping with a key that is not one of its keys or with no `source`, or a repo with only variants of its weights when no `variant` was given (the message names the staged model); `groups` names a component that is not staged, names one twice, or puts one in two groups; `offload` names a component that cannot be built from a config; there is no `model_cpu_offload_seq` and no `order`; no component can be staged; `preload` has an unknown key; a staged component is also passed in `**kwargs`; `source` is neither a folder nor a repo id, or `hub=False` was given for something that is not a folder |
| `FileNotFoundError` | a staged component has no safetensors weights, or none of the `variant` that was asked for (the message lists what is there); there is no `model_index.json` |
| `OSError` | the Hub could not be reached or has no such repo, for `source` or for a staged model (the message names it). The message says to pass `hub=False` if `source` is a folder |
| `ImportError` | `source` is a repo id and `huggingface_hub` is not installed |
| `UserWarning` | a model without weights is left to the normal loading, `pipe.to()` was called, a call switched off the optional `generate()` feature of its pipeline, or the renaming rules of a library could not be used (another version of the library) |
| `FutureWarning` | `TrashPandaPipeline`, the name that `TrashPandaDiffusionPipeline` had in 0.3.0, was used |

See the [backlog](../project/backlog.md#diffusers-pipelines) for what is not covered.

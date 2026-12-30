# Running a diffusers pipeline

`TrashPandaDiffusionPipeline.from_pretrained()` takes a source, and a `diffusers` pipeline class unless the folder names it, and returns a pipeline of that
class whose large components run in stages. It needs `diffusers` and, for the pipelines with a transformers text
encoder, `transformers`; neither is a dependency of trash-panda.

```python
from diffusers import StableDiffusionXLPipeline
from trash_panda.diffusers import TrashPandaDiffusionPipeline

pipe = TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "stabilityai/stable-diffusion-xl-base-1.0",
                                          variant="fp16", compute_dtype="bf16")
image = pipe("a weathered fisherman in a yellow raincoat on a wooden dock at sunrise").images[0]
image.save("out.png")
```

With no other arguments, the plan comes from the free memory of the machine. The result is an instance of a subclass of
the class you passed, with the same name, so `isinstance` checks and the other methods of the pipeline work as before.

The class can be left out: `TrashPandaDiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0")` builds
the class that `_class_name` in the folder's `model_index.json` names (`StableDiffusionXLPipeline`), looked up in `diffusers`.
A class you pass is used as it is, so give one when you want another than the folder names (an image-to-image pipeline for a
folder saved as a text-to-image one). When the folder names no class, or names one that `diffusers` does not have (a pipeline
that comes with the model, which trash-panda does not run), the call raises a `ValueError` that says to pass the class.

## The source: the Hub or a folder

The second argument is either a repo id of the Hugging Face Hub (`"owner/name"`) or a folder on disk:

```python
# the Hub: only the files that are needed are fetched into the Hub's cache (the weights of the variant you ask for,
# the configs, the tokenizers), not the whole repo
pipe = TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "stabilityai/stable-diffusion-xl-base-1.0",
                                          variant="fp16")

# a folder you already have, laid out as `from_pretrained` expects (a `model_index.json` and one folder per component)
pipe = TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "/models/sdxl-base", variant="fp16")
```

A folder that exists is used as a folder. `hub=True` forces a repo id and `hub=False` forces a folder. For the Hub,
`revision`, `token` (for gated models; the default is the login or `HF_TOKEN`), `cache_dir` and `local_files_only`
(use what is in the cache already) work as in `diffusers`. With `local_files_only` the snapshot has to hold the files that
a fetch would pick, so one that lacks `README.md` or `.gitattributes` loads; a file the fetch would pick that is missing
raises an error.

## What is staged

The large components are the models that the pipeline's `model_cpu_offload_seq` names, for example the two text
encoders, the UNet and the VAE of SDXL. Each is built without weights (on the meta device, with its real buffers), and
loaded when the pipeline first calls it. When the next one starts, the previous one is given back, and all are given back
when the call ends. A component that is called through `generate()` is loaded for the whole call and given back when it returns, with VRAM kept free for the KV cache of that call: the prompt plus `max_new_tokens`, sized from the component's config as `max_context` does for `TrashPandaModel`. A call whose length is not given runs with nothing kept. A sliding-window layer is sized at its window, or at the prompt of the call when that is longer. A component whose cache cannot be sized (linear attention, compressed keys, layers with different shapes) is refused when `generate()` is called, before anything is loaded, with a `NotImplementedError` that names the component and the layout; its `forward()` calls are not affected. The tokenizers, the scheduler and any component that is not staged load the normal way.

```python
print(list(pipe.stages.components))     # the staged components, in order
print(pipe.stages.plans["unet"])        # where each block of the UNet lives
pipe.release()                          # give everything back now
```

## A ControlNet

A ControlNet runs at every step, just before the UNet, and feeds its output into it. Staging the two one after the other would
load and give back both at every step, so they are a group: the first call of either loads both, each planned for the VRAM
the other left, and both are given back together. Pass the ControlNet in `staged=`, as a folder or as a Hub repo id; it is
not given as `controlnet=`:

```python
from diffusers import StableDiffusionControlNetPipeline
from trash_panda.diffusers import TrashPandaDiffusionPipeline

pipe = TrashPandaDiffusionPipeline.from_pretrained(
    StableDiffusionControlNetPipeline, "/models/stable-diffusion-v1-5", variant="fp16",
    staged={"controlnet": "/models/sd-controlnet-canny"},            # a folder with config.json and the weights
)
image = pipe("a raccoon", image=canny_edges).images[0]
```

The ControlNet is built from the `_class_name` in its `config.json`, so `pipe.to("cuda")` is not needed. A ControlNet is
grouped with the denoiser by default; `groups=` says otherwise, and `plans={"controlnet": {...}}` sets its plan like any other
component's. A pipeline folder that has the ControlNet in its `model_index.json` stages it when `offload=` names it.

### A ControlNet from the Hub

`staged=` takes a Hub repo id wherever it takes a folder. The repo is fetched into the Hub's cache (the `config.json` and the
safetensors weights of the `variant`, nothing else), and a folder that exists wins over a repo id of the same form:

```python
pipe = TrashPandaDiffusionPipeline.from_pretrained(
    StableDiffusionXLControlNetPipeline, "/models/sdxl-base", variant="fp16", compute_dtype="fp16",
    staged={"controlnet": "diffusers/controlnet-canny-sdxl-1.0-small"},
)
```

The Hub arguments of `from_pretrained()` that are not about the pipeline's own repo (`token`, `cache_dir`, `local_files_only`,
`variant`) apply to a staged repo too. `revision` and `hub` do not: a branch of the pipeline's repo means nothing for the
ControlNet's, so a staged repo is read at its default branch. To choose, give a mapping instead of the string, in a list as well:

```python
staged={"controlnet": [
    "diffusers/controlnet-canny-sdxl-1.0-small",                                       # a repo id
    "/models/controlnet-depth-sdxl",                                                   # a folder
    {"source": "owner/controlnet-x", "revision": "refs/pr/3", "hub": True},            # its own revision, a repo id for sure
]}
```

The keys of a mapping are `source`, `revision`, `hub`, `token`, `cache_dir` and `local_files_only`; a key that is left out is
the argument of the same name of `from_pretrained()`, except `revision` and `hub`, which are `None`. Each entry of a list is
resolved by itself, so folders and repo ids mix. The `variant` is the pipeline's for all of them.

### Several ControlNets

Give a list of folders. The pipeline wraps them in a `MultiControlNetModel` itself, as it does with a list in `diffusers`,
and calls each net in the order of the list:

```python
pipe = TrashPandaDiffusionPipeline.from_pretrained(
    StableDiffusionXLControlNetPipeline, "/models/sdxl-base", variant="fp16", compute_dtype="fp16",
    staged={"controlnet": ["/models/controlnet-canny-sdxl", "/models/controlnet-depth-sdxl"]},
)
image = pipe("a raccoon", image=[canny_edges, depth_map], controlnet_conditioning_scale=[0.5, 0.4]).images[0]
```

Each folder is one staged component, called `controlnet_0`, `controlnet_1`, and so on, in the order of the list: those are the
names for `plans=` and `groups=`. Every net is in the group of the denoiser by default, so the denoiser and all the nets are
loaded together, each planned for the VRAM that the ones before it left (the denoiser first). When they do not fit together
the later nets have little room and stream their blocks from RAM at every step. A list of one folder is still a list
(`controlnet_0`); a folder that is not in a list is `controlnet`.

## Options

| Argument | Default | What it is for |
|---|---|---|
| `variant` | `None` | `"fp16"` and so on, for the staged components and the others |
| `compute_dtype` | `"bf16"` | The dtype the staged components run in |
| `plans` | `None` | Arguments of [`stage()`](../reference/stages.md#trash_panda.offload.stage.stage) per component, for example `{"unet": {"max_vram": "3GB"}}` or `{"transformer": {"resident_blocks": 12}}` |
| `preload` | `{"ram": False, "vram": False}` | What is prepared for the next component while one runs. `vram` loads its GPU blocks into VRAM that is free while the current one runs; it is off by default because that VRAM is the running component's working memory |
| `offload`, `order` | from `model_cpu_offload_seq` | Which components are staged, and in what order. `order` is needed for a pipeline that has no `model_cpu_offload_seq` |
| `staged`, `groups` | `None` | A model (a folder or a Hub repo id), or a list of them, that the pipeline takes as an argument and that are not in `model_index.json` (ControlNets), and the components that are loaded together. See [a ControlNet](#a-controlnet) |

Every argument, the errors and the methods of the staged pipeline are in the
[reference](../reference/diffusers.md).

`low_cpu_mem_usage` is `False` unless you say otherwise, because `diffusers` needs `accelerate` for it and prints a
warning without it. It only concerns what `diffusers` loads itself, not the staged models.

```python
pipe = TrashPandaDiffusionPipeline.from_pretrained(
    StableDiffusionXLPipeline, "/models/sdxl-base", variant="fp16",
    plans={"unet": {"max_vram": "3GB"}},                  # keep at most 3 GB of the UNet on the GPU, stream the rest
    preload={"ram": False, "vram": False},
)
```

Some pipelines decode the image with a VAE that is large at high resolutions. `pipe.vae.enable_tiling()` works as in
`diffusers`.

## What to know

* The weights of the staged components are read from safetensors files, either one file or shards with an index, with
  or without a variant.
* The names in each file are paired with the model's names when the pipeline is built, and nothing is loaded if they do not
  fit: `NameMismatch` lists the weights that have no tensor and the tensors of another shape. A file saved by an older
  version of a library is translated with that library's own rules: the hook of a diffusers model (the old attention names of a
  VAE or a UNet), and the renaming rules of `transformers` for its models (SDXL's first text encoder is saved with a
  `text_model.` level that `transformers` 5 does not have). See [model wrappers in detail](../design/model-wrappers.md).
* A component from `transformers` is prepared by the same code as [`TrashPandaModel`](transformers.md), so one with a
  `quantization_config`, or weights in a format that is not read yet, is refused when the pipeline is built.
* The staged models are in evaluation mode, as after `from_pretrained()` (a T5 has dropout, which must be off).
* A pipeline that changes the dtype of a model while it runs is followed: `model.to(torch.float32)` on a staged component sets the
  dtype of its next load (and its `dtype` answers it at once). SDXL pipelines do this with the VAE: an fp16 VAE overflows, so
  the pipeline casts it to float32 before the decode and back to float16 after it. A device alone is not followed, and a
  component that is loaded keeps its weights until it loads again. The first change of a component is reported with a warning,
  the later ones are not.
* Components of a pipeline that has no `model_cpu_offload_seq` need `order=`.
* `pipe.to(...)` moves only the components that are not staged (and a module that holds staged ones, such as the
  `MultiControlNetModel` of a list of ControlNets), and warns. `enable_model_cpu_offload()` and
  `enable_sequential_cpu_offload()` raise an error: the staging replaces them.
* The first run of a component writes its block order next to its weights (`<name>_order.json`), so later runs know it.
* Some diffusion model pipelines call a model's `generate()` for an optional feature, such as prompt enhancement. They run
  with that feature off:

  | Pipeline | Feature | Default in `diffusers` | In a staged pipeline |
  |---|---|---|---|
  | `ltx2` | prompt enhancement (`enable_prompt_enhancement`) | off | stays off |
  | `flux2` | prompt upsampling (`caption_upsample_temperature`) | off | stays off |
  | `kandinsky6` | `expand_prompts` | off | stays off |
  | `longcat_image` | prompt rewrite (`enable_prompt_rewrite`) | on | switched off, with a warning, unless the call gives the argument |
  | `ernie_image` | prompt rewrite by the `pe` model (`use_pe`) | on | switched off, with a warning, unless the call gives the argument |
  | `qwenimage_layered` | captions the image when the prompt is empty | on for an empty prompt | always give a prompt |

  `glm_image` is not in the table: it calls `generate()` for its core path (`generate_prior_tokens`), so it is not optional.
  Passing `prior_token_ids` skips that call.
* See [backlog](../project/backlog.md#diffusers-pipelines) for the pipelines that are not covered yet.

## What has been run

A tiny Stable Diffusion 3 pipeline from the Hub (a T5 and two CLIP text encoders, a transformer and a VAE), and
Stable Diffusion XL base 1.0 with the `fp16` variant at 1024 x 1024 and 20 steps, on one GPU with 16 GB of VRAM. With
the UNet capped at 3 GB the run took about 14 s, and with no cap about 9 s. SDXL's text encoders, which are saved with the
old `text_model.` level, load through the renaming rules of `transformers`. The full Stable Diffusion 3 model, other pipelines,
GPUs and `transformers` versions are not covered yet.

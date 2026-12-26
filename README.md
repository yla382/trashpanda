<p align="center">
  <img src="https://raw.githubusercontent.com/yla382/trashpanda/main/assets/raccoon_1.png" width="260" alt="A raccoon holding a circuit board in a trash can">
</p>

<h1 align="center">trash-panda</h1>

<p align="center">
  <strong>General-purpose memory management for AI inference: place model weights across GPU, RAM and disk and stream them layer by layer, so models bigger than your GPU run.</strong>
</p>

<p align="center">
  <a href="https://yla382.github.io/trashpanda/">Documentation</a> &middot;
  <a href="https://yla382.github.io/trashpanda/quickstart/">Quick start</a> &middot;
  <a href="https://yla382.github.io/trashpanda/guides/running-a-stage/">Guides</a> &middot;
  <a href="https://yla382.github.io/trashpanda/reference/">API Guide</a> &middot;
  <a href="https://yla382.github.io/trashpanda/design/">Design</a> &middot;
  <a href="https://yla382.github.io/trashpanda/project/milestone/">Milestones</a> &middot;
  <a href="CHANGELOG.md">Changelog</a> &middot;
  <a href="https://pypi.org/project/dumpsterpanda/">PyPI</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/dumpsterpanda/"><img src="https://img.shields.io/pypi/v/dumpsterpanda?color=607d8b" alt="PyPI"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-607d8b" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/license-AGPL--3.0-607d8b" alt="AGPL-3.0 License">
  <a href="https://github.com/yla382/trashpanda/actions/workflows/tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/yla382/trashpanda/tests.yml?branch=main&label=tests" alt="Tests"></a>
  <a href="https://yla382.github.io/trashpanda/project/known-issues/"><img src="https://img.shields.io/badge/status-pre--alpha-f59e0b" alt="Pre-alpha"></a>
</p>

## The problem

AI models keep outgrowing the memory they run in. A model that is bigger than your GPU fails with an out-of-memory error, and
the usual fixes are a bigger card, a smaller model, or an offloading setup built for one library or one kind of model.

trash-panda treats this as a general memory-management problem, not a model-specific one. It looks at any PyTorch model built
from repeating blocks (as most large models are) and at the memory your machine has free, decides where every block should wait
(on the GPU, in RAM or on disk), and moves each block to the GPU just before it runs. It works from the model's structure and its
weights file, not from a particular architecture, so the same planner serves language models, diffusion models and your own
networks. Your model code stays the same.

## What you get

* **Big models run on small cards.** Peak VRAM is about one block plus your activations, whatever the size of the model.
* **Loading is light.** The model is built without allocating weights, and the checkpoint is read tensor by tensor, so there
  are no two full copies in RAM.
* **It plans for you, and shows its work.** Give it limits such as `max_vram="9GB"` or leave them out. `trash-panda plan`
  shows where every block would go before you load anything, and a trace viewer replays what a run really did.
* **Compact storage.** fp8 (with a scale per weight or per 128 x 128 block) and ComfyUI int8 weights stay one byte per weight, in every tier, so more of the model fits in
  fast memory.
* **It works with the libraries you already use:** plain PyTorch, Hugging Face `transformers` and `diffusers`.

## How it works

trash-panda keeps each block of a model in the tier that fits it best:

| Tier | Where the block waits | Cost each time the block runs |
|---|---|---|
| `gpu`  | on the GPU, in compact form (for example fp8) | only the expansion to bf16 |
| `ram`  | in system RAM, in compact form | a transfer over PCIe |
| `disk` | in the checkpoint file | a file read |

While one block computes, the next one is already on its way. Only one block at a time is expanded to the compute dtype.

## Benchmarks

Measurements on one machine are in [docs/benchmarks.md](docs/benchmarks.md). They come from one machine and one model, so they
are indicative only, and they do not show that trash-panda is faster than the other tools.

### SDXL

One SDXL base 1.0 image (1024 x 1024, 20 steps) on an RTX 5070 Ti with 16 GB of RAM, made with trash-panda and with
Hugging Face's diffusers pipeline, on its own and with each of Hugging Face accelerate's offloading options. The memory
limits are set from outside the tools (a Docker container with lxcfs, and a process holding VRAM), and neither tool is
told them. Average total time (load plus the first image) over cold runs of each mode. The first three modes were
measured together with trash-panda 0.3.3, 5 runs of each, taking turns. The device map and diffusers columns come from
an earlier measurement with 10 runs of each mode, except at 9 GB, where every mode had 5 runs:

| Free VRAM | trash-panda | accelerate: model offload | accelerate: sequential offload | accelerate: device map | accelerate: device map, tuned | diffusers `.to("cuda")` |
|---|---|---|---|---|---|---|
| 9 GB | **7.18 s** | 8.44 s | 14.93 s | 7.56 s | 7.56 s (no tuning needed) | 8.08 s (4 of 5 finished) |
| 8 GB | **7.17 s** | 8.37 s | 14.70 s | out of VRAM | 13.32 s | out of VRAM |
| 7 GB | **7.16 s** | 8.33 s | 14.75 s | out of VRAM | 13.27 s | out of VRAM |
| 6 GB | **7.32 s** | 8.36 s | 15.13 s | 12.62 s (6 of 10 finished) | 13.50 s | out of VRAM |
| 5 GB | **9.69 s** | out of VRAM | 16.48 s | 13.66 s | 13.66 s (no tuning needed) | out of VRAM |
| 4 GB | **11.72 s** | out of VRAM | 15.98 s | failed | no setting worked | out of VRAM |

SDXL's weights total about 6.9 GB, of which the UNet is 5.14 GB. trash-panda runs one component at a time, so only
the UNet and its working memory (about 6.0 GB at peak) have to fit: from 7 GB free up it keeps every block on the GPU
and its time stays the same, and below that it streams part of the UNet from RAM.

Results with other models and machines will be added.

## Install

Install PyTorch first (the build that matches your GPU, see https://pytorch.org), then:

```
pip install dumpsterpanda
```

The package is imported as `trash_panda`. Extras: `pip install "dumpsterpanda[cli]"` for the `trash-panda` command, and
`pip install "dumpsterpanda[chat]"` for `trash-panda chat`, which also brings PyTorch if you have none. To try the latest
development version instead: `pip install git+https://github.com/yla382/trashpanda.git`

<details>
<summary>Why is it called <code>dumpsterpanda</code> on PyPI? 🦝😢</summary>

The project is called **trash-panda**, but the name [`trashpanda`](https://pypi.org/project/trashpanda/#description)
was already taken on PyPI, and PyPI wouldn't let `trash-panda` sit that close to it either. So the raccoon moved
one dumpster over. The import is still `trash_panda`.
</details>

## Quick start

### Any PyTorch model

`stage()` builds the model, plans where each block lives, loads it, and gives its memory back when the block ends:

```python
import torch
from trash_panda import stage

def build():
    with torch.device("meta"):                  # the structure only: no weights are allocated
        return MyModel(config).eval()

with stage(build, "model.safetensors") as (model, p, handle):
    print(p)                                    # where each block lives
    out = model(x)
                                                # here the model's RAM and VRAM are free again
```

The planner decides from the checkpoint's sizes and the memory that is free. Steer it with arguments such as
`resident_blocks=12`, `max_vram="9GB"` or `min_free_ram="4GB"`.

### A language model from Hugging Face

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from trash_panda.transformers import TrashPandaModel

model = TrashPandaModel.from_pretrained(AutoModelForCausalLM, "Qwen/Qwen3-8B")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

inputs = tokenizer("The secret to a good cake is", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=40)
print(tokenizer.decode(output[0]))
```

The class can be left out: `TrashPandaModel.from_pretrained("Qwen/Qwen3-8B")` builds the class that the model's `config.json`
names (`Qwen3ForCausalLM`).

### A diffusers pipeline

The large components (text encoders, the denoiser, the VAE) run in stages, one at a time, with no other setup:

```python
from diffusers import StableDiffusionXLPipeline
from trash_panda.diffusers import TrashPandaDiffusionPipeline

pipe = TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "stabilityai/stable-diffusion-xl-base-1.0",
                                                   variant="fp16")      # or a folder: "/models/sdxl-base"
image = pipe("a raccoon in a yellow raincoat").images[0]
```

The class can be left out here too: the one that `_class_name` in `model_index.json` names is used.

`diffusers` and `transformers` are not dependencies of trash-panda: install the ones you need. Options are in the guides for
[diffusers](https://yla382.github.io/trashpanda/guides/diffusers/) and
[transformers](https://yla382.github.io/trashpanda/guides/transformers/).

### Several models, one after another

A `Coordinator` shares one pinned pool among the models of a pipeline and can prepare the next model while the current one runs:

```python
from trash_panda import Coordinator, Step

co = Coordinator(
    Step("text", build_text, "text.safetensors"),
    Step("unet", build_unet, "unet.safetensors", resident_blocks=12),
    Step("vae", build_vae, "vae.safetensors", skip_prefixes=("encoder.",)),
)
with co:
    with co.stage("text", ram_preload=False) as (text, p, handle):    # its RAM tier is not read early
        cond = encode(text, ...)
    with co.stage("unet") as (unet, p, handle):
        latents = denoise(unet, cond, ...)
    with co.stage("vae") as (vae, p, handle):
        image = decode(vae, latents)
```

## Supported weights

trash-panda reads model weights from **safetensors** files, single or sharded.

| Weights | Status | What happens |
|---|---|---|
| fp32, fp16, bf16 | Supported | Converted to the compute dtype, except the weights that the model's library keeps in float32 (`_keep_in_fp32_modules`), which stay float32. Nothing is quantized |
| fp8, with a scale per weight (or none) | Supported | Stored at one byte per weight, so more of the model fits in fast memory |
| fp8 with block-wise scales (`weight_scale_inv`, one scale per 128 x 128 block) | Supported | Stored at one byte per weight with its grid of scales, and expanded one block at a time. The fused kernels (`fused_expand`, `fused_matmul`) do not apply to it |
| ComfyUI int8 (`int8_tensorwise`, with or without ConvRot) | Supported | Stored at one byte per weight, through `stage()`, `Coordinator` and both wrappers. Another ComfyUI format (for example nvfp4) is refused by name |
| Mixture-of-experts files with one tensor per expert (Mixtral, Qwen3-MoE, OLMoE) | Supported for `transformers` models | The conversion that `transformers` applies (stacking the experts into one weight) is applied as the weights load, one fused weight at a time. Converted weights wait on the GPU or in RAM, not on the disk tier, so the model has to fit in both together. Other conversions, and fp8 or int8 sources, are refused by name |
| GGUF, GPTQ, AWQ, bitsandbytes, 4-bit formats, `.bin` files | Not yet | See the [backlog](https://yla382.github.io/trashpanda/project/backlog/) |

## See what it is doing

### Look at a checkpoint without loading it

`plan` shows where each block would live on this machine, and `info` shows what is in the file:

```
trash-panda plan model.safetensors
trash-panda info model.safetensors
```

For a small example checkpoint (16 blocks, 424.5 MB), with the limits set low on purpose so that all three tiers are
used (`--max-vram 400MB --headroom-vram 50MB --max-ram 150MB --min-free-ram 0`), `plan` prints this (the hardware
lines and the warnings are left out):

```text
example.safetensors: 16 blocks, 424.5 MB
┌─────────────┬─────────┬────────┬──────────────┬─────────────┬──────────────┐
│ Group       │       N │ Blocks │          GPU │         RAM │         Disk │
├─────────────┼─────────┼────────┼──────────────┼─────────────┼──────────────┤
│ blocks.<N>. │ 0 to 15 │     16 │ 9 (226.5 MB) │ 3 (75.5 MB) │ 4 (100.7 MB) │
└─────────────┴─────────┴────────┴──────────────┴─────────────┴──────────────┘
┌──────┬──────────┬───────────────────────────────────┬──────────┐
│      │ Budget   │ What it holds                     │     Size │
├──────┼──────────┼───────────────────────────────────┼──────────┤
│ GPU  │ 350.0 MB │ 9 blocks kept on the GPU          │ 226.5 MB │
│      │          │ Input and output layers           │  21.8 MB │
│      │          │ Workspace for streaming blocks in │  83.1 MB │
│      │          │ Unused                            │  18.7 MB │
├──────┼──────────┼───────────────────────────────────┼──────────┤
│ RAM  │ 82.9 MB  │ 3 blocks                          │  75.5 MB │
│      │          │ Unused                            │   7.4 MB │
├──────┼──────────┼───────────────────────────────────┼──────────┤
│ Disk │ none     │ 4 blocks that did not fit in RAM  │ 100.7 MB │
└──────┴──────────┴───────────────────────────────────┴──────────┘
GPU budget: 400.0 MB allowed by --max-vram, less 50.0 MB kept for activations
RAM budget: 150.0 MB allowed by --max-ram, less 67.1 MB kept for the system and copy buffers
```

### Watch a run with the trace viewer

Switch recording on and open the recording afterwards. With `TRASH_PANDA_TRACE=1` set, a trace file is written when the
`stage()` or `Coordinator` block ends, into `TRASH_PANDA_TRACE_DIR` (by default `~/.cache/trash_panda/traces`):

```
trash-panda trace            # open the newest recording in the browser
trash-panda trace --list     # list the recordings
```

<p align="center">
  <img src="https://raw.githubusercontent.com/yla382/trashpanda/main/assets/trace-viewer-demo.gif" width="800" alt="The trace viewer replaying a pipeline of three models: blocks moving between disk, RAM and the GPU, and a timeline">
</p>

The recording above is an example trace (made-up data, not a measurement).

### Try it on a language model with `trash-panda chat`

```
trash-panda chat
```

This is still experimental. See the [command line guide](https://yla382.github.io/trashpanda/guides/command-line/#trash-panda-chat) for more information.

<p align="center">
  <img src="https://raw.githubusercontent.com/yla382/trashpanda/main/assets/chat-start.png" width="700" alt="trash-panda chat: the banner, the models in the Hugging Face cache with their sizes and whether they fit on the GPU, the header of the loaded model, a question with its streamed reply and speed, and the input box">
</p>

## What to know

* trash-panda is built and tested for NVIDIA GPUs (CUDA). Macs and other GPUs are untested.
* Several model families, formats and pipelines are not supported yet. The
  [backlog](https://yla382.github.io/trashpanda/project/backlog/) lists them, grouped by subject, and the
  [milestones](https://yla382.github.io/trashpanda/project/milestone/) show what is already built.

## Documentation

* [Quick start](https://yla382.github.io/trashpanda/quickstart/): from install to a first run
* Guides: [running a stage](https://yla382.github.io/trashpanda/guides/running-a-stage/),
  [running a pipeline](https://yla382.github.io/trashpanda/guides/running-a-pipeline/),
  [running a diffusers pipeline](https://yla382.github.io/trashpanda/guides/diffusers/),
  [running a transformers model](https://yla382.github.io/trashpanda/guides/transformers/),
  [storage dtype](https://yla382.github.io/trashpanda/guides/storage-dtype/) and the
  [command line](https://yla382.github.io/trashpanda/guides/command-line/)
* [API reference](https://yla382.github.io/trashpanda/reference/): every public function and class, with its
  parameters and defaults, and the [settings](https://yla382.github.io/trashpanda/reference/settings/) with their
  `TRASH_PANDA_*` environment variables
* [Design](https://yla382.github.io/trashpanda/design/): how it works, in detail, and what we measured
* [Known issues](https://yla382.github.io/trashpanda/project/known-issues/),
  [backlog](https://yla382.github.io/trashpanda/project/backlog/) and
  [milestones](https://yla382.github.io/trashpanda/project/milestone/)
* [CHANGELOG.md](CHANGELOG.md)

## Development

```
pip install pytest psutil
pytest
```

Tests run on the CPU with a tiny fake model. The documentation is built with MkDocs (`pip install -r docs/requirements.txt`,
then `mkdocs serve`).

## License

AGPL-3.0-only. See [LICENSE](LICENSE).

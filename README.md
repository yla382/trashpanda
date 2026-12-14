<p align="center">
  <img src="https://raw.githubusercontent.com/yla382/trashpanda/main/assets/raccoon_1.png" width="260" alt="A raccoon holding a circuit board in a trash can">
</p>

<h1 align="center">trash-panda</h1>

<p align="center">
  <strong>Run models bigger than your GPU: stream weights layer by layer across GPU, RAM and disk.</strong>
</p>

<p align="center">
  <a href="https://yla382.github.io/trashpanda/">Documentation</a> &middot;
  <a href="https://yla382.github.io/trashpanda/quickstart/">Quick start</a> &middot;
  <a href="https://yla382.github.io/trashpanda/guides/running-a-stage/">Guides</a> &middot;
  <a href="https://yla382.github.io/trashpanda/reference/">API Guide</a> &middot;
  <a href="https://yla382.github.io/trashpanda/design/">Design</a> &middot;
  <a href="https://yla382.github.io/trashpanda/project/roadmap/">Roadmap</a> &middot;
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

> **Status: early (Phase 1).** The API may change. The package name is temporary

**Documentation: [yla382.github.io/trashpanda](https://yla382.github.io/trashpanda/)**

## Why

Loading a big checkpoint the usual way needs two full copies in RAM, and a model that does not fit in VRAM
simply fails. trash-panda builds the model without allocating weights (meta device), reads the checkpoint
tensor by tensor, and keeps each block of the model wherever it fits best:

| Tier | Where the block waits | Cost per forward pass |
|---|---|---|
| `gpu`  | on the GPU, in compact form (for example fp8) | only the expansion to bf16 |
| `ram`  | in system RAM, in compact form | a transfer over PCIe |
| `disk` | in the checkpoint file | a file read |

Only one block at a time is expanded to the compute dtype, so peak VRAM is roughly one block plus your
activations, whatever the model size.

It works with floating-point checkpoints: fp32, fp16 and bf16 are streamed as they are (no quantization
needed), and fp8 (with or without scale tensors) is kept compact so more fits. ComfyUI int8 files
(`int8_tensorwise`, with or without ConvRot) are read too and kept at one byte per weight, through `stage()` and
`Coordinator` (see [limitations](docs/project/limitations.md)).

## Install

Install PyTorch first (the build that matches your GPU, see https://pytorch.org), then:

```
pip install dumpsterpanda
```

The package is imported as `trash_panda`. For the command line (`trash-panda plan` and `trash-panda info`), install the
extra: `pip install "dumpsterpanda[cli]"`. To chat with a language model (`trash-panda chat`), install
`pip install "dumpsterpanda[chat]"`, which also brings PyTorch if you have none. To try the latest development version straight from GitHub instead:

```
pip install git+https://github.com/yla382/trashpanda.git
```

### Why is it called `dumpsterpanda` on PyPI? 🦝😢

The project is called **trash-panda**, but the name [`trashpanda`](https://pypi.org/project/trashpanda/#description)
was already taken on PyPI, and PyPI wouldn't let `trash-panda` sit that close to it either. So the raccoon moved
one dumpster over. The import is still `trash_panda`.

## Quick start

One model. `stage()` builds it, plans where each block lives, loads it, and gives its memory back when the block ends:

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

Several models, one after another. A `Coordinator` shares one pinned pool among them and can prepare the next model
while the current one runs:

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

A `diffusers` pipeline, from the Hugging Face Hub or a folder. Its large components (text encoders, the denoiser, the
VAE) run in stages, one at a time, with no other setup:

```python
from diffusers import StableDiffusionXLPipeline
from trash_panda.diffusers import TrashPandaDiffusionPipeline

pipe = TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "stabilityai/stable-diffusion-xl-base-1.0",
                                                   variant="fp16")      # or a folder: "/models/sdxl-base"
image = pipe("a raccoon in a yellow raincoat").images[0]
```

`diffusers` and `transformers` are not dependencies of trash-panda: install the ones your pipeline needs. Options
(`offload`, `order`, `plans`, `preload`, `compute_dtype`) are in the
[guide](https://yla382.github.io/trashpanda/guides/diffusers/).

## Command line

Look at a checkpoint without loading it. `plan` shows where each block would live on this machine, and `info` shows what is
in the file:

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

### Chat

```
trash-panda chat
```

opens a chat in the terminal with a language model, one command: it lists the models in your Hugging Face cache (or another
folder, which you can set), and a model that is not downloaded is downloaded after you confirm its size. The weights stream
through the GPU, so a model larger than the card runs. Replies stream in as they are made, and `Ctrl-C` stops one. A model that
would not fit on the GPU is stored as fp8 (half the size, a small loss of accuracy that did not show in the perplexity of
Qwen3-8B) and multiplied by directly from fp8, which is much faster: on an RTX 5070 Ti, Qwen3-8B (16.4 GB in bf16) ran at about
10 tokens per second with 4 GB streaming, and at 39 to 47 as fp8. Each message is answered on its own for now. See the [command line guide](https://yla382.github.io/trashpanda/guides/command-line/#trash-panda-chat).

<p align="center">
  <img src="https://raw.githubusercontent.com/yla382/trashpanda/main/assets/chat-start.png" width="700" alt="trash-panda chat: the banner, the models in the Hugging Face cache with their sizes and whether they fit on the GPU, the header of the loaded model, a question with its streamed reply and speed, and the input box">
</p>

### Trace viewer

To see what a run really did, switch recording on and open the recording afterwards. With `TRASH_PANDA_TRACE=1` set, a
trace file is written when the `stage()` or `Coordinator` block ends, into `TRASH_PANDA_TRACE_DIR` (by default
`~/.cache/trash_panda/traces`):

```
trash-panda trace            # open the newest recording in the browser
trash-panda trace --list     # list the recordings
```

<p align="center">
  <img src="https://raw.githubusercontent.com/yla382/trashpanda/main/assets/trace-viewer-demo.gif" width="800" alt="The trace viewer replaying a pipeline of three models: blocks moving between disk, RAM and the GPU, and a timeline">
</p>

The recording above is an example trace (made-up data, not a measurement).

## Documentation

* [Quick start](https://yla382.github.io/trashpanda/quickstart/): from install to a first run
* Guides: [running a stage](https://yla382.github.io/trashpanda/guides/running-a-stage/),
  [running a pipeline](https://yla382.github.io/trashpanda/guides/running-a-pipeline/),
  [running a diffusers pipeline](https://yla382.github.io/trashpanda/guides/diffusers/),
  [storage dtype](https://yla382.github.io/trashpanda/guides/storage-dtype/) and the
  [command line](https://yla382.github.io/trashpanda/guides/command-line/)
* [API reference](https://yla382.github.io/trashpanda/reference/): every public function and class, with its
  parameters and defaults, and the [settings](https://yla382.github.io/trashpanda/reference/settings/) with their
  `TRASH_PANDA_*` environment variables
* [Design](https://yla382.github.io/trashpanda/design/): how it works, in detail, and what we measured
* [Known issues](https://yla382.github.io/trashpanda/project/known-issues/),
  [limitations](https://yla382.github.io/trashpanda/project/limitations/) and the
  [roadmap](https://yla382.github.io/trashpanda/project/roadmap/)
* [CHANGELOG.md](CHANGELOG.md)

## Benchmarks

Measurements on one machine, and a script to reproduce them with SDXL, are in [BENCHMARK.md](BENCHMARK.md) and
[examples/](examples/). They are single runs on a Windows desktop whose free memory changes from run to run, so they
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
| 6 GB | **7.32 s** | 8.36 s | 15.13 s | out of VRAM | 13.50 s | out of VRAM |
| 5 GB | **9.69 s** | out of VRAM | 16.48 s | 13.66 s | 13.66 s (no tuning needed) | out of VRAM |
| 4 GB | **11.72 s** | out of VRAM | 15.98 s | failed | no setting worked | out of VRAM |

SDXL's weights total about 6.9 GB, of which the UNet is 5.14 GB. trash-panda runs one component at a time, so only
the UNet and its working memory (about 6.0 GB at peak) have to fit: from 7 GB free up it keeps every block on the GPU
and its time stays the same, and below that it streams part of the UNet from RAM.

Results with other models and machines will be added.

## Development

```
pip install pytest psutil
pytest
```

Tests run on the CPU with a tiny fake model. The documentation is built with MkDocs (`pip install -r docs/requirements.txt`,
then `mkdocs serve`).

## License

AGPL-3.0-only. See [LICENSE](LICENSE).

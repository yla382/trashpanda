# Design

How trash-panda works, from the big picture down. This page has the concepts; the pages after it have the detail. The
[quick start](../quickstart.md) and the [reference](../reference/index.md) say what to call and with which arguments.

## The idea

A model is built on the meta device, so it has a structure and no weights. The checkpoint is read tensor by tensor, and
each **block** of the model (one layer of a transformer, for example) is put in a **tier** according to what fits.
Weights wait in a compact form, and only the block that runs is expanded to the compute dtype. Peak VRAM is then
roughly one block plus the activations, whatever the model's size. A block on the GPU whose stored dtype takes as many
bytes as the compute dtype (fp16 weights run in bf16) is converted once, when it is loaded, since its stored form would
save no memory.

## Tiers: where a block waits

A block waits in one of three tiers. When it is its turn to run, it goes through the same last steps:

```mermaid
flowchart TB
  G["GPU tier<br/>waits on the GPU"]
  R["RAM tier<br/>waits in system RAM"]
  D["Disk tier<br/>waits in the checkpoint file"]
  G -- "already on the GPU" --> E["Expand to the compute dtype, on the GPU"]
  R -- "copied when it runs, or ahead through a pinned buffer" --> S["On the GPU"]
  D -- "read when it runs, or ahead into a pinned buffer" --> S
  S --> E
  E --> X["Run the block"]
  X -- "expanded copy dropped" --> W["Back to compact form"]
```

A GPU-tier block only needs the expansion, if any. A RAM-tier block is copied to the GPU first, and a disk-tier block is
read from the file first. By default each is copied when it runs; with a look-ahead, both are done ahead of time, while
an earlier block computes.

## A forward pass: prefetching

The order in which the blocks run is known before the first call (it is saved in an order file from the previous run),
so the next blocks can be prepared while the current one computes. With a look-ahead above 0, a worker thread moves
them to the GPU through a few **pinned** (page-locked) buffers, on a separate CUDA stream, and the main thread waits
only if a block is not there yet:

```mermaid
sequenceDiagram
  participant M as Main thread
  participant W as Worker
  participant P as Pinned buffers
  participant C as Copy stream
  M->>W: stage the next blocks
  W->>P: read the block
  W->>C: start the GPU copy
  M->>M: compute block i
  C-->>M: block i+1 is ready
  M->>M: expand, run block i+1
```

The look-ahead (how many blocks are staged ahead) and the number of pinned buffers are settings. The look-ahead is 0
by default: each streamed block is copied as it runs, with no pinned buffers and no room kept on the GPU for blocks
ahead. On SDXL with an RTX 5070 Ti (PCIe 5) this was faster than staging ahead at every look-ahead tried, because the
room for staged blocks costs resident blocks and one worker thread copies more slowly than the copy as it runs. If the
copies are slower than the compute, the main thread waits; the [profile](profile.md) shows how much.

## What a plan reserves

`plan()` decides the tier of every block from the checkpoint's sizes and the memory that is free. It first reserves what
the model needs besides its blocks, then fills what is left:

```mermaid
flowchart TB
  subgraph VRAM["VRAM budget"]
    direction TB
    A["1. Weights outside the blocks"] --> B["2. Room for the block that runs"]
    B --> C["3. Staging: the blocks ahead (none at look-ahead 0)"]
    C --> H["4. Headroom for activations"]
    H --> GB["5. GPU-tier blocks: the largest first, as many as fit"]
  end
  subgraph RAM["RAM budget (what is free, less a reserve and the pinned buffers)"]
    F["RAM-tier blocks"]
  end
  subgraph FILE["Checkpoint file"]
    DB["Disk-tier blocks"]
  end
  GB -- "the rest" --> F
  F -- "the rest" --> DB
```

The room for streaming depends on which blocks stream: it is sized by the largest block that does not stay on the GPU.
So the planner keeps the largest blocks on the GPU first, and fills the room that is left with smaller ones. The blocks
that do not fit on the GPU go to RAM, and the ones that do not fit in RAM stay in the file (unless disk is switched
off). Every number here can be overridden; see [planning in practice](planning.md).

## The life of a model: a stage

`stage()` runs the whole sequence for one model and gives all the memory back at the end:

```mermaid
flowchart TB
  A["build: the model on the meta device"] --> B["plan: where each block lives"]
  B --> C["stream_load: fill the tiers from the checkpoint"]
  C --> D["install_offload: hooks on every block"]
  D --> E["run the model"]
  E --> F["release: weights dropped, caches emptied"]
```

Releasing a stage before the next one is planned lets the next plan see the memory the first one gave back. Details:
[stages in detail](stages.md).

## Several models: a pipeline

A pipeline runs its models one after another, for example a text encoder, a diffusion model and a VAE. A `Coordinator`
owns one pinned pool for all of them. While a stage runs, it can prepare the next one:

```mermaid
flowchart TB
  T["Stage 1: text encoder"] -- "released" --> U["Stage 2: diffusion model"]
  U -- "released" --> V["Stage 3: VAE"]
  T -. "meanwhile: prepare the next model" .-> U
  U -. "meanwhile: prepare the next model" .-> V
```

The dotted arrows happen while the earlier stage computes. Reading early moves reads, it does not remove them, so it
saves time only when the running stage is long enough to hide them. On a slow drive it can cost time instead, which is
why the RAM tier and the GPU blocks can be prepared separately. Details:
[loading the next model early](loading-the-next-model.md) and [what we measured](measurements.md).

## Read more

* [Planning in practice](planning.md): how plans are made and edited, and how to size the VRAM headroom.
* [Stages in detail](stages.md): loading, running and releasing a model, the order of its blocks, overlap, the final
  pass and the release events.
* [Loading the next model early](loading-the-next-model.md): `preload()`, early loading into free VRAM, and when it pays
  off.
* [Pipelines in detail](pipelines.md): the shared pinned pool and how the next model is prepared.
* [Model wrappers in detail](model-wrappers.md): how `diffusers` pipelines and `transformers` models are prepared and loaded, and how the names in a file are paired with a model's.
* [Settings in detail](settings.md): the full description of every tuning setting.
* [What we measured](measurements.md): the numbers behind the defaults and the recommendation.
* [Reading the profile](profile.md): what the output of `TRASH_PANDA_PROFILE=1` means.

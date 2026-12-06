# Roadmap

Model chaining is built: `stage()` loads, runs and releases one model, `preload()` loads the next model while one runs,
and a `Coordinator` runs a whole pipeline with one pinned pool (see [running a
pipeline](../guides/running-a-pipeline.md)). The items below are what is left around it, roughly in the order they are
planned. Nothing here is promised or scheduled.

## Speed

* The loader thread of `stage(overlap=True)` reads with plain seek-and-read, which ran at 0.25 to 0.28 GB/s against
  0.41 GB/s for the memory-mapped reads that `stream_load()` does for the same blocks (12 blocks, 5.21 GB: 18.5 to
  21.2 s against 12.7 s). Memory-mapped reads in the loader would remove most of that gap. The loader would have to open
  and keep its own mapping for the whole load, because mapping the whole file for every read charges the Windows commit
  limit (see the comment in `checkpoint.py`). What `overlap` can save on the test pipeline stays bounded by the compute
  that can overlap with the load, about 3 s, so this matters mostly for chaining. Two other parts of `overlap` are open:

    * The peak GPU memory is not remembered with `overlap=True`, because the load falls inside the measured part of the
      run. It has to be measured after the load, or with the weights subtracted.
    * The order of the weights outside the blocks (embeddings, input and output layers) in the order file, if they
      should be loaded in the order they are needed; today they are loaded before the first call.

* The number of pinned buffers as a tested option (`TRASH_PANDA_PINNED_BUFFERS`, 3 or 4 instead of 2), if the
  profile's "worker waited for a free pinned buffer" line shows the worker is held up by them.

## Compatibility

* **Run `TrashPandaModel` on real models.** The wrapper for `transformers` models is built (see [running a transformers
  model](../guides/transformers.md)): it builds a model without weights, pairs the names in the file with the model's by the
  library's own renaming (`get_model_conversion_mapping(model)`), checks the pairing, plans, loads and installs the hooks. What is
  left is to run it on real language models and fix what that shows: `generate()`, the KV cache (the cache of `transformers`
  can move its layers to the CPU, which is separate from the offloading of the weights), and the weights that a model keeps in
  float32 (`_keep_in_fp32_modules`).
* **`model.to(...)` and `pipeline()` of `transformers`** on a streamed model. `pipeline()` calls `model.to(device)` unless the
  model's `device` equals the one it picked, so the device that the wrapper reports needs an index, and `to()` needs to do
  nothing but warn, as it does on a [diffusers pipeline](../guides/diffusers.md).
* **Conversions that renaming cannot do.** A file whose layers `transformers` would fuse or split (a fused `qkv`, experts that
  are merged) is refused today, with the list of tensors. `transformers` has the operations for them (`WeightConverter`), and
  they could be applied one tensor at a time while the weights stream in.
* **Detecting the class.** `TrashPandaModel.from_pretrained(AutoModelForCausalLM, "repo")` and
  `TrashPandaDiffusionPipeline.from_pretrained(StableDiffusionXLPipeline, "repo")` take the class as an argument. `transformers`
  picks it from the config (`AutoModel`) and `diffusers` from `model_index.json` (`DiffusionPipeline`), and the classes could do the
  same, with the argument left out.
* **The pipelines that call `generate()`** on one of their components, and the other limits of the [diffusers
  wrapper](limitations.md#diffusers-pipelines).

## Low-rank approximation with SVD

These are ideas that are still being explored. Nothing here is decided, designed in detail or scheduled.

A weight matrix `W` can be stored as two smaller factors from a truncated SVD (singular value decomposition), `W ≈ A @ B` with
rank `r`, and a layer can then compute `x @ B.T` and `@ A.T` instead of rebuilding `W`. Storage falls from `out · in` to
`r · (out + in)`, which cuts the bytes moved between disk, RAM and the GPU, and the compute of the layer. It is lossy: how much
quality is lost depends on the model, the layer and the rank, so it would be measured per model. It is related to the "4-bit and
8-bit storage" item of the [limitations](limitations.md#planned-but-not-prioritized-yet), and it differs from LoRA, which stores a
low-rank change to a weight and leaves the weight as it is.

* **A command line tool to compress a checkpoint.** A command of the `trash-panda` CLI would read a safetensors file, take a
  truncated SVD of each 2D weight, and write a new file with the two factors in place of the weight. It leaves alone the weights
  that do not pay off (1D tensors, small layers, and any layer where `r · (out + in)` is not smaller than `out · in`), and it
  needs a rule for the rank: a fixed rank, a size ratio, or the share of the singular values to keep, per layer. The header
  metadata of the new file would say which layers are factored and with which rank. It costs one SVD per matrix, once. A first,
  smaller step could be a report that only prints, for each layer, how much of the weight the top `r` singular values keep, to
  see how compressible real models are before anything else is built.
* **Support for running compressed checkpoints.** A factored layer is two smaller linear layers, so the model's structure has to
  change to match the file, and the names and shapes in the file differ from the original model's. The place for this is the
  preparation of a model (`prepare()` of the wrappers), which reads the file's metadata, swaps those layers before the names are
  paired, and lets the planner size the blocks from the smaller file. The offload core would stay as it is, and plain PyTorch
  runs the two products, so no special kernels are needed.
* **Keeping what the approximation misses.** When a weight is only nearly low-rank, the factors leave a residual,
  `R = W - A @ B`, and storing it brings the original back. In full it is as large as `W`, so it would have to be stored
  cheaply: quantized (its values are small), sparse (only its large entries), or compressed without loss. The tiers could carry
  both parts: the small factors waiting in the GPU tier for a fast approximate path, and the residual in RAM or on disk, read only
  where an exact result is wanted. A record of the error of each layer, such as the size of the residual against the weight,
  could be written into the metadata of the converted file, so that it is clear which layers were compressed hard and which
  were left alone.
* **Open questions.** How to choose the rank per layer; whether plain SVD of each weight keeps enough quality (methods that
  take the layer's inputs into account, with calibration data, are known to do better, and are a larger project); the dtype of
  the factors, and how it combines with fp8 storage; and training or fine-tuning with factored weights. To our knowledge
  `transformers` and `diffusers` have no checkpoint format for weights compressed this way after training, so the format, the
  conversion and the loader would be trash-panda's own.

## Reliability and project

* Investigate sudden exits: rarely, and only when RAM is already high (about 12 GB in use on a 16 GB machine)
  before a large model is loaded, the process ends with no Python error, usually while the weights are being
  loaded. It is probably the operating system ending the process or a crash in native code, but this has not been
  confirmed. `faulthandler` is on by default now (see [settings](../reference/settings.md#diagnostics)), so a crash in
  native code prints where it happened. Next time, record the exit code (`$LASTEXITCODE` in PowerShell), and check
  whether it also happens from a clean memory state.
* An option to keep chosen blocks or weights when `final_pass()` frees a model, if a model turns out to need it. By
  default every block is freed after it runs and the weights outside the blocks are left alone. A block that runs more
  than once in a pass (weight sharing as in ALBERT, or a caller that runs the model twice in one step) would be freed
  after its first run, and a weight tied between a block and an outside layer would be shared with a layer that still
  needs it. A list of name prefixes, like `skip_prefixes`, would leave those alone. It may not be needed.
* Tests on more models, GPUs and operating systems (Linux in particular), with benchmarks published here. A first
  test on a Mac is planned: the unit tests and `examples/sdxl_benchmark.py --size 512 --steps 10` in the baseline and
  trash-panda modes, to see whether it installs and runs on the CPU or the Apple GPU. Real Mac support, if there is
  demand, would be a separate piece of work (`mps`, unified memory, fp8 on the Apple GPU).
* A final project name, and a contributor agreement before outside code is accepted.
